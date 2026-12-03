"""按向量或混合分数检索文本块，可用分类和生效日期缩小范围。"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from openai import APIError, APITimeoutError, OpenAI

if __package__:  # 同时支持作为模块导入和直接运行脚本。
    from .config import load_config
    from .embed import DIM, ROOT, load_env, read_cache
    from .keyword_baseline import score_keyword
else:
    from config import load_config
    from embed import DIM, ROOT, load_env, read_cache
    from keyword_baseline import score_keyword

class _SearchResults(list[dict]):
    """普通结果列表，额外保留过滤前的最高分供命令行显示。"""
    best_score: float

def load_index(data: Path) -> tuple[np.ndarray, list[str], dict[str, dict]]:
    """返回向量矩阵、对应的 ID 顺序和按 ID 索引的原始块。"""
    if not data.is_dir():  # is_dir() 判断路径是否为目录。
        raise ValueError("找不到数据目录，请先运行 py src/embed.py。")
    lock = data / ".embed.lock"
    try:
        lock.mkdir()  # mkdir() 独占创建目录，防止读取时 embed.py 正在替换缓存。
    except FileExistsError:
        raise ValueError("向量缓存正被占用，请等 embed.py 结束后重试。") from None
    try:
        vectors, ids = read_cache(data, rebuild=False)
    finally:
        lock.rmdir()  # rmdir() 删除空锁目录，只锁住读取快照所需的时间。
    if not ids:
        raise ValueError("向量缓存为空，请先运行 py src/embed.py。")
    by_id = {}
    for line in (data / "chunks" / "struct.jsonl").read_text(encoding="utf-8").splitlines():  # 读全文并按行拆开。
        if not line.strip():
            continue
        block = json.loads(line)  # loads() 将单行 JSON 转成 Python 对象。
        if not isinstance(block, dict) or not all(isinstance(block.get(key), str) for key in ("id", "doc", "text")):
            raise ValueError("块记录需要字符串类型的 id、doc、text。")
        if block["id"] in by_id:
            raise ValueError(f"块文件存在重复 ID：{block['id']}")
        by_id[block["id"]] = block
    if any(chunk_id not in by_id for chunk_id in ids):
        raise ValueError("向量 ID 与 struct.jsonl 不匹配，请运行 py src/embed.py --rebuild。")
    return vectors, ids, by_id

def embed_query(query: str) -> np.ndarray:
    """请求一次问题向量，并按 embed.py 的算法归一化后返回。"""
    # getenv() 返回环境变量的值，缺失时用空字符串，提示中只写配置名。
    key, url, model = (os.getenv(name, "").strip() for name in ("SILICONFLOW_API_KEY", "EMBED_BASE_URL", "EMBED_MODEL"))
    if not (key and url and model):
        raise ValueError("请设置 SILICONFLOW_API_KEY、EMBED_BASE_URL 和 EMBED_MODEL。")
    # OpenAI() 创建客户端，关闭 SDK 自动重试，保证一次查询只发一次请求。
    with OpenAI(api_key=key, base_url=url, max_retries=0, timeout=30.0) as client:
        response = client.embeddings.create(model=model, input=[query])  # create() 返回向量列表。
    if len(response.data) != 1:
        raise ValueError("接口没有返回恰好一条问题向量。")
    vector = np.asarray(response.data[0].embedding, dtype=np.float32)  # asarray() 转成 float32 数组。
    length = np.linalg.norm(vector)  # norm() 返回 L2 长度，归一化后点积就是余弦相似度。
    if vector.shape != (DIM,) or not np.isfinite(length) or length <= 0:  # isfinite() 排除无穷和 NaN。
        raise ValueError("接口返回的问题向量维度错误或无法归一化。")
    return vector / length

def rank_chunks(scores: dict[int, float], ids: list[str], k: int, threshold: float) -> tuple[float, list[tuple[str, float]]]:
    """返回候选最高分和达到阈值的前 K 个 (块 ID, 分数)，无候选时最高分为负无穷。"""
    # 按最终分降序、ID 升序；两种检索模式使用同一套排序和阈值。
    order = sorted(scores, key=lambda i: (-scores[i], ids[i]))
    hits = [(ids[i], float(scores[i])) for i in order[:k] if float(scores[i]) >= threshold]
    return float(scores[order[0]]) if order else float("-inf"), hits

def search(
    query: str, k: int | None = 6, min_score: float | None = 0.5, *,
    category: str | None = None, use_hybrid: bool | None = None, hybrid_weight: float | None = None,
    use_date_filter: bool | None = None, as_of_date: str | None = None,
) -> list[dict]:
    """返回包含 chunk_id、doc、score、text 的块列表，降序排列并按分数过滤。"""
    load_env(ROOT / ".env")
    # 只在参数缺省时读配置；显式的 False、0 或空串也必须优先。
    options = (k, min_score, use_hybrid, hybrid_weight, use_date_filter, as_of_date)
    cfg = load_config() if any(value is None for value in options) else {}
    k = cfg["k"] if k is None else k
    min_score = cfg["min_score"] if min_score is None else min_score
    use_hybrid = cfg["use_hybrid"] if use_hybrid is None else use_hybrid
    hybrid_weight = cfg["hybrid_weight"] if hybrid_weight is None else hybrid_weight
    use_date_filter = cfg["use_date_filter"] if use_date_filter is None else use_date_filter
    as_of_date = cfg["as_of_date"] if as_of_date is None else as_of_date
    vectors, ids, by_id = load_index(ROOT / os.getenv("DATA_DIR", "data"))
    # 用向量行下标绑定块 ID。旧块可能没有元数据，日期过滤启用时将其排除。
    candidates = {}
    for i, cid in enumerate(ids):
        block = by_id[cid]
        if category and block.get("category") != category:
            continue
        effective = block.get("effective_date")
        if use_date_filter and as_of_date and (not effective or effective > as_of_date):
            continue
        candidates[i] = block
    scores = {}
    if candidates:
        # 继续对整张向量矩阵做原有点积，保持默认路径的分数精度和顺序。
        vector_scores = vectors @ embed_query(query)
        for i, block in candidates.items():
            score = float(vector_scores[i])
            if use_hybrid:
                keyword = score_keyword(query, block["text"])
                score = hybrid_weight * score + (1 - hybrid_weight) * keyword
            scores[i] = score
    best, hits = rank_chunks(scores, ids, k, min_score)
    rows = _SearchResults({"chunk_id": cid, "doc": by_id[cid]["doc"], "score": score, "text": by_id[cid]["text"]}
                          for cid, score in hits)
    rows.best_score = best
    return rows

def main() -> None:
    """执行单条查询，打印人类可读结果并按需追加一行 JSON。"""
    parser = argparse.ArgumentParser(description="按余弦相似度检索文本块")  # ArgumentParser() 创建解析器。
    parser.add_argument("--query", required=True)  # add_argument() 注册参数，required 要求调用者提供值。
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--min-score", type=float, required=True)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()  # parse_args() 返回本次运行的参数值。
    if args.k < 1 or not args.query.strip() or not np.isfinite(args.min_score):
        parser.error("需要非空问题、正整数 --k 和有限的 --min-score。")  # error() 给出用法并退出。
    hits = search(args.query, args.k, args.min_score)
    assert isinstance(hits, _SearchResults)
    best = hits.best_score  # 即使没有块通过阈值，也显示本次检索的最高分。
    print(f"问题：{args.query}")
    for rank, block in enumerate(hits, 1):
        text = " ".join(block["text"].split())  # split() 拆分空白，join() 让多行正文在终端显示成一行。
        preview = text[:60] + ("…" if len(text) > 60 else "")
        print(f"[{rank}] {block['score']:.3f} 《{block['doc']}》#{block['chunk_id']} {preview}")
    if hits:
        print(f"最高分 {best:.3f} ≥ 阈值 {args.min_score:.3f} → {len(hits)} 条结果")
    else:
        print(f"最高分 {best:.3f} < 阈值 {args.min_score:.3f} → 知识库中没有相关内容")
    if args.json:
        results = [{"chunk_id": row["chunk_id"], "doc": row["doc"], "score": round(row["score"], 4)} for row in hits]
        payload = {"query": args.query, "threshold": args.min_score, "hit": bool(hits), "results": results}
        print(json.dumps(payload, ensure_ascii=False))  # dumps() 将结果变成一行 JSON，保留中文。

if __name__ == "__main__":
    try:
        main()
    except APITimeoutError:
        raise SystemExit("向量接口超时，请检查网络后重试。") from None
    except APIError as exc:
        status = getattr(exc, "status_code", None)
        hints = {401: "密钥验证失败（401），请检查 SILICONFLOW_API_KEY。", 402: "账户余额不足（402），请检查余额。"}
        raise SystemExit(hints.get(status, f"向量请求失败（{status or type(exc).__name__}）。")) from None
    except (OSError, ValueError, EOFError) as exc:
        raise SystemExit(f"检索失败：{exc}") from None
