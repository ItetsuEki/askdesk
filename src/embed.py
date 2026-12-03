"""用 bge-m3 为文本块生成向量，并按块 ID 保存本地缓存。"""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter
import numpy as np
from openai import APIError, APITimeoutError, OpenAI
ROOT = Path(__file__).resolve().parent.parent  # resolve() 返回绝对路径，往上两级找到项目根。
DIM = 1024
BATCH = 32

def load_env(env_path: Path) -> None:
    """沿用 classify.py 的读法加载可选的 .env，返回 None。"""
    # exists() 返回路径是否存在。云服务器可以直接注入环境变量，不一定有 .env。
    if not env_path.exists():
        return
    # read_text() 返回文件文本，splitlines() 把它拆成一行一行。
    for raw in env_path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()  # strip() 返回去掉首尾空白的文本，缩进后的注释也能识别。
        if not line or line.startswith("#") or "=" not in line:
            continue
        # 只按第一个等号切开，等号右边整段都是值。
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip()
        if not key:
            continue
        # 支持 .env 里用成对引号包住值，避免把引号一并送给 SDK。
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        os.environ.setdefault(key, value)  # setdefault() 只在环境变量未设置时填入文件值。

def read_chunks(path: Path) -> dict[str, str]:
    """按文件顺序返回 ID 对应的文本；格式错误或 ID 重复时停止。"""
    chunks = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)  # loads() 把一行 JSON 解析成 Python 值。
        if not isinstance(row, dict) or not all(isinstance(row.get(k), str) for k in ("id", "text")):
            raise ValueError(f"块文件第 {number} 行需要字符串 id 和 text。")
        if row["id"] in chunks:
            raise ValueError(f"块文件第 {number} 行的 id 重复。")
        chunks[row["id"]] = row["text"]
    return chunks

def read_cache(data: Path, rebuild: bool) -> tuple[np.ndarray, list[str]]:
    """返回已有矩阵和 ID；重建或首次运行时返回空缓存。"""
    matrix, ids_path = data / "vectors.npy", data / "vector_ids.json"
    unfinished = (data / "vector_ids.tmp").exists()
    if rebuild or not (matrix.exists() or ids_path.exists() or unfinished):
        return np.empty((0, DIM), dtype=np.float32), []  # empty() 创建指定形状和类型的数组。
    if unfinished or not (matrix.exists() and ids_path.exists()):
        raise ValueError("缓存文件不完整，请用 --rebuild 重建。")
    vectors = np.load(matrix, allow_pickle=False)  # load() 读取矩阵，关闭 pickle。
    ids = json.loads(ids_path.read_text(encoding="utf-8"))
    if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("缓存 ID 不是唯一字符串数组，请用 --rebuild 重建。")
    if not isinstance(vectors, np.ndarray) or vectors.shape != (len(ids), DIM) or vectors.dtype != np.float32:
        raise ValueError("缓存维度、行数或类型不匹配，请用 --rebuild 重建。")
    return vectors, ids

def embed_batches(texts: list[str]) -> tuple[np.ndarray, int]:
    """分批请求并返回归一化矩阵及调用次数，每批最多 32 条。"""
    # getenv() 返回环境变量的值；只在有新块时才读取接口配置。
    names = ("SILICONFLOW_API_KEY", "EMBED_BASE_URL", "EMBED_MODEL")
    key, base_url, model = (os.getenv(name, "").strip() for name in names)
    if not (key and base_url and model):
        raise ValueError("请设置 SILICONFLOW_API_KEY、EMBED_BASE_URL 和 EMBED_MODEL。")
    count = (len(texts) + BATCH - 1) // BATCH
    batches = []
    # OpenAI() 返回兼容接口客户端；关闭自动重试以如实统计请求次数。
    with OpenAI(api_key=key, base_url=base_url, max_retries=0, timeout=30.0) as client:
        for number, start in enumerate(range(0, len(texts), BATCH), 1):
            batch = texts[start:start + BATCH]
            print(f"[{number}/{count}] {len(batch)} 条 …", flush=True)
            response = client.embeddings.create(model=model, input=batch)  # create() 返回向量及其序号。
            rows = sorted(response.data, key=lambda row: row.index)  # sorted() 按序号还原请求顺序。
            if [row.index for row in rows] != list(range(len(batch))):
                raise ValueError("接口返回的向量序号与输入不匹配。")
            vectors = np.asarray([row.embedding for row in rows], dtype=np.float32)  # asarray() 转为数组。
            if vectors.shape != (len(batch), DIM):
                raise ValueError("接口向量维度不等于 1024，请检查 EMBED_MODEL。")
            # norm() 计算每行 L2 长度；归一化成单位向量后，余弦相似度就等于点积。
            lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
            if not (np.isfinite(lengths) & (lengths > 0)).all():  # isfinite() 标记有限值，all() 要求全部通过。
                raise ValueError("接口返回了零向量或非有限数值。")
            batches.append(vectors / lengths)
    return np.concatenate(batches, axis=0), count  # concatenate() 按行顺序拼接各批矩阵。

def update_cache(data: Path, args: argparse.Namespace) -> None:
    """追加或重建缓存，并按需打印 L2 自检，返回 None。"""
    started = perf_counter()  # perf_counter() 返回可用于计算耗时的时钟值。
    chunks = read_chunks(ROOT / args.chunks if args.chunks is not None else data / "chunks" / "struct.jsonl")
    vectors, ids = read_cache(data, args.rebuild)
    cached = set(ids)
    pending = [chunk_id for chunk_id in chunks if chunk_id not in cached]
    print(f"读缓存：命中 {len(chunks) - len(pending)} 条\n需要新算：{len(pending)} 条")
    calls = 0
    if pending:
        added, calls = embed_batches([chunks[chunk_id] for chunk_id in pending])
        vectors = np.concatenate((vectors, added), axis=0)
        ids.extend(pending)  # 向量和 ID 都在末尾按相同顺序追加。
    assert vectors.shape[0] == len(ids), "向量行数与 ID 数量不一致。"
    target = data / "vectors.npy"
    saved = bool(pending or args.rebuild or not target.exists())
    if saved:
        ids_tmp, vectors_tmp = data / "vector_ids.tmp", data / "vectors.tmp.npy"
        ids_tmp.write_text(json.dumps(ids, ensure_ascii=False), encoding="utf-8")  # dumps() 转为 JSON 文本，write_text() 暂存它。
        np.save(vectors_tmp, vectors)  # save() 把数组写入暂存的 NPY 文件。
        # replace() 替换单个目标文件；ID 暂存文件留到最后，便于识别中断的写入。
        vectors_tmp.replace(target)
        ids_tmp.replace(data / "vector_ids.json")
    print(f"维度={vectors.shape[1]} 块数={len(ids)} 本次调用={calls} 次 耗时 {perf_counter() - started:.2f}s")
    print(f"{'已写入' if saved else '沿用缓存'} {target} {vectors.shape}")
    if args.self_check:
        print("每行 L2 长度：", *(f"{n:.3f}" for n in np.linalg.norm(vectors, axis=1)))
        if len(ids):
            print(f"第 1 块与自己的余弦：{vectors[0] @ vectors[0]:.3f}")
        if len(ids) >= 2:
            print(f"第 1 块与第 2 块的余弦：{vectors[0] @ vectors[1]:.3f}")

def main() -> None:
    """解析参数并独占数据目录的缓存写入，结束时释放锁，返回 None。"""
    parser = argparse.ArgumentParser(description="生成并缓存 bge-m3 向量")  # ArgumentParser() 创建解析器。
    parser.add_argument("--chunks", type=Path)  # add_argument() 注册一个选项。
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()  # parse_args() 返回解析后的参数。
    load_env(ROOT / ".env")
    data = ROOT / os.getenv("DATA_DIR", "data")
    data.mkdir(parents=True, exist_ok=True)  # mkdir() 创建目录，已有数据目录时继续。
    lock = data / ".embed.lock"
    lock.mkdir()  # 原子创建锁目录，已有另一个任务时会失败，而不会同时改写缓存。
    try:
        update_cache(data, args)
    finally:
        lock.rmdir()  # rmdir() 删除空的锁目录，让下次运行可以进入。

if __name__ == "__main__":
    try:
        main()
    except APITimeoutError:
        raise SystemExit("向量接口超时，请检查网络后重试。") from None
    except APIError as exc:
        status = getattr(exc, "status_code", None)
        hints = {401: "密钥验证失败（401），请检查 SILICONFLOW_API_KEY。", 402: "账户余额不足（402），请检查余额。"}
        raise SystemExit(hints.get(status, f"向量请求失败（{status or type(exc).__name__}）。")) from None
    except (OSError, ValueError, AssertionError, EOFError) as exc:
        raise SystemExit(f"向量任务失败：{exc}") from None
