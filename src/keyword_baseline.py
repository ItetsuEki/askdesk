"""离线运行字面匹配检索，并评估命中率和平均倒数排名。"""
import argparse
import json
import os
import re
from pathlib import Path

if __package__:
    from .hit_rule import hit_rank
else:
    from hit_rule import hit_rank

# resolve() 返回脚本的绝对路径，往上两级找到项目根。
ROOT = Path(__file__).resolve().parent.parent


def normalize(text: str) -> str:
    """按约定的固定正则归一化文本，返回小写字符串。"""
    # re.sub() 将匹配的字符替换为空串，lower() 返回小写文本。
    return re.sub(r"[^\w\u4e00-\u9fa5]", "", text).lower()


def read_jsonl(path: Path, hint: str, text_fields: tuple[str, ...]) -> list[dict]:
    """读取并校验 JSONL，缺文件或格式错误时说明原因并退出。"""
    rows = []
    try:
        # open() 返回文件对象，逐行读取以便报错时指出原文件行号。
        with path.open(encoding="utf-8") as source:
            for line_no, line in enumerate(source, 1):
                if not line.strip():  # strip() 去掉首尾空白，空行不算一条记录。
                    continue
                try:
                    row = json.loads(line)  # loads() 将一行 JSON 转成 Python 对象。
                except json.JSONDecodeError:
                    raise SystemExit(f"{path} 第 {line_no} 行的 JSON 格式有误。") from None
                if not isinstance(row, dict) or "id" not in row or not all(isinstance(row.get(f), str) for f in text_fields):
                    raise SystemExit(f"{path} 第 {line_no} 行缺字段或字段类型不正确。")
                rows.append(row)
    except FileNotFoundError:
        raise SystemExit(f"找不到 {path}。{hint}") from None
    except (OSError, UnicodeError) as exc:
        raise SystemExit(f"无法按 UTF-8 读取 {path}（{type(exc).__name__}）。") from None
    return rows


def _query_grams(question: str) -> set[str]:
    """返回归一化查询中所有不重复的相邻二元组。"""
    query = normalize(question)
    # 集合让重复出现的 2-gram 只计一次；不足两个字符时集合为空。
    return {query[i:i + 2] for i in range(len(query) - 1)}


def _coverage(grams: set[str], normalized_text: str) -> float:
    """返回块文本对查询二元组的覆盖率；没有查询二元组时返回 0。"""
    return sum(gram in normalized_text for gram in grams) / len(grams) if grams else 0.0


def score_keyword(query: str, text: str) -> float:
    """给原始查询和块正文打分，供混合检索复用原有的字面匹配规则。"""
    return _coverage(_query_grams(query), normalize(text))


def retrieve(question: str, index: list[tuple[dict, str]], k: int) -> list[tuple[dict, float]]:
    """返回按分数降序和块 ID 升序排列的前 k 条。"""
    # 批量评测继续复用已归一化的块，每题只提取一次查询二元组。
    grams = _query_grams(question)
    scored = [(chunk, _coverage(grams, text)) for chunk, text in index]
    # sorted() 返回排序后的列表，分数取负实现降序，并列时用 ID 保证可复现。
    return sorted(scored, key=lambda pair: (-pair[1], pair[0]["id"]))[:k]


def evaluate(index: list[tuple[dict, str]], cases: list[dict], k: int, target: Path) -> None:
    """打印命中率和逐题明细，写入 JSONL 后返回 None。"""
    rows = []
    hit1 = hit3 = 0
    reciprocal_sum = 0.0
    for case in cases:
        question = case["question"]
        # 至少取前三名，--k 再小也能独立统计 Hit@3、保存 top3。
        top = retrieve(question, index, max(3, k))
        results = [{"chunk_id": ch["id"], "doc": ch["doc"], "text": ch["text"], "score": score} for ch, score in top]
        first = hit_rank(results, case)  # 用共同规则检查原文，并接受 also_ok 里的备选答案。
        rank = first if first is not None and first <= k else None
        hit1 += first == 1
        hit3 += first is not None and first <= 3
        reciprocal_sum += 1 / rank if rank is not None else 0
        top3 = [{"chunk_id": ch["id"], "doc": ch["doc"], "score": score} for ch, score in top[:3]]
        rows.append({"id": case["id"], "question": question, "rank": rank, "hit": rank is not None, "top3": top3})
        top1 = f"{top[0][0]['id']} ({top[0][1]:.2f})" if top else "无"
        print(f"{case['id']} / {question} / {rank if rank is not None else 'MISS'} / Top1 {top1}")
    count = len(cases) or 1  # 空评测集也可以输出 0，避免除以零。
    print(f"Hit@1={hit1 / count:.2%} | Hit@3={hit3 / count:.2%} | MRR={reciprocal_sum / count:.4f}（K={k}）")
    # mkdir() 创建所需父目录，存在时继续；write_text() 覆盖上次明细。
    target.parent.mkdir(parents=True, exist_ok=True)
    # dumps() 序列化单条记录，join() 将各条记录拼成按行存放的文本。
    target.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def main() -> None:
    """读取命令行和数据，执行单条查询或批量评测，返回 None。"""
    # ArgumentParser() 创建参数解析器；互斥组要求两种模式恰选一种。
    parser = argparse.ArgumentParser(description="离线字面匹配检索")
    mode = parser.add_mutually_exclusive_group(required=True)
    # add_argument() 注册命令行选项，store_true 让 --eval 成为布尔开关。
    mode.add_argument("--query")
    mode.add_argument("--eval", action="store_true")
    parser.add_argument("--chunks", type=Path)
    parser.add_argument("--k", type=int, default=3)
    args = parser.parse_args()  # parse_args() 返回本次输入的参数和默认值。
    if args.k < 1:
        parser.error("--k 必须大于 0")  # error() 打印用法并退出。

    # getenv() 返回环境变量的值；显式指定数据目录时，把报告也写在该目录下。
    override = os.getenv("DATA_DIR")
    data_dir = ROOT / (override or "data")
    out_dir = (data_dir if override else ROOT) / "out"
    chunk_path = ROOT / args.chunks if args.chunks is not None else data_dir / "chunks" / "struct.jsonl"
    strategy = chunk_path.stem if chunk_path.stem in {"fixed", "heading", "struct"} else "struct"
    chunks = read_jsonl(chunk_path, f"可运行 py src/chunk_{strategy}.py 生成块文件，再检查 --chunks 路径。", ("id", "doc", "text"))
    index = [(chunk, normalize(chunk["text"])) for chunk in chunks]  # 批量查询复用已归一化的块。
    if args.eval:
        hint = "请手工准备评测集，每行写一个含 id、question、doc、key 的 JSON。"
        cases = read_jsonl(data_dir / "eval" / "retrieval_cases.jsonl", hint, ("question", "doc", "key"))
        evaluate(index, cases, args.k, out_dir / "keyword_eval.jsonl")
        return
    print(f"查询：{args.query}")
    for i, (chunk, score) in enumerate(retrieve(args.query, index, args.k), 1):
        preview = " ".join(chunk["text"][:30].split())  # 只预览原文前 30 字，合并换行便于逐条阅读。
        print(f"[{i}] {score:.2f} 《{chunk['doc']}》#{chunk['id']} {preview}")


if __name__ == "__main__":
    main()
