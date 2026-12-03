"""离线检查评测集里的文档名、答案关键词和用例格式。"""
import argparse
import json
import os
from collections import Counter
from pathlib import Path
if __package__:
    from .hit_rule import hit_rank
else:
    from hit_rule import hit_rank

ROOT = Path(__file__).resolve().parent.parent  # resolve() 返回绝对路径，从 src 往上两级定位项目根。

def read_jsonl(path: Path, hint: str) -> list[tuple[int, dict | None, str]]:
    """返回每行的行号、对象和错误信息，文件无法读取时给出提示。"""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()  # 读取并拆成行，末尾换行不额外算一行。
    except FileNotFoundError:
        raise SystemExit(f"找不到 {path}。{hint}") from None
    except (OSError, UnicodeError):
        raise SystemExit(f"无法按 UTF-8 读取 {path}。") from None
    rows = []
    for number, line in enumerate(lines, 1):
        try:
            row = json.loads(line)  # loads() 将 JSON 文本转成 Python 值。
        except json.JSONDecodeError:
            rows.append((number, None, "JSON 格式有误"))
            continue
        rows.append((number, row, "") if isinstance(row, dict) else (number, None, "应为 JSON 对象"))
    return rows

def check_case(case: dict, ids: Counter, docs: dict[str, list[dict]]) -> tuple[str, str]:
    """检查单条用例，返回状态与说明；失败优先于警告。"""
    case_id, question, doc, key = (case.get(name) for name in ("id", "question", "doc", "key"))
    if type(case_id) not in (int, str) or case_id == "":
        return "FAIL", "id 必须是整数或非空字符串"
    if ids[case_id] > 1:
        return "FAIL", "id 重复"
    if not isinstance(question, str) or not question.strip():
        return "FAIL", "question 不能为空"
    if not isinstance(key, str) or len(key) < 2:
        return "FAIL", "key 至少需要 2 个字符"
    if not isinstance(doc, str) or doc not in docs:
        return "FAIL", f"块文件中不存在 doc《{doc}》"
    if hit_rank(docs[doc], {"doc": doc, "key": key}) is None:
        return "FAIL", f"{key} —— key 不在 doc《{doc}》的任何块里"
    alternatives = case.get("also_ok", [])
    if not isinstance(alternatives, list):
        return "FAIL", "also_ok 必须是数组"
    for index, candidate in enumerate(alternatives, 1):
        alt_doc = candidate.get("doc") if isinstance(candidate, dict) else None
        if not isinstance(alt_doc, str) or alt_doc not in docs:
            return "FAIL", f"also_ok 第 {index} 项的 doc《{alt_doc}》不存在"
        # 单独检查每个备选，避免有效的主标注或其他备选掩盖错误。
        if "key" in candidate and (not isinstance(candidate["key"], str) or hit_rank(docs[alt_doc], {"doc": alt_doc, "key": candidate["key"]}) is None):
            return "FAIL", f"also_ok 第 {index} 项的 key 必须是 doc《{alt_doc}》块中存在的字符串"
    others = sorted(name for name, blocks in docs.items() if name != doc and hit_rank(blocks, {"doc": name, "key": key}) is not None)
    warnings = ["的 also_ok 未指定 key —— 该文档下所有块都会算命中，判定过宽"] if any("key" not in item for item in alternatives) else []
    if others:
        names = "、".join(f"《{name}》" for name in others)
        warnings.append(f"{key} —— 该 key 也出现在{names}，判定可能被稀释")
    return ("WARN", "；".join(warnings)) if warnings else ("PASS", f"{doc} / {key}")

def main() -> int:
    """加载文件并打印校验结果，有 FAIL 返回 1，否则返回 0。"""
    # ArgumentParser() 创建参数解析器；type=Path 让选项值直接成为路径对象。
    parser = argparse.ArgumentParser(description="离线校验检索评测集")
    parser.add_argument("--chunks", type=Path, help="块文件路径，默认 data/chunks/struct.jsonl")
    args = parser.parse_args()  # parse_args() 返回解析后的参数。
    # getenv() 读取数据目录配置，所有相对路径以项目根为准。
    data_dir = ROOT / os.getenv("DATA_DIR", "data")
    path = ROOT / args.chunks if args.chunks is not None else data_dir / "chunks" / "struct.jsonl"
    strategy = path.stem if path.stem in {"fixed", "heading", "struct"} else "struct"
    docs: dict[str, list[dict]] = {}
    hint = f"请先运行 py src/chunk_{strategy}.py，再核对 --chunks 路径。"
    for number, row, error in read_jsonl(path, hint):
        if row is None or not all(isinstance(row.get(name), str) for name in ("doc", "text")):
            raise SystemExit(f"[FAIL] {path} 第 {number} 行：{error or '需要字符串 doc 和 text'}。")
        # setdefault() 返回该文档的块列表，首次遇到文档时先建一个空列表。
        docs.setdefault(row["doc"], []).append(row)

    cases = read_jsonl(data_dir / "eval" / "retrieval_cases.jsonl", "请手工准备标注，每行填写 id、question、doc、key。")
    # Counter 先统计每个 ID 的出现次数，让所有重复项都能被标为失败。
    ids = Counter(row["id"] for _, row, _ in cases if row is not None and type(row.get("id")) in (int, str))
    failures = warnings = 0
    for number, row, error in cases:
        case_id = row.get("id", "?") if row is not None else "?"
        status, detail = check_case(row, ids, docs) if row is not None else ("FAIL", f"第 {number} 行 {error}")
        # 合并说明里的换行，保持每条用例正好打印一行。
        print(f"[{status}] id={case_id} {detail}".replace("\r", " ").replace("\n", " "))
        failures += status == "FAIL"
        warnings += status == "WARN"

    print("----------------------------------")
    # 警告仍属于通过，所以通过数只扣掉失败项。
    print(f"共 {len(cases)} 条：通过 {len(cases) - failures} / 失败 {failures} / 警告 {warnings}")
    return 1 if failures else 0

if __name__ == "__main__":
    raise SystemExit(main())
