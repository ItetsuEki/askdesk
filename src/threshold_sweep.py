"""用同一份检索结果比较多档拒答阈值。"""
import argparse
import os
from math import isfinite
from pathlib import Path
from openai import APIError, APITimeoutError

if __package__:
    from . import rag_answer as rag
    from .keyword_baseline import read_jsonl
    from .retrieve import search
else:
    import rag_answer as rag
    from keyword_baseline import read_jsonl
    from retrieve import search

def parse_scores(value: str) -> list[float]:
    """把逗号分隔的阈值转成去重、升序的浮点数列表。"""
    try:
        scores = sorted({float(token) for token in value.split(",")})  # split() 按逗号拆分。
    except ValueError:
        raise argparse.ArgumentTypeError("阈值必须是逗号分隔的数字。") from None
    if not all(isfinite(score) for score in scores):
        raise argparse.ArgumentTypeError("阈值必须是有限数字。")
    return scores

def passes(row: dict, threshold: float) -> bool:
    """有候选且最高分达到阈值时返回 True。"""
    return row["top1"] is not None and row["top1"] >= threshold

def make_report(rows: list[dict], scores: list[float]) -> tuple[str, float]:
    """在本地统计各档结果，返回 Markdown 和最优阈值。"""
    lines = ["# 阈值扫描", "", "| ID | 类型 | Top1 | 问题 |", "|---:|---|---:|---|"]
    # sorted() 返回新列表，最高分在前，没有候选的排最后。
    for row in sorted(rows, key=lambda r: -r["top1"] if r["top1"] is not None else float("inf")):
        case = row["case"]
        score = f"{row['top1']:.4f}" if row["top1"] is not None else "无候选"
        lines.append(f"| {case['id']} | {case['type']} | {score} | {case['question']} |")
    lines += ["", "## 曲线表", "", "以下统计是否通过阈值，答案正确性由人工判定。", "",
              "| 阈值 | 拒答 | 漏答(可答题被拒) | 越界(不可答题被答) | 可答答出 |", "|---:|---:|---:|---:|---:|"]
    answerable = sum(row["case"]["type"] == "可答" for row in rows)
    choices = []
    for threshold in scores:
        refused = [row for row in rows if not passes(row, threshold)]
        missed = sum(row["case"]["type"] == "可答" for row in refused)
        answered = answerable - missed
        over = len(rows) - len(refused) - answered  # 放行总数减掉被放行的可答题。
        label = f"{threshold:.2f}" if threshold == round(threshold, 2) else str(threshold)
        lines.append(f"| {label} | {len(refused)} | {missed} | {over} | {answered} |")
        choices.append((missed + over, missed, threshold))
    # min() 按元组逐项比较；两项代价都相同时取较小的阈值。
    errors, missed, best = min(choices)
    lines += ["", f"最优阈值：{best:g}（漏答 + 越界 = {errors}，漏答 {missed}）"]
    return "\n".join(lines) + "\n", best

def generate_once(rows: list[dict], data: Path) -> None:
    """对每道已经通过至少一档阈值的题生成一次，返回 None。"""
    if not rows:
        return
    headings = rag.load_headings(data / "chunks" / "struct.jsonl")
    model = rag.require_setting("CHAT_MODEL")
    with rag.make_client() as client:
        for row in rows:
            print(f"生成：{row['case']['question']}", flush=True)
            # 使用已有候选构造提示词，避免走会重新检索的问答入口。
            messages = rag.build_messages(row["case"]["question"], row["blocks"], headings)
            rag.stream_reply(client, model, messages)

def main() -> None:
    """读评测集、写出阈值曲线并执行去重后的生成调用。"""
    parser = argparse.ArgumentParser(description="扫描 RAG 拒答阈值")  # ArgumentParser() 创建解析器。
    parser.add_argument("--scores", type=parse_scores, default="0.45,0.50,0.55,0.60,0.65,0.70")  # 注册阈值选项。
    scores = parser.parse_args().scores  # parse_args() 返回转换后的阈值参数。
    rag.load_env(rag.ROOT / ".env")
    data = rag.ROOT / os.getenv("DATA_DIR", "data")  # getenv() 读取数据目录配置。
    cases = read_jsonl(data / "eval" / "rag_cases.jsonl", "请先准备 RAG 评测集。", ("question", "type"))
    if any(case["type"] not in {"可答", "不可答"} for case in cases):
        raise ValueError("每题的 type 必须是可答或不可答。")
    rows = []
    for case in cases:
        # 检索阶段保留真实 Top1，之后的阈值都用同一次请求的分数。
        blocks = search(case["question"], k=3, min_score=float("-inf"))
        rows.append({"case": case, "blocks": blocks, "top1": blocks[0]["score"] if blocks else None})
    report, best = make_report(rows, scores)
    target = rag.ROOT / "out" / "threshold_sweep.md"
    target.parent.mkdir(parents=True, exist_ok=True)  # mkdir() 创建报告目录。
    target.write_text(report, encoding="utf-8")  # write_text() 写出本轮报告。
    eligible = [row for row in rows if passes(row, scores[0])]
    generate_once(eligible, data)  # 过最低阈值就至少有一档放行，生成的结果可供所有放行档位共用。
    print(f"检索 {len(rows)} 次，生成 {len(eligible)} 次。最优阈值：{best:g}")

if __name__ == "__main__":
    try:
        main()
    except APITimeoutError:
        raise SystemExit("请求超时，请检查网络后重试。") from None
    except (APIError, OSError, ValueError, EOFError) as exc:
        note = type(exc).__name__ if isinstance(exc, APIError) else str(exc)
        raise SystemExit(f"阈值扫描失败：{note}") from None
