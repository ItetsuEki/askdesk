"""逐题执行 RAG 问答，把结果整理成可人工判定的报告。"""

import argparse
import json
import os
from math import isfinite
from pathlib import Path
from time import sleep

from openai import APIError, APITimeoutError

if __package__:  # 同时支持作为模块导入和直接运行脚本。
    from .embed import ROOT, load_env
    from .keyword_baseline import read_jsonl
    from .rag_answer import DEFAULT_MIN_SCORE, answer_query
else:
    from embed import ROOT, load_env
    from keyword_baseline import read_jsonl
    from rag_answer import DEFAULT_MIN_SCORE, answer_query


def run_case(question: str, min_score: float, trace_path: Path, *, k: int = 3) -> dict:
    """调用现有问答入口，返回它为本题新追加的追踪记录。"""
    # stat().st_size 是文件字节数。先记下位置，避免把以前问过的同一句当成本轮结果。
    offset = trace_path.stat().st_size if trace_path.exists() else 0
    answer_query(question, k=k, min_score=min_score)
    # open() 以二进制打开日志，seek() 移到字节偏移处，避开中文字符长度差异。
    with trace_path.open("rb") as trace:
        trace.seek(offset)
        matches = []
        for line in trace:
            if not line.strip():
                continue
            row = json.loads(line)  # loads() 把一行 UTF-8 JSON 解析成字典。
            if row["query"] == question:
                matches.append(row)
    if len(matches) != 1:
        raise ValueError(f"无法唯一定位本题的追踪记录：{question}")
    return matches[0]


def render_case(case: dict, trace: dict) -> str:
    """返回单题的 Markdown 明细，留空人工判定项。"""
    blocks = trace["retrieved"]
    best = f"{blocks[0]['score']:.2f}" if blocks else "无候选"
    # 引用编号从 1 开始，retrieved 列表从下标 0 开始。
    citations = " ".join(f"[{n}] {blocks[n - 1]['chunk_id']}" for n in trace["citations"]) or "无"
    answer = " ".join(trace["answer"].split())  # split() 和 join() 把多行流式回答合并为一行。
    return (f"## {case['id']}. {case['question']}  （类型：{case['type']}）\n"
            f"**检索最高分**：{best}  \n"
            f"**答案**：{answer}  \n"
            f"**引用**：{citations}  \n"
            "**人工判定**：□ 对  □ 错  □ 拒答  □ 该拒答却答了")


def main() -> None:
    """批量运行评测并写出人工报告，最后打印汇总。"""
    parser = argparse.ArgumentParser(description="生成 RAG 人工评测报告")  # ArgumentParser() 创建解析器。
    parser.add_argument("--min-score", type=float, default=DEFAULT_MIN_SCORE, help=f"拒答阈值，默认 {DEFAULT_MIN_SCORE:g}")
    parser.add_argument("--k", type=int, default=3, help="每题检索块数，默认 3")
    parser.add_argument("--cases", type=Path, help="题集路径，默认 data/eval/rag_cases.jsonl")
    parser.add_argument("--out", type=Path, default=Path("out/rag_answers.md"), help="报告路径，默认 out/rag_answers.md")
    args = parser.parse_args()  # parse_args() 返回解析后的参数。
    if not isfinite(args.min_score):
        parser.error("--min-score 必须是有限数字。")
    load_env(ROOT / ".env")
    data = ROOT / os.getenv("DATA_DIR", "data")  # getenv() 读取数据目录配置。
    # 显式路径以项目根为准；省略 --cases 时继续使用配置的数据目录。
    cases_path = ROOT / args.cases if args.cases is not None else data / "eval" / "rag_cases.jsonl"
    cases = read_jsonl(cases_path, "请先准备 RAG 评测集。", ("question", "type", "expect"))
    out = ROOT / "out"
    sections = [f"# RAG 回答评测\n\nTop-K：{args.k}，拒答阈值：{args.min_score:g}"]
    refusals = cited = latency = 0
    for i, case in enumerate(cases, 1):
        print(f"[{i}/{len(cases)}] {case['question']}", flush=True)
        trace = run_case(case["question"], args.min_score, out / "rag_trace.jsonl", k=args.k)
        sections.append(render_case(case, trace))
        refusals += trace["refused"]
        cited += bool(trace["citations"])
        latency += trace["latency_ms"]
        if i < len(cases):
            sleep(0.5)  # sleep() 在两题之间暂停，最后一题之后不用等待。
    target = ROOT / args.out
    target.parent.mkdir(parents=True, exist_ok=True)  # mkdir() 创建报告所在目录，已存在时继续。
    # write_text() 一次写出已完成的报告，统一使用 UTF-8。
    target.write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    average = round(latency / len(cases)) if cases else 0
    print(f"共 {len(cases)} 题，拒答 {refusals} 题，有引用 {cited} 题，平均耗时 {average} ms")


if __name__ == "__main__":
    try:
        main()
    except APITimeoutError:
        raise SystemExit("请求超时，请检查网络后重试。") from None
    except APIError as exc:
        status = getattr(exc, "status_code", None)
        hint = "请检查硅基流动或 DeepSeek 的密钥。" if status == 401 else "请稍后重试。"
        raise SystemExit(f"请求失败（{status or type(exc).__name__}），{hint}") from None
    except (OSError, ValueError, EOFError) as exc:
        raise SystemExit(f"评测失败：{exc}") from None
