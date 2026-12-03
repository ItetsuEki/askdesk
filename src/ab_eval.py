"""用同一模型对照无 RAG 和有 RAG 的回答，供人工评分。"""

import argparse
import os
import re
from contextlib import redirect_stdout
from io import StringIO
from time import sleep

from openai import APIError, APITimeoutError, OpenAI

if __package__:
    from . import rag_answer as rag
    from .llm import make_client, require_setting
    from .keyword_baseline import read_jsonl
else:
    import rag_answer as rag
    from llm import make_client, require_setting
    from keyword_baseline import read_jsonl

MAX_CHARS = 80
MIN_SCORE = 0.5


def limit_answer(answer: str) -> str:
    """把两版的报告答案统一限制在 80 字内，并返回单行文本。"""
    text = " ".join(answer.split())  # split() 拆出词段，join() 用空格合并换行。
    if len(text) <= MAX_CHARS:
        return text
    # re.sub() 去掉末尾被截断的引用，例如 [ 或 [12，省略号也占一个字。
    return re.sub(r"\[-?\d*$", "", text[:MAX_CHARS - 1]).rstrip() + "…"


def has_answer(answer: str) -> bool:
    """非空且并非约定的资料不足答复时返回 True。"""
    # rstrip() 去掉句末标点，让「资料里没有提到。」和没有句号的写法都算拒答。
    return bool(answer) and answer.rstrip("。.!！") != "资料里没有提到"


def evaluate_case(client: OpenAI, model: str, case: dict) -> tuple[str, bool, bool]:
    """运行一对问答，返回 Markdown 明细和两版是否有答案。"""
    question = case["question"]
    messages = [{"role": "system", "content": f"你是电商售后客服，回答不超过 {MAX_CHARS} 字"},
                {"role": "user", "content": question}]
    # redirect_stdout() 暂时接收两版的流式输出，终端只保留批跑进度。
    with redirect_stdout(StringIO()):
        raw_a, _ = rag.stream_reply(client, model, messages)
        trace = rag.answer_query(question, k=3, min_score=MIN_SCORE, max_chars=MAX_CHARS)
    answer_a, answer_b = limit_answer(raw_a), limit_answer(trace["answer"])
    # 只列报告正文里还看得到的引用；findall() 提取所有完整编号。
    visible = {int(n) for n in re.findall(r"\[([0-9]+)\]", answer_b)}
    refs = [trace["retrieved"][n - 1]["chunk_id"] for n in trace["citations"] if n in visible]
    suffix = f"  [引用：{'、'.join(refs)}]" if refs else ""
    section = (f"## {case['id']}. {question}  （{case['type']}）\n"
               f"**标准答案要点**：{case['expect']}  \n"
               f"**A 无 RAG**：{answer_a}  \n"
               f"**B 有 RAG**：{answer_b}{suffix}  \n"
               "**判定**：A □对 □编 □半对   B □对 □编 □半对 □拒答")
    return section, has_answer(answer_a), not trace["refused"] and has_answer(answer_b)


def main() -> None:
    """按原题序批跑，写出人工对照报告并打印汇总。"""
    parser = argparse.ArgumentParser(description="生成同题同模型的 RAG 对照报告")  # 创建命令行解析器。
    parser.parse_args()  # parse_args() 支持 --help，并拒绝未知参数。
    rag.load_env(rag.ROOT / ".env")
    data = rag.ROOT / os.getenv("DATA_DIR", "data")  # getenv() 读取数据目录配置。
    cases = read_jsonl(data / "eval" / "rag_cases.jsonl", "请先准备 RAG 评测集。", ("question", "type", "expect"))
    model = require_setting("CHAT_MODEL")  # RAG 入口也从同一个环境变量读模型名。
    sections = [f"# RAG 对照评测\n\n模型：{model}，两版上限：{MAX_CHARS} 字，B 版阈值：{MIN_SCORE}"]
    count_a = count_b = 0
    with make_client() as client:
        for index, case in enumerate(cases, 1):
            print(f"[{index}/{len(cases)}] {case['question']}", flush=True)
            section, has_a, has_b = evaluate_case(client, model, case)
            sections.append(section)
            count_a += has_a
            count_b += has_b
            if index < len(cases):
                sleep(0.5)  # sleep() 暂停两题之间的请求，最后一道题后直接写报告。
    summary = f"共 {len(cases)} 题，A 版有答案 {count_a} 条，B 版有答案 {count_b} 条。"
    target = rag.ROOT / "out" / "ab_report.md"
    target.parent.mkdir(parents=True, exist_ok=True)  # mkdir() 创建报告目录，目录已存在时继续。
    target.write_text("\n\n".join([*sections, summary]) + "\n", encoding="utf-8")  # 写入完整 UTF-8 报告。
    print(summary)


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
        raise SystemExit(f"对照评测失败：{exc}") from None
