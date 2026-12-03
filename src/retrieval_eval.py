"""使用公开的向量检索函数评测 Hit@1、Hit@3 和 MRR。"""

import json
import os
from pathlib import Path

from openai import APIError, APITimeoutError

if __package__:  # 同时支持直接运行和作为模块导入。
    from .embed import ROOT, load_env
    from .hit_rule import hit_rank
    from .keyword_baseline import read_jsonl
    from .retrieve import search
else:
    from embed import ROOT, load_env
    from hit_rule import hit_rank
    from keyword_baseline import read_jsonl
    from retrieve import search


def evaluate(cases: list[dict]) -> list[dict]:
    """逐题检索一次，打印排名和汇总，并返回报告明细。"""
    rows = []
    hit1 = hit3 = 0
    reciprocal_sum = 0.0
    for case in cases:
        question = case["question"]
        top = search(question, k=3, min_score=0)
        rank = hit_rank(top, case)  # 与关键词评测共用主标注和备选答案的口径。
        hit = rank is not None
        hit1 += rank == 1
        hit3 += hit
        reciprocal_sum += 1 / rank if hit else 0.0  # 未命中的题也留在分母里。
        # round() 只处理写入报告的分数，保留 search() 已确定的顺序。
        top3 = [{"chunk_id": block["chunk_id"], "doc": block["doc"], "score": round(block["score"], 4)}
                for block in top]
        rows.append({"id": case["id"], "question": question, "rank": rank, "hit": hit, "top3": top3})
        top1 = f"{top[0]['chunk_id']} ({top[0]['score']:.3f})" if top else "无"
        print(f"{case['id']} / {question} / {rank if hit else 'MISS'} / Top1 {top1}")
    count = len(cases) or 1  # 空评测集显示 0，避免除以零。
    print(f"Hit@1={hit1 / count:.2%} | Hit@3={hit3 / count:.2%} | MRR={reciprocal_sum / count:.4f}（K=3）")
    return rows


def main() -> None:
    """读取评测集并写入 vector_eval.jsonl，返回 None。"""
    load_env(ROOT / ".env")
    # getenv() 返回数据目录配置；报告跟随关键词评测的目录约定。
    override = os.getenv("DATA_DIR")
    data_dir = ROOT / (override or "data")
    cases = read_jsonl(data_dir / "eval" / "retrieval_cases.jsonl", "请先准备评测集。", ("question", "doc", "key"))
    rows = evaluate(cases)
    target = (data_dir if override else ROOT) / "out" / "vector_eval.jsonl"
    target.parent.mkdir(parents=True, exist_ok=True)  # mkdir() 创建报告目录，已存在时继续。
    # dumps() 将记录序列化为 JSON；write_text() 一次写出所有完成的明细。
    target.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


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
        raise SystemExit(f"评测失败：{exc}") from None
