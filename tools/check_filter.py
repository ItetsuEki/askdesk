"""对比"日期过滤"开关对检索结果的影响（人工看结果，不做断言）。

用法：
    py tools/check_filter.py

思路：固定同一个问题，只改"过滤开关 + 生效日期"，打印每次命中的块。
     A 过滤关          → 应出现 2027 版
     B 过滤开 2026-06  → 不应出现 2027 版（还没生效）
     C 过滤开 2027-06  → 应重新出现 2027 版（已生效）
只看有没有 "2027版" 的块，就能判断过滤是真生效还是假生效。
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from retrieve import search  # noqa: E402  （放在路径设置之后导入）

QUERY = "2027年签收的订单整机保修多久"


def show(title: str, **kwargs) -> None:
    """跑一次检索并打印结果，最后给一句"含不含 2027 版"的结论。"""
    print(f"\n=== {title} ===")
    try:
        rows = search(QUERY, k=6, **kwargs)
    except Exception as exc:  # 参数名或实现有变时给一句人话，而不是堆栈
        print(f"调用失败：{type(exc).__name__}: {exc}")
        return

    if not rows:
        print("（没有命中任何块）")
        return

    for row in rows:
        date = row.get("effective_date", "") or "-"
        print(f"  {row['chunk_id']:<42} {row['score']:.3f}  {date}")

    has_2027 = any("2027版" in row["chunk_id"] for row in rows)
    print(f"  -> 含 2027 版：{'是' if has_2027 else '否'}")


if __name__ == "__main__":
    print(f"问题：{QUERY}")
    show("A. 过滤关（期望：出现 2027 版）", use_date_filter=False)
    show("B. 过滤开 as_of=2026-06-01（期望：不出现）",
         use_date_filter=True, as_of_date="2026-06-01")
    show("C. 过滤开 as_of=2027-06-01（期望：重新出现）",
         use_date_filter=True, as_of_date="2027-06-01")
