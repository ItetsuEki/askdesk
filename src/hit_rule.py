"""关键词检索和向量检索共用的命中判定。"""


def hit_rank(results: list[dict], case: dict) -> int | None:
    """返回第一个命中的排名（从 1 开始），没有命中时返回 None。

    results 的每个元素含 chunk_id、doc、text、score。
    主标注和 also_ok 都可命中，省略 key 的候选只要求 doc 相同。
    """
    candidates = [case, *case.get("also_ok", [])]
    # 外层按结果顺序找，排在前面的备选答案可以先于主标注命中。
    for rank, block in enumerate(results, 1):
        for candidate in candidates:
            if block["doc"] == candidate["doc"] and ("key" not in candidate or candidate["key"] in block["text"]):
                return rank
    return None
