"""把现有向量快照同步到 OpenSearch，并组合中文词项和向量召回。"""
import hashlib
import json
import os
from pathlib import Path

import httpx

from src.keyword_baseline import score_keyword
from src.retrieve import embed_query, load_index


def engine() -> httpx.Client:
    """返回 OpenSearch 本地客户端；地址由部署环境提供。"""
    return httpx.Client(base_url=os.environ["ASKDESK_SEARCH_URL"], timeout=15)


def load_blocks(data: Path) -> list[dict]:
    """读取本地切块，供离线预览使用。"""
    return [json.loads(line) for line in (data / "chunks/struct.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]


def eligible(block: dict, category: str, as_of: str) -> bool:
    """判断块是否满足分类和生效日期约束；空日期无法参与日期筛选。"""
    effective = block.get("effective_date") or ""
    return (not category or block.get("category") == category) and (not as_of or bool(effective and effective <= as_of))


def preview_blocks(data: Path, query: str, category: str, as_of: str) -> list[dict]:
    """完全离线地返回可展示的原文片段，片段的词项分可用于拒答。"""
    rows = [dict(b, score=score_keyword(query, b["text"])) for b in load_blocks(data) if eligible(b, category, as_of)]
    return sorted((b for b in rows if b["score"] >= 0.3), key=lambda b: (-b["score"], b["id"]))[:3]


def index_name(data: Path) -> str:
    """根据映射版本和数据内容决定索引名。"""
    digest = hashlib.sha256()
    for name in ("chunks/struct.jsonl", "vectors.npy", "vector_ids.json"):
        digest.update((data / name).read_bytes())
    # 新映射单独命名，避免继续用自动推断成 date 的旧索引。
    return "askdesk-v2-schema2-" + digest.hexdigest()[:20]


def sync_index(data: Path) -> int:
    """使用现有文档向量建搜索索引，不把知识库重新发送给向量服务。"""
    index = index_name(data)
    vectors, ids, blocks = load_index(data)
    if index_name(data) != index:
        raise ValueError("本地索引刚刚发生变化，请重新同步。")
    with engine() as client:
        # HEAD /{index} 只检查索引是否存在，404 时先创建映射再批量写入。
        exists = client.head(f"/{index}")
        if exists.status_code != 404:
            exists.raise_for_status()
        else:
            schema = {"settings": {"index.knn": True, "number_of_replicas": 0}, "mappings": {"properties": {
                "text": {"type": "text", "analyzer": "cjk"},
                "category": {"type": "keyword"},
                # 按 YYYY-MM-DD 比较时字符串顺序等于日期顺序，也允许未知日期为空。
                "effective_date": {"type": "keyword"},
                "vector": {"type": "knn_vector", "dimension": vectors.shape[1], "method": {
                    "name": "hnsw", "engine": "lucene", "space_type": "cosinesimil"}},
            }}}
            response = client.put(f"/{index}", json=schema)
            if not (response.status_code == 400 and response.json().get("error", {}).get("type") == "resource_already_exists_exception"):
                response.raise_for_status()
        for start in range(0, len(ids), 128):
            lines = []
            for i in range(start, min(start + 128, len(ids))):
                cid = ids[i]
                lines.extend((json.dumps({"index": {"_id": cid}}),
                              json.dumps(dict(blocks[cid], vector=vectors[i].tolist()), ensure_ascii=False)))
            response = client.post(f"/{index}/_bulk", params={"refresh": "wait_for"}, content="\n".join(lines) + "\n",
                                   headers={"Content-Type": "application/x-ndjson"})
            response.raise_for_status()
            if response.json().get("errors"):
                raise ValueError("搜索索引存在写入失败，请重新同步。")
        count = client.get(f"/{index}/_count").raise_for_status().json()["count"]
    if count != len(ids):
        raise ValueError("搜索索引块数不一致。")
    return count


def retrieve(data: Path, query: str, category: str, as_of: str, k: int) -> list[dict]:
    """先过滤可用政策，再召回、融合与重排，返回供模型引用的原文块。"""
    index = index_name(data)
    filters = []
    if category:
        filters.append({"term": {"category": category}})
    if as_of:
        filters.extend(({"range": {"effective_date": {"lte": as_of}}}, {"exists": {"field": "effective_date"}}))
    filters_query = {"bool": {"filter": filters, "must_not": [{"term": {"effective_date": ""}}] if as_of else []}}
    with engine() as client:
        if client.get(f"/{index}/_count").raise_for_status().json()["count"] != len(json.loads((data / "vector_ids.json").read_text(encoding="utf-8"))):
            raise ValueError("索引还未同步完整。")
        vector = embed_query(query).tolist()
        keyword = {"bool": {"must": [{"match": {"text": query}}, filters_query]}}
        semantic = {"knn": {"vector": {"vector": vector, "k": 24, "filter": filters_query}}}
        fused = {}
        for body in (keyword, semantic):
            response = client.post(f"/{index}/_search", json={"size": 24, "_source": {"excludes": ["vector"]}, "query": body})
            response.raise_for_status()
            for rank, hit in enumerate(response.json()["hits"]["hits"], 1):
                cid = hit["_id"]
                row = fused.setdefault(cid, dict(hit["_source"], score=0.0))
                # 以排名合并两路召回，避免直接比较量纲不同的关键词和向量分。
                row["score"] += 1 / (60 + rank)
    candidates = sorted(fused.values(), key=lambda row: (-row["score"], row["id"]))[:24]
    if not candidates:
        return []
    # 排序接口接收问题和候选原文，调用前须由部署方明确选择该数据流。
    url = os.environ["ASKDESK_RERANK_URL"]
    response = httpx.post(url, headers={"Authorization": "Bearer " + os.environ["SILICONFLOW_API_KEY"]}, json={
        "model": os.getenv("ASKDESK_RERANK_MODEL", "BAAI/bge-reranker-v2-m3"),
        "query": query, "documents": [item["text"] for item in candidates], "top_n": k,
    }, timeout=30)
    response.raise_for_status()
    return [dict(candidates[item["index"]], score=item["relevance_score"]) for item in response.json()["results"]]
