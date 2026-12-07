"""离线验收新版接口，使用临时切块和模拟指标存储。"""
import json

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from src import search
from src.api import app
from src.search import eligible, preview_blocks


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    """创建两版政策和一份无日期资料，测试不会修改原有知识库。"""
    folder = tmp_path / "chunks"
    folder.mkdir()
    rows = [
        {"id": "旧", "doc": "保修", "text": "电池保修六个月。", "category": "售后政策", "effective_date": "2025-01-01"},
        {"id": "新", "doc": "保修", "text": "电池保修十二个月。", "category": "售后政策", "effective_date": "2027-01-01"},
        {"id": "无日期", "doc": "其他", "text": "电池保修。", "category": "售后政策"},
    ]
    (folder / "struct.jsonl").write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("ASKDESK_PREVIEW", "1")
    return tmp_path


def test_preview_respects_date_and_category(corpus):
    assert not eligible({"category": "物流仓储"}, "售后政策", "")
    assert [r["id"] for r in preview_blocks(corpus, "电池保修多久？", "售后政策", "2026-01-01")] == ["旧"]


def test_stream_citations_and_refusal(corpus):
    with TestClient(app) as client:
        result = client.post("/api/v2/chat", json={"question": "电池保修多久？", "as_of": "2026-01-01"})
        frames = [json.loads(line[6:]) for line in result.text.splitlines() if line.startswith("data: ")]
        assert result.status_code == 200
        assert frames[-1]["citations"][0]["chunk_id"] == "旧"
        missing = client.post("/api/v2/chat", json={"question": "周末开门吗", "category": "物流仓储"})
        final = [json.loads(line[6:]) for line in missing.text.splitlines() if line.startswith("data: ")][-1]
        assert final["citations"] == []
        assert final["metrics"]["refused"]


def test_rejects_bad_date_and_unauthenticated_production(corpus, monkeypatch):
    with TestClient(app) as client:
        assert client.post("/api/v2/chat", json={"question": "电池保修", "as_of": "2026-02-29"}).status_code == 422
        monkeypatch.setenv("ASKDESK_PREVIEW", "0")
        assert client.post("/api/v2/chat", json={"question": "电池保修"}).status_code == 401
        assert client.post("/api/v2/index").status_code == 401



def test_sync_creates_date_mapping_before_bulk(corpus, monkeypatch):
    """验证旧映射不会复用，且空日期可以随其他块写入新版索引。"""
    (corpus / "vectors.npy").touch()
    (corpus / "vector_ids.json").write_text('["空日期"]', encoding="utf-8")
    monkeypatch.setattr(search, "load_index", lambda _: (
        np.array([[1.0, 0.0]], dtype=np.float32), ["空日期"], {"空日期": {"effective_date": ""}},
    ))
    index = search.index_name(corpus)
    assert index.startswith("askdesk-v2-schema2-")
    calls = []

    def serve(request):
        """模拟 OpenSearch 响应，同时检查索引创建和写入顺序。"""
        calls.append(request.method)
        if request.method == "HEAD":
            assert request.url.path == f"/{index}"
            return httpx.Response(404)
        if request.method == "PUT":
            assert request.url.path == f"/{index}"
            mapping = json.loads(request.content)["mappings"]["properties"]
            assert mapping["effective_date"]["type"] == "keyword"
            assert mapping["vector"]["type"] == "knn_vector"
            return httpx.Response(200)
        if request.method == "POST":
            assert request.url.path == f"/{index}/_bulk"
            assert json.loads(request.content.splitlines()[1])["effective_date"] == ""
            return httpx.Response(200, json={"errors": False})
        assert request.url.path == f"/{index}/_count"
        return httpx.Response(200, json={"count": 1})

    monkeypatch.setattr(search, "engine", lambda: httpx.Client(
        transport=httpx.MockTransport(serve), base_url="http://search",
    ))
    assert search.sync_index(corpus) == 1
    assert calls == ["HEAD", "PUT", "POST", "GET"]
