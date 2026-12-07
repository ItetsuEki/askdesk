"""挂载新版流式问答和诊断接口，复用原有鉴权与提示词。"""
import json
import os
from datetime import date
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import httpx
from fastapi import Header, HTTPException, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.routing import Route
from pydantic import BaseModel, Field, field_validator

from src.web_app import allow_request, app, password_matches, sse_line
from src.config import load_config, verify_admin
from src.llm import ROOT, make_client, require_setting
from src.retrieve import search as local_search
from src.rag_answer import REFUSAL, build_messages, _citation_numbers, _reply_events

from src.search import load_blocks, preview_blocks, retrieve, sync_index


def data_directory() -> Path:
    """读取实际数据目录供新版与旧版共用。"""
    return ROOT / os.getenv("DATA_DIR", "data")


def preview_mode() -> bool:
    """只有显式开启才允许无口令的离线样例模式。"""
    return os.getenv("ASKDESK_PREVIEW") == "1"


class Question(BaseModel):
    """约束问题和可选的分类、生效日期。"""

    question: str = Field(min_length=1, max_length=500)
    category: str = Field(default="", max_length=50)
    as_of: str = ""

    @field_validator("as_of")
    @classmethod
    def date_format(cls, value: str) -> str:
        """验证日期或返回空字符串，日期字段用于比较政策版本。"""
        if value and date.fromisoformat(value).isoformat() != value:
            raise ValueError("日期格式应为 YYYY-MM-DD")
        return value


def record_run(entry: dict) -> None:
    """写入仅含指标的诊断记录；数据库或追踪暂不可用时保留已经生成的回答。"""
    dsn = os.getenv("ASKDESK_DATABASE_URL")
    if dsn:
        try:
            import psycopg
            with psycopg.connect(dsn, connect_timeout=3) as conn:
                conn.execute("CREATE TABLE IF NOT EXISTS askdesk_runs (id uuid PRIMARY KEY, created_at timestamptz DEFAULT now(), metrics jsonb NOT NULL)")
                conn.execute("INSERT INTO askdesk_runs (id, metrics) VALUES (%s, %s::jsonb)", (entry["id"], json.dumps(entry)))
        except Exception:
            print("AskDesk：指标没能写入 PostgreSQL。")
    if os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"):
        try:
            from langfuse import get_client
            with get_client().start_as_current_observation(as_type="span", name="askdesk-answer") as span:
                span.update(output=entry)
        except Exception:
            print("AskDesk：指标没能写入 Langfuse。")


@app.get("/api/v2/mode")
def mode() -> dict:
    """告诉前端本次是离线预览还是真实模型。"""
    return {"preview": preview_mode(), "search_sync": bool(os.getenv("ASKDESK_SEARCH_URL")),
            "diagnostics": bool(os.getenv("ASKDESK_DATABASE_URL"))}


@app.get("/api/v2/access")
def visitor_access(x_app_password: str | None = Header(None)) -> dict:
    """仅校验新版问答所用的访客口令，不需要扫描知识库。"""
    if not password_matches(x_app_password, os.getenv("APP_PASSWORD", "")):
        raise HTTPException(401, "访问口令不正确。")
    return {"ok": True}


def customer_script(_request) -> Response:
    """返回原版交互脚本，并注入新版接口地址和离线模式标记。"""
    settings = {"endpoint": "/api/v2/chat", "access": "/api/v2/access",
                "storageKey": "askdesk-v2-modal-password", "preview": preview_mode()}
    source = (ROOT / "web/chat.js").read_text(encoding="utf-8")
    return Response("window.askdeskChat = " + json.dumps(settings) + ";\n" + source,
                    media_type="application/javascript", headers={"Cache-Control": "no-store"})


# 精确路径放在旧 /static 目录前面，其他静态资源仍由旧路由处理。
app.router.routes.insert(0, Route("/static/chat.js", customer_script))


@app.post("/api/v2/index")
def refresh_index(x_admin_password: str | None = Header(None)) -> dict:
    """将现有索引同步到 OpenSearch，更新文档后需再同步一次。"""
    verify_admin(x_admin_password)
    if not os.getenv("ASKDESK_SEARCH_URL"):
        raise HTTPException(409, "当前使用本地索引，不需要同步 OpenSearch。")
    try:
        return {"count": sync_index(data_directory())}
    except (OSError, ValueError, KeyError, httpx.HTTPError) as exc:
        raise HTTPException(503, "索引同步失败，请检查本地索引和 OpenSearch。") from exc


@app.get("/api/v2/runs")
def runs(x_admin_password: str | None = Header(None)) -> dict:
    """返回最近 20 条匿名的诊断指标。"""
    verify_admin(x_admin_password)
    dsn = os.getenv("ASKDESK_DATABASE_URL")
    if not dsn:
        return {"enabled": False, "runs": []}
    try:
        import psycopg
        with psycopg.connect(dsn, connect_timeout=3) as conn:
            conn.execute("CREATE TABLE IF NOT EXISTS askdesk_runs (id uuid PRIMARY KEY, created_at timestamptz DEFAULT now(), metrics jsonb NOT NULL)")
            rows = conn.execute("SELECT metrics FROM askdesk_runs ORDER BY created_at DESC LIMIT 20").fetchall()
    except Exception as exc:
        raise HTTPException(503, "暂时无法读取诊断记录。") from exc
    return {"enabled": True, "runs": [row[0] for row in rows]}


def find_blocks(body: Question, query: str, cfg: dict) -> tuple[list[dict], str]:
    """用问答当前启用的检索流程找资料，返回过阈值的原文和检索模式。"""
    data = data_directory()
    as_of = body.as_of or (cfg["as_of_date"] if cfg["use_date_filter"] else "")
    if preview_mode():
        return preview_blocks(data, query, body.category, as_of), "离线关键词预览"
    if os.getenv("ASKDESK_RETRIEVAL") == "local":
        hits = local_search(query, k=cfg["k"], min_score=cfg["min_score"], category=body.category,
                            use_hybrid=cfg["use_hybrid"], hybrid_weight=cfg["hybrid_weight"],
                            use_date_filter=bool(as_of), as_of_date=as_of)
        metadata = {block["id"]: block for block in load_blocks(data)} if hits else {}
        return [{**metadata.get(row["chunk_id"], {}), **row, "id": row["chunk_id"]} for row in hits], (
            "本地向量与关键词混合检索" if cfg["use_hybrid"] else "本地向量检索"
        )
    hits = retrieve(data, query, body.category, as_of, cfg["k"])
    # 重排序和旧版余弦使用各自的阈值。
    threshold = float(os.getenv("ASKDESK_RERANK_THRESHOLD", "0.35"))
    return [row for row in hits if row["score"] >= threshold], "OpenSearch 双路检索与重排序"


@app.post("/api/v2/diagnose")
def diagnose_search(body: Question, x_admin_password: str | None = Header(None)) -> dict:
    """管理员用当前检索配置查看命中原文，不执行答案生成。"""
    verify_admin(x_admin_password)
    cfg = load_config()
    query = body.question.strip()
    limit = cfg["max_question_chars"]
    if not query or len(query) > limit:
        raise HTTPException(400, f"请输入 1–{limit} 个字符。")
    try:
        started = perf_counter()
        blocks, mode = find_blocks(body, query, cfg)
        return {"mode": mode, "elapsed_ms": round((perf_counter() - started) * 1000), "results": [
            {"id": row["id"], "doc": row["doc"], "text": row["text"], "score": row["score"],
             "effective_date": row.get("effective_date", "")} for row in blocks
        ]}
    except (Exception, SystemExit) as exc:
        raise HTTPException(503, "检索失败，请检查知识库索引和当前模式的向量服务配置。") from exc


@app.post("/api/v2/chat")
def ask(body: Question, request: Request, x_app_password: str | None = Header(None)) -> StreamingResponse:
    """根据模式检索，在 SSE 中返回答案、引用和本次耗时。"""
    preview = preview_mode()
    if not preview and not password_matches(x_app_password, os.getenv("APP_PASSWORD", "")):
        raise HTTPException(401, "访问口令不正确。")
    if not preview and not allow_request(request.client.host if request.client else "unknown"):
        raise HTTPException(429, "请求过于频繁，请稍后再试。")
    cfg = load_config()
    query = body.question.strip()
    if not query or len(query) > cfg["max_question_chars"]:
        raise HTTPException(400, f"请输入 1–{cfg['max_question_chars']} 个字符。")
    started = perf_counter()

    def events():
        """逐条生成 SSE 帧；遇到上游错误返回可理解的错误消息。"""
        tokens = None
        first_ms = None
        try:
            selected, _ = find_blocks(body, query, cfg)
            blocks = [dict(row, chunk_id=row["id"]) for row in selected]
            yield sse_line({"type": "start", "retrieved": []})
            if not blocks:
                answer = REFUSAL
            elif preview:
                answer = "以下是离线检索到的资料片段。[1]"
                first_ms = round((perf_counter() - started) * 1000)
                yield sse_line({"type": "delta", "text": answer})
            else:
                with make_client() as client:
                    headings = {row["id"]: row.get("heading", "") for row in blocks}
                    upstream = _reply_events(client, require_setting("CHAT_MODEL"), build_messages(query, blocks, headings))
                    while True:
                        try:
                            event = next(upstream)
                        except StopIteration as stopped:
                            answer, tokens = stopped.value
                            break
                        if first_ms is None:
                            first_ms = round((perf_counter() - started) * 1000)
                        yield sse_line(event)
            citations = [dict(n=i, chunk_id=blocks[i - 1]["id"], doc=blocks[i - 1]["doc"],
                              text=blocks[i - 1]["text"], text_preview=blocks[i - 1]["text"], effective_date=blocks[i - 1].get("effective_date", ""))
                         for i in sorted(set(_citation_numbers(answer))) if 1 <= i <= len(blocks)]
            metrics = {"id": str(uuid4()), "chunks": len(blocks), "citations": len(citations),
                       "first_ms": first_ms, "total_ms": round((perf_counter() - started) * 1000),
                       "tokens": tokens, "refused": not blocks or "转人工" in answer, "preview": preview}
            yield sse_line({"type": "done", "answer": answer, "citations": citations, "metrics": metrics, "refused": metrics["refused"]})
            if not preview:
                record_run(metrics)
        except (KeyboardInterrupt, GeneratorExit):
            raise
        except (Exception, SystemExit):
            # 原始异常可能含请求地址或认证信息，只向前端返回操作提示。
            yield sse_line({"type": "error", "detail": "问答失败，请检查索引同步状态和模型配置。"})

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"X-Accel-Buffering": "no", "Cache-Control": "no-cache"})


UI_DIST = ROOT / "ui" / "dist"
# 本地由 FastAPI 提供已构建的诊断页，容器部署由前端 Nginx 提供同一路径。
if (UI_DIST / "index.html").is_file():
    app.mount("/assets", StaticFiles(directory=UI_DIST / "assets"), name="diagnostic-assets")

    @app.get("/diagnostics", include_in_schema=False)
    def diagnostics_page() -> FileResponse:
        """返回本地构建后的 React 检索诊断页面。"""
        return FileResponse(UI_DIST / "index.html")
