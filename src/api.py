"""AskDesk 的健康检查、流式问答和同步问答接口。"""
import json
import os
import sys
from collections import Counter, deque
from datetime import datetime, timezone
from hmac import compare_digest
from threading import Lock
from time import monotonic, perf_counter
import uvicorn
from fastapi import FastAPI, HTTPException, Request, Security, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.security import APIKeyHeader
from fastapi.staticfiles import StaticFiles
from openai import APIError, APITimeoutError
if not __package__:
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))  # 直接执行脚本时也能从项目根导入 src。
from src.build_index import DocumentError, list_documents, rebuild_all
from src.config import ADMIN_CONFIG_PATH, CHAT_PATHS, AdminConfig, BodyRoute, ChatBody, admin_key, invalid_body, load_config, save_config, verify_admin
from src.embed import read_chunks
from src.llm import ROOT, load_env
from src.rag_answer import REFUSAL, answer_stream
load_env(ROOT / ".env")
api_key_header = APIKeyHeader(name="X-App-Password", auto_error=False)  # 声明 Swagger 口令，实际校验仍由中间件完成。
_recent, _counts = deque(), Counter()
_limit_lock, _log_lock = Lock(), Lock()  # Lock() 防止并发线程同时修改计数或写日志。
def allow_request(ip: str) -> bool:
    """滑动窗口内同一 IP 最多放行五次，返回本次是否放行。"""
    with _limit_lock:
        now = monotonic()  # monotonic() 不受系统时间调整影响，适合计算 60 秒窗口。
        while _recent and now - _recent[0][0] >= 60:
            _, expired_ip = _recent.popleft()  # popleft() 移除最早的一次放行记录。
            _counts[expired_ip] -= 1
            if not _counts[expired_ip]:
                del _counts[expired_ip]
        if _counts[ip] >= 5:
            return False
        _counts[ip] += 1
        _recent.append((now, ip))
        return True
def error_detail(error: BaseException) -> tuple[int, str]:
    """将内部异常转换为状态码和可公开提示。"""
    if isinstance(error, DocumentError):
        return error.status, str(error)
    if isinstance(error, APIError):
        return (504, "问答请求超时，请稍后重试。") if isinstance(error, APITimeoutError) else (502, "上游问答服务暂时不可用，请稍后重试。")
    return 500, "问答服务暂时无法完成请求，请稍后重试。"
def append_log(entry: dict) -> None:
    """按 UTF-8 追加单行请求日志，返回 None。"""
    target = ROOT / os.getenv("DATA_DIR", "data") / "logs" / "api.jsonl"  # getenv() 读取环境配置。
    try:
        with _log_lock:
            target.parent.mkdir(parents=True, exist_ok=True)  # mkdir() 创建日志目录。
            with target.open("a", encoding="utf-8") as log:  # open() 的 a 模式保留已有日志。
                log.write(json.dumps(entry, ensure_ascii=False) + "\n")  # dumps() 序列化并转义换行。
    except OSError:
        print("请求日志写入失败，请检查数据目录权限。", file=sys.stderr)
def password_matches(key: str | None, expected: str) -> bool:
    """只有非空的配置口令与请求口令一致时返回 True。"""
    # compare_digest() 对 UTF-8 字节做恒定时间比较，支持中文口令。
    return key is not None and bool(expected) and compare_digest(key.encode("utf-8"), expected.encode("utf-8"))
def request_audit(app):
    """返回负责鉴权、限流和请求日志的 ASGI 中间件。"""
    async def handle(scope, receive, send):
        """处理 HTTP 请求并记录最终发出的状态，其他协议透传。"""
        if scope["type"] != "http":
            return await app(scope, receive, send)
        request = Request(scope)  # Request() 包装请求元数据，这里无需提前读取请求体。
        ip = request.client.host if request.client else "unknown"
        started = perf_counter()  # perf_counter() 计量从进入到响应结束的耗时。
        entry = dict(ts=datetime.now(timezone.utc).isoformat(), ip=ip, question="", refused=False, latency_ms=0, tokens_in=0, tokens_out=0, status=None)
        request.state.audit = entry
        async def capture(message):
            """捕获 HTTP 状态并将响应消息继续发送。"""
            if message["type"] == "http.response.start":
                entry["status"] = message["status"]
            await send(message)
        try:
            path = request.url.path
            is_chat = request.method == "POST" and path in CHAT_PATHS
            is_documents = path == "/api/documents" or path.startswith("/api/documents/")
            if is_chat or is_documents:
                app_ok = password_matches(request.headers.get("X-App-Password"), os.getenv("APP_PASSWORD", "askdesk2026"))
                # 管理员口令只扩展文档接口，问答仍要求访客口令。
                admin_ok = is_documents and password_matches(
                    request.headers.get("X-Admin-Password"), os.getenv("ADMIN_PASSWORD", "admin-change-me")
                )
                if not (app_ok or admin_ok):
                    return await JSONResponse({"detail": "口令不正确"}, status_code=401)(scope, receive, capture)
                if is_chat and path == "/api/chat" and not allow_request(ip):
                    return await JSONResponse({"detail": "请求过于频繁，请稍后再试"}, status_code=429)(scope, receive, capture)
            await app(scope, receive, capture)
        except (Exception, SystemExit) as error:
            if entry["status"] is None:
                status, detail = error_detail(error)
                await JSONResponse({"detail": detail}, status_code=status)(scope, receive, capture)
        finally:
            entry["latency_ms"] = round((perf_counter() - started) * 1000)
            entry["status"] = entry["status"] or 500
            append_log(entry)
    return handle
enable_docs = os.getenv("ENABLE_DOCS", "0") == "1"  # 生产默认关闭文档，减少公开暴露的接口结构和调试入口。
app = FastAPI(title="AskDesk API", version="0.1.0", description="售后知识库问答接口：检索 + 生成 + 引用", redirect_slashes=False,
              docs_url="/docs" if enable_docs else None, redoc_url="/redoc" if enable_docs else None,
              openapi_url="/openapi.json" if enable_docs else None)
app.router.route_class = BodyRoute
app.add_exception_handler(RequestValidationError, invalid_body)  # add_exception_handler() 注册中文校验响应。
app.add_exception_handler(422, invalid_body)
app.add_middleware(request_audit)  # add_middleware() 将请求审计包在应用外层。
app.mount("/static", StaticFiles(directory=ROOT / "web"), name="static")  # StaticFiles() 提供同源静态文件。
@app.get("/", include_in_schema=False)
def homepage() -> FileResponse:
    """返回聊天页面的 HTML 入口。"""
    return FileResponse(ROOT / "web" / "index.html")  # FileResponse() 按文件类型发送 HTML。
@app.get("/admin", include_in_schema=False)
def admin_page() -> FileResponse:
    """返回由管理员口令保护配置操作的管理页面。"""
    return FileResponse(ROOT / "web" / "admin.html")
@app.get(ADMIN_CONFIG_PATH)
def get_admin_config(key: str | None = Security(admin_key)) -> dict:
    """验证管理员口令后返回完整配置。"""
    verify_admin(key)
    return load_config()
@app.put(ADMIN_CONFIG_PATH, dependencies=[Security(admin_key)])
def put_admin_config(body: AdminConfig) -> dict:
    """保存通过校验的配置并完整返回；口令由 BodyRoute 先校验。"""
    cfg = body.model_dump()  # model_dump() 把校验后的模型转回字典。
    save_config(cfg)
    return cfg
@app.get("/healthz")
def healthz() -> dict:
    """返回无需鉴权的健康状态和版本。"""
    return {"ok": True, "version": "0.1.0"}
@app.post("/api/documents", dependencies=[Security(admin_key)])
def upload_document(file: UploadFile, key: str | None = Security(api_key_header)) -> dict:
    """保存表单文件并全量更新索引，返回该文档和全库的块数。"""
    return rebuild_all(name=file.filename or "", upload=file.file)
@app.get("/api/documents", dependencies=[Security(admin_key)])
def documents(key: str | None = Security(api_key_header)) -> list[dict]:
    """返回原始文档与索引中的块数。"""
    return list_documents()
@app.delete("/api/documents/{name:path}", dependencies=[Security(admin_key)])
def delete_document(name: str, key: str | None = Security(api_key_header)) -> dict:
    """校验文件名，删除文档并全量更新索引。"""
    return rebuild_all(name=name)
def tracked_events(body: ChatBody, entry: dict):
    """转发问答事件，同时把拒答标记和最终用量写入本次请求日志。"""
    if not body.question.strip():
        raise HTTPException(422, "question 不能为空。")
    cfg = load_config()  # 每次问答读同一份参数快照，保存后下一题立即生效。
    limit = cfg["max_question_chars"]
    if len(body.question.strip()) > limit:
        raise HTTPException(400, f"问题过长，请精简到 {limit} 字以内")
    entry["question"] = body.question
    # 两种问答共用同一份配置快照，整轮使用保存时选定的评分和日期规则。
    events = answer_stream(
        body.question, k=cfg["k"], min_score=cfg["min_score"],
        use_hybrid=cfg["use_hybrid"], hybrid_weight=cfg["hybrid_weight"],
        use_date_filter=cfg["use_date_filter"], as_of_date=cfg["as_of_date"],
    )
    try:
        while True:
            try:
                event = next(events)  # next() 推进生成器，StopIteration.value 带回可选的用量。
            except StopIteration as end:
                entry["tokens_in"], entry["tokens_out"] = (end.value or {}).get("tokens") or (0, 0)
                return
            if event["type"] in {"done", "refused"}:
                entry["refused"] = event.get("refused", True)
            yield event
    except (Exception, SystemExit) as error:
        raise HTTPException(*error_detail(error)) from None
    finally:
        events.close()  # close() 在客户端提前退出时关闭底层生成器。
def sse_line(event: dict) -> str:
    """把一个事件编码成一条以空行终止的 SSE 消息。"""
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
@app.post("/api/chat")
def chat(body: ChatBody, request: Request, key: str | None = Security(api_key_header)) -> StreamingResponse:
    """先取检索事件，再逐条发送 SSE；开始后用错误事件报告生成失败。"""
    events = tracked_events(body, request.state.audit)
    first = next(events)
    def send_events():
        """编码已取到的事件并继续读取，结束或断开时关闭连接。"""
        try:
            yield sse_line(first)
            for event in events:
                yield sse_line(event)
        except HTTPException as error:
            yield sse_line({"type": "error", "detail": error.detail})
        finally:
            events.close()
    return StreamingResponse(send_events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
@app.post("/api/chat/sync")
def chat_sync(body: ChatBody, request: Request, key: str | None = Security(api_key_header)) -> dict:
    """消费同一条事件流，返回完整答案、来源和检索明细。"""
    started = perf_counter()
    result = {"retrieved": [], "answer": REFUSAL, "citations": [], "refused": True}
    for event in tracked_events(body, request.state.audit):
        if event["type"] == "start":
            blocks = event["retrieved"]
            # 用块 ID 找原文，只在同步响应添加前 120 个字符。
            path = ROOT / os.getenv("DATA_DIR", "data") / "chunks" / "struct.jsonl"
            texts = read_chunks(path) if blocks else {}
            result["retrieved"] = [{**block, "text_preview": texts.get(block["chunk_id"], "")[:120]} for block in blocks]
        elif event["type"] == "done":
            result.update({key: value for key, value in event.items() if key != "type"})
    result.setdefault("latency_ms", round((perf_counter() - started) * 1000))
    return result
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8000")))  # run() 在配置端口启动服务。
