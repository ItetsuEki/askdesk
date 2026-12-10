"""AskDesk 共用的页面、管理、文档、健康检查和限流。"""
import json
import os
import sys
from collections import Counter, deque
from datetime import datetime, timezone
from hmac import compare_digest
from html import escape
from threading import Lock
from time import monotonic, perf_counter
from fastapi import FastAPI, Request, Security, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.security import APIKeyHeader
from fastapi.staticfiles import StaticFiles
from openai import APIError, APITimeoutError
if not __package__:
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))  # 直接执行脚本时也能从项目根导入 src。
from src.build_index import DocumentError, list_documents, rebuild_all
from src.config import ADMIN_CONFIG_PATH, AdminConfig, BodyRoute, admin_key, invalid_body, load_config, save_config, verify_admin
from src.llm import ROOT, load_env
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
            is_documents = path == "/api/documents" or path.startswith("/api/documents/")
            if is_documents:
                app_ok = password_matches(request.headers.get("X-App-Password"), os.getenv("APP_PASSWORD", "askdesk2026"))
                # 管理员口令只扩展文档接口，问答仍要求访客口令。
                admin_ok = password_matches(
                    request.headers.get("X-Admin-Password"), os.getenv("ADMIN_PASSWORD", "admin-change-me")
                )
                if not (app_ok or admin_ok):
                    return await JSONResponse({"detail": "口令不正确"}, status_code=401)(scope, receive, capture)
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
def homepage() -> HTMLResponse:
    """返回聊天首页，配置了备案号时在底部显示查询链接。"""
    page = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    number = os.getenv("ASKDESK_ICP_NUMBER", "").strip()
    if number:
        # escape() 将配置值作为纯文本插入，避免其中的符号被解释为 HTML。
        footer = (
            '<footer class="site-footer"><a href="https://beian.miit.gov.cn/" '
            f'target="_blank" rel="noopener noreferrer">{escape(number)}</a></footer>'
        )
        page = page.replace("<!-- ASKDESK_ICP_FOOTER -->", footer, 1)
    return HTMLResponse(page)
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
def sse_line(event: dict) -> str:
    """把一个事件编码成一条以空行终止的 SSE 消息。"""
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
