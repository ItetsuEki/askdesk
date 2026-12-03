"""读写问答参数，并定义 API 请求体的校验规则。"""
import json
import os
import sys
from datetime import date
from hmac import compare_digest
from pathlib import Path
from threading import Lock

from fastapi import HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field, ValidationError, field_validator

if __package__:
    from .llm import ROOT
else:
    from llm import ROOT

DEFAULTS = {
    "k": 6, "min_score": 0.5, "max_question_chars": 100, "visitor_daily_tokens": 20000,
    # 老配置自动补齐，两个开关初始关闭以保留纯向量检索。
    "use_hybrid": False, "hybrid_weight": 0.7, "use_date_filter": False, "as_of_date": "",
}
ADMIN_CONFIG_PATH = "/api/admin/config"
CHAT_PATHS = {"/api/chat", "/api/chat/sync"}
ADMIN_ERRORS = {
    "k": "k 必须是 1-10 的整数",
    "min_score": "阈值必须在 0-1 之间",
    "max_question_chars": "问题长度上限必须在 10-500 之间",
    "visitor_daily_tokens": "每日额度必须在 1000-1000000 之间",
    "use_hybrid": "混合检索开关必须是布尔值",
    "hybrid_weight": "混合权重必须在 0-1 之间",
    "use_date_filter": "日期过滤开关必须是布尔值",
    "as_of_date": "生效日期格式应为 YYYY-MM-DD",
}
# APIKeyHeader() 从指定请求头取口令，缺失时返回 None，由本项目提供中文提示。
admin_key = APIKeyHeader(name="X-Admin-Password", auto_error=False, scheme_name="AdminPassword")
_save_lock = Lock()  # Lock() 返回线程锁，防止并发请求写进同一份临时文件。


class AdminConfig(BaseModel):
    """校验完整的管理配置，保存和从磁盘恢复时共用同一套取值范围。"""

    # Field() 声明取值范围，严格模式防止把布尔值或字符串当作数字。
    k: int = Field(strict=True, ge=1, le=10)
    min_score: float = Field(strict=True, ge=0, le=1)
    max_question_chars: int = Field(strict=True, ge=10, le=500)
    visitor_daily_tokens: int = Field(strict=True, ge=1000, le=1000000)
    use_hybrid: bool = Field(default=DEFAULTS["use_hybrid"], strict=True)
    hybrid_weight: float = Field(default=DEFAULTS["hybrid_weight"], strict=True, ge=0, le=1)
    use_date_filter: bool = Field(default=DEFAULTS["use_date_filter"], strict=True)
    as_of_date: str = Field(default=DEFAULTS["as_of_date"], strict=True)

    # field_validator() 在请求和磁盘读取时校验同一字段，保证日期可按字符串排序。
    @field_validator("as_of_date")
    @classmethod
    def validate_as_of_date(cls, value: str) -> str:
        """返回空串或标准日历日期，格式错误时抛出校验异常。"""
        if not value:
            return value
        try:
            # fromisoformat() 解析实际日期；isoformat() 转回 YYYY-MM-DD，排除缩写和周日期。
            if date.fromisoformat(value).isoformat() == value:
                return value
        except ValueError:
            pass
        raise ValueError(ADMIN_ERRORS["as_of_date"])


class ChatBody(BaseModel):
    """校验问答字段；保留旧客户端的 k 字段兼容性。"""

    question: str = Field(min_length=1)
    k: int = Field(default=DEFAULTS["k"], ge=1)


def config_path() -> Path:
    """返回当前 DATA_DIR 下的配置路径，支持项目根相对路径和绝对路径。"""
    return ROOT / os.getenv("DATA_DIR", "data") / "config.json"  # getenv() 读取环境变量或返回默认值。


def load_config() -> dict:
    """每次读盘，返回合法字段与默认值合并后的完整配置。"""
    result = DEFAULTS.copy()
    try:
        # read_text() 返回解码后的文本；loads() 将 JSON 解析成 Python 值。
        saved = json.loads(config_path().read_text(encoding="utf-8"))
        if not isinstance(saved, dict):
            raise ValueError("配置须为 JSON 对象")
    except (OSError, ValueError, RecursionError):
        print("警告：无法读取问答配置，已使用默认值。", file=sys.stderr)
        return result
    for name in DEFAULTS.keys() & saved.keys():
        try:
            # model_validate() 返回通过校验的模型；逐字段验证以保留其他合法值。
            validated = AdminConfig.model_validate({**DEFAULTS, name: saved[name]})
            result[name] = getattr(validated, name)
        except ValidationError:
            continue
    return result


def save_config(cfg: dict) -> None:
    """将配置原子保存到磁盘，写失败时抛出异常。"""
    path = config_path()
    temporary = path.with_suffix(".json.tmp")  # with_suffix() 返回替换了扩展名的新路径。
    content = json.dumps(cfg, ensure_ascii=False, indent=2) + "\n"  # dumps() 返回 JSON 字符串。
    with _save_lock:
        path.parent.mkdir(parents=True, exist_ok=True)  # mkdir() 创建不存在的数据目录。
        # open("x") 独占创建临时文件，其他进程写入时不覆盖或清理对方的文件。
        draft = temporary.open("x", encoding="utf-8")
        try:
            with draft:
                draft.write(content)
            # os.replace() 原子替换同目录文件，读请求不会看到只写了一半的 JSON。
            os.replace(temporary, path)
        except OSError:
            try:
                temporary.unlink(missing_ok=True)  # unlink() 删除未写完的临时文件。
            except OSError:
                pass  # 将原始写入错误交给调用方处理。
            raise


def verify_admin(key: str | None) -> None:
    """口令匹配时返回 None，否则抛出 401。"""
    expected = os.getenv("ADMIN_PASSWORD", "admin-change-me")
    # compare_digest() 对 UTF-8 字节做恒定时间比较，也支持中文口令。
    if key is None or not expected or not compare_digest(key.encode("utf-8"), expected.encode("utf-8")):
        raise HTTPException(401, "管理员口令不正确")


def invalid_json() -> JSONResponse:
    """返回原有的问答 UTF-8 或 JSON 语法错误提示。"""
    return JSONResponse({"detail": "请求体不是合法的 JSON。请确认 UTF-8 编码，并注意命令行里的引号可能被吃掉。",
                         "error_type": "json_invalid"}, status_code=422)


class BodyRoute(APIRoute):
    """在 FastAPI 解析请求前区分 JSON 语法错误，并优先验证管理写请求的口令。"""

    def get_route_handler(self):
        """返回保留原有依赖注入和字段校验的路由处理器。"""
        original = super().get_route_handler()  # 返回 FastAPI 原始路由处理器。

        async def handle(request: Request):
            """预检两类 JSON 请求，返回原路由响应或对应的格式错误。"""
            path = request.url.path
            is_admin_write = request.method == "PUT" and path == ADMIN_CONFIG_PATH
            if is_admin_write:
                verify_admin(await admin_key(request))
            if is_admin_write or (request.method == "POST" and path in CHAT_PATHS):
                try:
                    json.loads((await request.body()).decode("utf-8-sig") or "null")  # body() 缓存字节供后续校验使用。
                except (UnicodeDecodeError, json.JSONDecodeError):
                    if is_admin_write:
                        return JSONResponse({"detail": "请提交合法的 UTF-8 JSON 配置。"}, status_code=400)
                    return invalid_json()
            return await original(request)

        return handle


async def invalid_body(request: Request, error: RequestValidationError | HTTPException) -> JSONResponse:
    """将请求体错误转换为对应接口的中文响应。"""
    if request.url.path == ADMIN_CONFIG_PATH and isinstance(error, RequestValidationError):
        # errors() 返回具体字段的错误记录。整份请求体缺失时给出通用提示。
        fields = {item["loc"][-1] for item in error.errors() if item["loc"]}
        detail = "；".join(message for name, message in ADMIN_ERRORS.items() if name in fields)
        return JSONResponse({"detail": detail or "请提交完整的问答配置。"}, status_code=400)
    if isinstance(error, RequestValidationError) and any(item["type"] == "json_invalid" for item in error.errors()):
        return invalid_json()
    if request.url.path.startswith("/api/documents"):
        return JSONResponse({"detail": "请通过 multipart 表单提交 file。"}, status_code=422)
    return JSONResponse({"detail": "请提供非空的 question，k 必须是正整数。", "error_type": "field_invalid"}, status_code=422)
