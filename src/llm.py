"""LLM 客户端与配置读取：全项目唯一的入口。

为什么单独成文件：检索、生成、评测脚本都要连大模型，
如果每个脚本各写一份配置解析和客户端构造，改一次要改五处。

约定：
- 配置优先从环境变量读；本地开发时 .env 作为补充（部署时不需要 .env）
- 客户端关闭 SDK 自动重试，重试策略由调用方决定（可控次数、可控日志）
"""

import os
import sys
from pathlib import Path

from openai import OpenAI

# 项目根目录 = src/ 的上一层。所有相对路径都从这里算，避免受启动目录影响。
ROOT = Path(__file__).resolve().parent.parent


def load_env(path: Path | None = None) -> None:
    """把可选的 .env 读进环境变量，返回 None。

    已存在的环境变量优先（setdefault），所以容器里直接注入变量即可，不需要 .env。
    """
    env_path = path or (ROOT / ".env")
    if not env_path.exists():
        return  # 部署环境通常没有 .env，直接读注入的变量
    for raw in env_path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)  # 只切第一个等号，保留值里的等号
        key, value = key.strip(), value.strip()
        if not key:
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]  # 去掉成对引号，避免引号被当成密钥的一部分
        os.environ.setdefault(key, value)


def require_setting(name: str) -> str:
    """返回非空的必填配置；缺失时打印人话提示并退出（不打印值本身）。"""
    value = os.getenv(name, "").strip()
    if not value:
        print(f"缺少配置 {name}：请在 .env 或环境变量里设置后重启服务。", file=sys.stderr)
        raise SystemExit(2)
    return value


def make_client() -> OpenAI:
    """按环境变量创建 OpenAI 兼容客户端（默认接 DeepSeek）。"""
    return OpenAI(
        api_key=require_setting("DEEPSEEK_API_KEY"),
        base_url=require_setting("DEEPSEEK_BASE_URL"),
        max_retries=0,  # 关掉 SDK 自动重试：重试次数和日志由调用方控制
        timeout=30.0,
    )
