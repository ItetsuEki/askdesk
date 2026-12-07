"""配置本地依赖、构建前端，并用一个 FastAPI 进程提供完整页面。"""
import argparse
import hashlib
import os
import shutil
import socket
import subprocess
import sys
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
UI = ROOT / "ui"
LOCAL = ROOT / ".local"
ENV = LOCAL / "python"


def run(args, *, cwd=ROOT, env=None):
    """执行一个明确的本地命令，失败时停止后续步骤。"""
    subprocess.run(args, cwd=cwd, env=env, check=True)


def python_runtime() -> Path:
    """准备隔离的 Python 环境，仅在依赖清单变化时重装依赖。"""
    binary = ENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not binary.is_file():
        venv.EnvBuilder(with_pip=True).create(ENV)
    inputs = (ROOT / "requirements.txt").read_bytes()
    signature = hashlib.sha256(inputs).hexdigest()
    stamp = ENV / "askdesk.requirements.sha256"
    if not stamp.is_file() or stamp.read_text(encoding="utf-8") != signature:
        print("正在准备 Python 依赖…", flush=True)
        run([str(binary), "-m", "pip", "install", "-r", str(ROOT / "requirements.txt")])
        stamp.write_text(signature, encoding="utf-8")
    return binary


def frontend() -> None:
    """使用锁文件安装前端依赖，然后生成后端可以直接提供的静态文件。"""
    npm = shutil.which("npm.cmd" if os.name == "nt" else "npm")
    if not npm:
        raise ValueError("未找到 npm，请先安装 Node.js 22 或更高版本。")
    # npm ci 会重建 node_modules，标记随目录一起保存，避免每次启动重复下载。
    modules = UI / "node_modules"
    stamp = modules / ".askdesk-lock.sha256"
    signature = hashlib.sha256((UI / "package-lock.json").read_bytes()).hexdigest()
    vite = modules / ".bin" / ("vite.cmd" if os.name == "nt" else "vite")
    if not vite.is_file() or not stamp.is_file() or stamp.read_text(encoding="utf-8") != signature:
        run([npm, "ci", "--no-audit", "--no-fund"], cwd=UI)
        stamp.write_text(signature, encoding="utf-8")
    run([npm, "run", "build"], cwd=UI)


def preflight(preview: bool) -> None:
    """检查环境变量和知识库，仅输出缺失的名称和本地路径。"""
    from src.llm import load_env
    load_env(ROOT / ".env")
    if not preview:
        required = ("DEEPSEEK_API_KEY", "DEEPSEEK_BASE_URL", "CHAT_MODEL",
                    "SILICONFLOW_API_KEY", "EMBED_BASE_URL", "EMBED_MODEL", "APP_PASSWORD")
        missing = [name for name in required if not os.getenv(name, "").strip()]
        if missing:
            raise ValueError(f"请在 {ROOT / '.env'} 中填写：" + "、".join(missing))
    data = ROOT / os.getenv("DATA_DIR", "data")
    if not (data / "chunks/struct.jsonl").is_file():
        run([sys.executable, "-m", "src.chunk_struct"], env={**os.environ, "DATA_DIR": str(data)})
    if not preview:
        from src.retrieve import load_index
        load_index(data)


def choose_port(requested: int | None) -> int:
    """返回本机可绑定的端口。指定端口不可用时给出明确提示。"""
    if requested is not None and not 1 <= requested <= 65535:
        raise ValueError("端口必须在 1 到 65535 之间。")
    candidates = (requested,) if requested is not None else (8010, 8011)
    for port in candidates:
        # 直接试绑定，Windows 拒绝访问时也能在构建前发现。
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            try:
                listener.bind(("127.0.0.1", port))
            except OSError:
                continue
        if requested is None and port != candidates[0]:
            print(f"默认端口 8010 不可用，改用 {port}。", flush=True)
        return port
    tried = "、".join(map(str, candidates))
    raise ValueError(f"无法绑定本地端口 {tried}，请用 --port 指定另一个端口。")


def main() -> None:
    """默认启动真实问答；使用 --preview 就可以只查看离线检索效果。"""
    parser = argparse.ArgumentParser(description="启动 AskDesk 新版")
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--port", type=int, help="指定本地端口；默认尝试 8010 和 8011。")
    args = parser.parse_args()
    configured_port = os.getenv("ASKDESK_LOCAL_PORT")
    port = choose_port(args.port if args.port is not None else (
        int(configured_port) if configured_port is not None else None
    ))

    binary = python_runtime()
    env = dict(os.environ, ASKDESK_PREVIEW="1" if args.preview else "0",
               ASKDESK_RETRIEVAL="local")
    run([str(binary), "-c", f"from src.run_local import preflight; preflight({args.preview})"], env=env)
    frontend()
    print(f"AskDesk 正在启动：http://127.0.0.1:{port}/", flush=True)
    run([str(binary), "-m", "uvicorn", "src.api:app", "--host", "127.0.0.1", "--port", str(port)], env=env)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit(0) from None
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"启动未完成：{error}") from None
