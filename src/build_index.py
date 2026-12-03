"""全量切块和向量化，并为文档管理接口提供一致的索引更新。"""
import json
import os
import re
import shutil
from argparse import Namespace
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import BinaryIO
from openai import APIError, APITimeoutError

if __package__:
    from . import embed
    from .chunk_struct import document_metadata, split_markdown, split_plain_text
else:
    import embed
    from chunk_struct import document_metadata, split_markdown, split_plain_text

SUFFIXES = {".md", ".txt"}
INDEX_FILES = ("chunks/struct.jsonl", "vectors.npy", "vector_ids.json")

class DocumentError(ValueError):
    """表示可以直接给用户看的文档或索引操作错误。"""
    def __init__(self, status: int, detail: str) -> None:
        """保存 HTTP 状态及简短说明。"""
        super().__init__(detail)
        self.status = status

def data_directory() -> Path:
    """从环境变量返回数据目录，相对路径以项目根为准。"""
    return embed.ROOT / os.getenv("DATA_DIR", "data")  # getenv() 读取配置，缺失时使用默认目录。

@contextmanager
def index_lock(data: Path):
    """使用与向量缓存共用的锁，保护读取或发布期间的文件。"""
    data.mkdir(parents=True, exist_ok=True)  # mkdir() 创建数据目录，已有目录可继续使用。
    lock = data / ".embed.lock"
    try:
        lock.mkdir()  # 独占创建目录，跨进程的索引操作也使用同一把锁。
    except FileExistsError:
        raise DocumentError(409, "索引正在使用，请稍后重试。") from None
    try:
        yield
    finally:
        lock.rmdir()  # rmdir() 移除空锁目录。

def document_path(raw: Path, name: str) -> Path:
    """校验上传的文件名，返回原始目录顶层的目标路径。"""
    # fullmatch() 校验整个文件名，拒绝路径分隔符、连续点和 Windows 设备名。
    if (not re.fullmatch(r"[A-Za-z0-9\u3400-\u4dbf\u4e00-\u9fff_.-]+", name) or ".." in name
            or name.endswith(".") or re.fullmatch(r"CON|PRN|AUX|NUL|COM[0-9]|LPT[0-9]", name.split(".")[0], re.I)):
        raise DocumentError(400, "文件名只能含字母、数字、中文、下划线、中划线和点，且不能是路径。")
    path = raw / name
    if path.is_symlink():  # is_symlink() 检查符号链接，防止通过文件名操作目录外的数据。
        raise DocumentError(400, "文件名不能指向符号链接。")
    return path

def document_to_delete(raw: Path, name: str) -> Path:
    """定位相对原始目录的普通文件，非法路径、目录和不存在的目标分别报错。"""
    relative = Path(name)
    # 客户端统一使用正斜杠。拒绝绝对路径及上级路径，避免不同平台解释成不同目标。
    if not relative.parts or relative.anchor or "\\" in name or ".." in relative.parts:
        raise DocumentError(400, "非法路径")
    target = raw / relative
    try:
        root = raw.resolve()
        resolved = target.resolve()
    except (OSError, RuntimeError, ValueError):
        raise DocumentError(400, "非法路径") from None
    # 比较解析后的路径，连指向 raw 之外的符号链接也无法绕过目录边界。
    if resolved == root or not resolved.is_relative_to(root) or resolved.relative_to(root) != relative or target.is_symlink():
        raise DocumentError(400, "非法路径")
    if not target.exists():
        raise DocumentError(404, "文件不存在")
    if not target.is_file():
        raise DocumentError(400, "只能删除普通文件")
    return target

def source_paths(raw: Path) -> list[Path]:
    """返回原始目录内按名称排序的真实文档路径。"""
    root = raw.resolve()  # resolve() 展开绝对路径；is_relative_to() 核对它仍在原始目录内。
    paths = [p for p in raw.rglob("*") if p.suffix.lower() in SUFFIXES and p.is_file()
             and not p.is_symlink() and p.resolve().is_relative_to(root)]
    return sorted(paths, key=lambda p: (p.name, p))  # sorted() 固定块与向量 ID 的输入顺序。

def write_chunks(paths: list[Path], target: Path, *, raw: Path) -> Counter:
    """调用已有切块函数，写出块文件并返回每份文档的块数。"""
    target.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    stems = set()
    with target.open("w", encoding="utf-8", newline="\n") as output:  # open() 返回可写的文本文件。
        for path in paths:
            doc = path.stem
            if doc.casefold() in stems:
                raise DocumentError(409, "存在同主文件名的文档，无法分配唯一的块 ID。")
            stems.add(doc.casefold())
            # read_text() 读 UTF-8 全文，replace() 统一换行，与结构切块脚本保持同一口径。
            text = path.read_text(encoding="utf-8").replace("\r\n", "\n").replace("\r", "\n")
            metadata = document_metadata(path, raw, text)  # 与命令行切块共用提取规则，重建后字段保持一致。
            blocks = split_markdown(text) if path.suffix.lower() == ".md" else split_plain_text(text)
            counts[doc] = len(blocks)
            for seq, (heading, body) in enumerate(blocks, 1):
                row = dict(id=f"{doc}-{seq:03d}", doc=doc, heading=heading, seq=seq, text=body, chars=len(body), **metadata)
                output.write(json.dumps(row, ensure_ascii=False) + "\n")  # dumps() 将一个块转成单行 JSON。
    return counts

def publish(changes: list[tuple[Path, Path | None]], stage: Path) -> None:
    """发布暂存文件；替换或删除途中出错时恢复已经改过的文件。"""
    backups = []
    for i, (target, source) in enumerate(changes):
        target.parent.mkdir(parents=True, exist_ok=True)
        backup = stage / f"backup-{i}" if target.exists() else None
        if backup is not None:
            shutil.copy2(target, backup)  # copy2() 保存旧内容和文件时间，用于失败回滚。
        backups.append((target, source, backup))
    applied = []
    try:
        for target, source, backup in backups:
            if source is None:
                target.unlink()  # unlink() 删除文件，不递归删除目录。
            else:
                source.replace(target)  # replace() 原子替换单个目标文件，避免读到半份文件。
            applied.append((target, backup))
    except (OSError, KeyboardInterrupt):
        for target, backup in reversed(applied):
            if backup is None:
                target.unlink(missing_ok=True)
            else:
                backup.replace(target)
        raise

def rebuild_all(*, name: str | None = None, upload: BinaryIO | None = None) -> dict:
    """全量重建并返回统计；文档接口可在同一轮提交上传或删除。"""
    started = perf_counter()  # perf_counter() 返回适合计算耗时的单调时钟。
    embed.load_env(embed.ROOT / ".env")
    data = data_directory()
    raw = data / "raw"
    with index_lock(data), TemporaryDirectory(dir=data) as tmp:  # 临时目录和目标同盘，退出时自动清理。
        stage = Path(tmp)
        target = None
        if name is not None:
            target = document_path(raw, name) if upload is not None else document_to_delete(raw, name)
        if target is None and not raw.is_dir():
            raise DocumentError(400, "找不到原始文档目录。")
        if target is not None and upload is not None and target.suffix.lower() not in SUFFIXES:
            raise DocumentError(400, "只支持 .md 和 .txt")
        if target is not None and target.exists() and not target.is_file():
            raise DocumentError(409, "同名位置已被占用。")
        paths = [path for path in source_paths(raw) if path != target]
        staged_doc = None
        if target is not None and upload is not None:
            staged_doc = stage / target.name
            content = upload.read()  # read() 从 multipart 的文件对象取出原始字节。
            try:
                content.decode("utf-8")  # decode() 先校验编码，避免坏文档替换现有文件。
            except UnicodeDecodeError:
                raise DocumentError(400, "文档必须使用 UTF-8 编码。") from None
            staged_doc.write_bytes(content)  # write_bytes() 保存上传原文，不改写换行。
            paths.append(staged_doc)
        counts = write_chunks(sorted(paths, key=lambda p: (p.name, p)), stage / INDEX_FILES[0], raw=raw)
        # update_cache() 已负责分批、归一化及 ID 顺序；新目录加 rebuild=True 保证全量重算。
        embed.update_cache(stage, Namespace(chunks=None, rebuild=True, self_check=False))
        changes = [(data / file, stage / file) for file in INDEX_FILES]
        if target is not None:
            changes.append((target, staged_doc))
        changes.extend((p, None) for p in (data / "vector_ids.tmp", data / "vectors.tmp.npy") if p.is_file())
        publish(changes, stage)
    elapsed = round((perf_counter() - started) * 1000)
    total = sum(counts.values())
    if target is None:
        return {"chunks": total, "docs": len(counts), "elapsed_ms": elapsed}
    result = {"filename": target.name, "total_chunks": total, "elapsed_ms": elapsed}
    if upload is not None:
        result["chunks_added"] = counts[target.stem]
    return result

def list_documents() -> list[dict]:
    """返回文档相对路径、字符数和结构切块数，未建索引时块数为零。"""
    data = data_directory()
    raw = data / "raw"
    with index_lock(data):
        target = data / INDEX_FILES[0]
        lines = target.read_text(encoding="utf-8").splitlines() if target.is_file() else []
        counts = Counter(json.loads(line)["doc"] for line in lines if line.strip())  # loads() 解析每块所属的文档。
        # relative_to() 计算相对路径；as_posix() 统一正斜杠，前端可直接编码进删除 URL。
        return [dict(name=p.relative_to(raw).as_posix(), chars=len(p.read_text(encoding="utf-8")), chunks=counts[p.stem])
                for p in source_paths(raw)]

if __name__ == "__main__":
    try:
        print(json.dumps(rebuild_all(), ensure_ascii=False))
    except APITimeoutError:
        raise SystemExit("向量接口超时，请检查网络后重试。") from None
    except APIError as error:
        status = getattr(error, "status_code", None)
        raise SystemExit(f"重建失败，向量接口返回：{status or type(error).__name__}。") from None
    except (OSError, ValueError, AssertionError) as error:
        raise SystemExit(f"重建失败：{error}") from None
