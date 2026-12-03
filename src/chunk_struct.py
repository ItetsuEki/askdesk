"""按文档结构切块，保留问答和表格边界，并写出 JSONL。"""

import json
import os
import re
import sys
from datetime import date
from pathlib import Path

# resolve() 返回脚本的绝对路径，往上两级找到项目根。
ROOT = Path(__file__).resolve().parent.parent
MODEL_PREFIX = re.compile(r"^([A-Za-z]+-[0-9][A-Za-z0-9]*)(?:-|$)")  # compile() 保存可复用的型号匹配规则。


def parse_effective_date(text: str) -> str:
    """只从第二行读取合法生效日期；缺少标记、格式错误或日期不存在时返回空串。"""
    lines = text.splitlines()  # splitlines() 按实际换行拆行，空白行也参与定位。
    if len(lines) < 2:
        return ""
    # fullmatch() 匹配整行，防止把正文或带额外说明的日期误作生效日期。
    match = re.fullmatch(r"> 生效日期：([0-9]{4}-[0-9]{2}-[0-9]{2})", lines[1])
    if not match:
        return ""
    value = match[1]
    try:
        date.fromisoformat(value)  # fromisoformat() 校验实际日历日期，非法日期抛出 ValueError。
    except ValueError:
        return ""
    return value


def document_metadata(path: Path, raw_dir: Path, text: str) -> dict[str, str]:
    """返回一份文档所有块共用的目录分类、文件名前缀和生效日期。"""
    # is_relative_to() 判断是否属于原始目录。后台暂存文件发布到顶层，也归为通用。
    category = path.parent.name if path.parent != raw_dir and path.is_relative_to(raw_dir) else "通用"
    # match() 从文件名开头识别带连字符的型号，避免把 AD-200 切成 AD。
    model = MODEL_PREFIX.match(path.stem)
    product = model[1] if model else path.stem.split("-", 1)[0]
    return {"category": category, "product": product, "effective_date": parse_effective_date(text)}


def split_section(lines: list[str]) -> list[str]:
    """按问题和表格边界切分小节正文，返回非空的块列表。"""
    blocks = []
    current = []
    in_table = False
    for line in lines:
        # startswith() 判断行首。相邻的表格行状态相同，可以一起保留。
        is_table = line.startswith("|")
        if current and (line.startswith("**Q：") or is_table != in_table):
            # join() 用换行接回原文，保留问答、表格和正文的行结构。
            blocks.append("\n".join(current).strip("\n"))
            current = []
        current.append(line)
        in_table = is_table
    blocks.append("\n".join(current).strip("\n"))
    # strip() 去掉首尾空白，用来过滤仅有空白的块，返回时保留原正文。
    return [block for block in blocks if block.strip()]


def split_markdown(text: str) -> list[tuple[str, str]]:
    """返回 Markdown 的 (小节标题, 块文本) 列表，前言并入首块。"""
    # splitlines() 把文本按行拆开；enumerate() 同时提供定位小节所需的下标。
    lines = text.splitlines()
    starts = [i for i, line in enumerate(lines) if line.startswith("## ")]
    if not starts:
        # 没有二级标题时按正文处理，标题字段为空，仍给块加上清楚的前缀。
        return [("", f"【正文】\n{part}") for part in split_section(lines)]

    preamble = "\n".join(lines[:starts[0]]).strip("\n")
    blocks = []
    # zip() 配对相邻小节的起点，最后一节的终点是文件末尾。
    for start, end in zip(starts, starts[1:] + [len(lines)]):
        title_line = lines[start]
        heading = title_line[3:].strip()  # 去掉 "## "，字段里只存标题文字。
        parts = split_section(lines[start + 1:end]) or [""]
        for part in parts:
            # 小节名已在前缀里，正文直接用原片段，避免重复插入 Markdown 标题。
            body = part
            if not blocks and preamble.strip():
                body = f"{preamble}\n\n{body}" if body else preamble
            prefix = f"【{heading}】"
            blocks.append((heading, f"{prefix}\n{body}" if body else prefix))
    return blocks


def split_long_paragraph(text: str) -> list[str]:
    """返回原段落；超过 600 字时返回 400 字、重叠 80 字的切片。"""
    if len(text) <= 600:
        return [text]
    parts = []
    # range() 按 400 - 80 递增起点，让相邻切片重叠 80 字。
    for start in range(0, len(text), 400 - 80):
        end = start + 400
        parts.append(text[start:end])
        if end >= len(text):  # 覆盖到末尾后，避免额外生成只含重叠内容的块。
            break
    return parts


def split_plain_text(text: str) -> list[tuple[str, str]]:
    """按空行分段并合并短段，返回标题字段为空的块列表。"""
    paragraphs = []
    lines = []
    # 追加一个空行作为结束信号，保证末段也能入列。
    for line in text.splitlines() + [""]:
        if line.strip():
            lines.append(line)
        elif lines:
            paragraphs.append("\n".join(lines))
            lines = []

    groups = []
    pending = ""
    for paragraph in paragraphs:
        # 合并时放回一个空行，避免两段的文字粘在一起。
        pending = f"{pending}\n\n{paragraph}" if pending else paragraph
        if len(pending) >= 80:
            groups.append(pending)
            pending = ""
    if pending:
        # 文末短段并回前一组；整份文档不足 80 字时，仍保留这一份内容。
        if groups:
            groups[-1] += f"\n\n{pending}"
        else:
            groups.append(pending)
    return [("", part) for group in groups for part in split_long_paragraph(group)]


def main() -> None:
    """逐文件写入 struct.jsonl 并打印统计，返回 None。"""
    # getenv() 读取数据目录配置，相对路径以项目根为准。
    data_dir = ROOT / Path(os.getenv("DATA_DIR", "data"))
    raw_dir = data_dir / "raw"
    if not raw_dir.is_dir():
        raise SystemExit(f"找不到原始文档目录：{raw_dir}")
    # rglob() 递归枚举目录项，sorted() 固定文件处理顺序。
    paths = sorted(raw_dir.rglob("*"), key=lambda path: (path.name, path))
    target = data_dir / "chunks" / "struct.jsonl"
    # mkdir() 创建输出目录，目录已存在时也能重复运行。
    target.parent.mkdir(parents=True, exist_ok=True)
    sizes = []
    # open() 返回写入对象，w 模式覆盖旧结果，退出 with 时关闭文件。
    with target.open("w", encoding="utf-8", newline="\n") as output:
        for path in paths:
            suffix = path.suffix.lower()
            if not path.is_file() or suffix not in {".md", ".txt"}:
                continue
            try:
                # read_text() 返回 UTF-8 解码后的全文。
                text = path.read_text(encoding="utf-8")
            except (OSError, UnicodeError) as exc:
                print(f"跳过 {path.name}，无法读取（{type(exc).__name__}）。", file=sys.stderr)
                continue
            # replace() 返回替换后的文本，先处理 CRLF，避免一次换行变成两次。
            text = text.replace("\r\n", "\n").replace("\r", "\n")
            metadata = document_metadata(path, raw_dir, text)  # 每份文档解析一次，所有块继承同一份元数据。
            blocks = split_markdown(text) if suffix == ".md" else split_plain_text(text)
            for seq, (heading, body) in enumerate(blocks, 1):
                row = {
                    "id": f"{path.stem}-{seq:03d}",  # stem 去掉扩展名，03d 在左边补零。
                    "doc": path.stem,
                    "heading": heading,
                    "seq": seq,
                    "text": body,
                    "chars": len(body),  # 按实际写入的文本计数，包括标题和前缀。
                    **metadata,
                }
                # dumps() 返回一行 JSON 文本，保留中文并转义块内换行。
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
                sizes.append(row["chars"])
            print(f"doc={path.name} 字符数={len(text)} 块数={len(blocks)}")

    # 目录为空或所有文件都读失败时，用 0 显示汇总。
    average = sum(sizes) / len(sizes) if sizes else 0
    print(f"总块数={len(sizes)} 平均字数={average:.2f} 最长={max(sizes, default=0)} 最短={min(sizes, default=0)}")


if __name__ == "__main__":
    main()
