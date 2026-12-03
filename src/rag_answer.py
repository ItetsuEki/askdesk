"""检索资料，按相似度阈值拒答或生成带引用的答案。"""
import argparse
import json
import os
import re
from collections.abc import Generator
from datetime import datetime, timezone
from math import isfinite
from pathlib import Path
from time import perf_counter
from openai import APIError, APITimeoutError, OpenAI
if __package__:
    from .llm import make_client, require_setting
    from .embed import ROOT, load_env
    from .retrieve import search
else:
    from llm import make_client, require_setting
    from embed import ROOT, load_env
    from retrieve import search
SYSTEM = """你是电商售后客服。只能依据下面【资料】回答，不得使用资料以外的知识，也不得做任何推断。
规则：
a) 每个结论后面必须标出处编号，如 [1]。
b) 多段资料重复时，合并成一句，只引用信息最完整的那一条（不要念两遍）。
c) 只有当问题涉及"具体某一单的进度 / 时限 / 金额"时，才在答案末尾补一句
"具体到您这一单，请提供订单号我帮您查。"
技术咨询、参数查询、政策咨询一律不加这句。
d) 问题包含多个子问题、资料只能回答其中一部分时：回答能回答的部分，并明确说明哪一部分资料里没有。不要因为一部分答不上就整题拒答。
e) 只有当资料与问题完全无关时才拒答。拒答时只输出这句：
"这个问题资料里没有写，我帮你转人工客服。"
禁止列举资料里包含什么，不许出现"资料只提到…""现有条款只提到…"这类句子。
f) 先判断用户在问什么，再作答：
  - 问"是不是/能不能/在不在保" → 第一句直接给结论，再补条件
  - 问"多久/多少钱/多少天" → 第一句直接给数字，再补例外
  - 问进度/催办 → 说明"具体进度需要查询"，并给出可查的途径与时限承诺
  - 问"为什么/怎么回事" → 先给原因，再给处理办法
  不要只摘抄最相关的一段资料，也不要把"是/否"问题答成流程说明。
f2) "先给结论"的前提是资料里有明确结论。
   资料没有覆盖时，仍然按规则 e) 回答"资料里没有写"，
   不允许为了凑一个结论而编造或推断。
回答不超过 120 字，中文，不要加"客服："前缀。

示例1（技术问题，不加订单号）：
问：音量调到最大还是很小
答：可能是音量限制或出音孔堵塞，建议先检查手机绝对音量、清理出音孔 [1]。
示例2（订单问题，加订单号）：
问：我三天前下的单怎么还没发
答：现货订单 48 小时内发出，节假日顺延 [1]。具体到您这一单，请提供订单号我帮您查。
示例3（是非题，先给结论）：
问：用了两个月右耳连不上，还在保修期吗
答：在保修期内，整机保修一年，以签收日期为准 [1]。是否属于保修范围仍需检测判定 [2]。
示例4（催进度，说明查不了但给路径）：
问：寄回去一周了没消息
答：具体维修进度需要凭订单号或运单号查询，我这边查不到实时状态 [1]。维修周期一般为 7 到 15 个工作日，超过后可申请复检 [2]。

示例5（是非题，但资料没有答案）：
问：能开发票给个人吗
答：资料里没有说明个人抬头能否开票，只写明支持电子普票和专票 [1]。建议联系客服确认。

示例6（问"能不能指定"，不等于"发什么快递"）：
问：能指定发顺丰吗
答：不能指定快递，客服无法干预仓库选商；但默认发货是顺丰，偏远地区转邮政 [1][2]。"""
REFUSAL = "这个问题资料里没有写，我帮你转人工客服。"
DEFAULT_MIN_SCORE = 0.5
def load_headings(path: Path) -> dict[str, str]:
    """返回块 ID 对应的真实小节标题，无标题的块对应空字符串。"""
    headings = {}
    # 从块文件按 ID 补齐标题，避免靠行号对齐。
    for line in path.read_text(encoding="utf-8").splitlines():  # read_text() 读全文，splitlines() 拆成行。
        if line.strip():
            chunk = json.loads(line)  # loads() 解析一条 JSON 记录。
            headings[chunk["id"]] = chunk.get("heading") or ""
    return headings

def build_messages(query: str, blocks: list[dict], headings: dict[str, str], *, max_chars: int = 120) -> list[dict]:
    """按检索顺序编号资料，返回要发送给生成模型的两条消息。"""
    materials = []
    for number, block in enumerate(blocks, 1):
        chunk_id = block["chunk_id"]
        heading = headings.get(chunk_id, "")
        source = f"{chunk_id} / {heading}" if heading else chunk_id
        materials.append(f"[{number}]（来源：{source}）{block['text']}")
    context = "\n\n".join(materials)  # join() 按原编号顺序用换行拼接资料。
    return [{"role": "system", "content": SYSTEM.replace("不超过 120 字", f"不超过 {max_chars} 字", 1)},
            {"role": "user", "content": f"【资料】\n{context}\n\n【问题】{query}"}]

def _reply_events(client: OpenAI, model: str, messages: list[dict]) -> Generator[dict, None, tuple[str, tuple[int, int] | None]]:
    """逐块交出 delta 事件，读完后返回全文和用量。"""
    pieces, tokens = [], None
    # create() 返回可迭代的响应；最后的用量块可能没有回答文本。
    with client.chat.completions.create(model=model, messages=messages, stream=True, stream_options={"include_usage": True}) as stream:
        for chunk in stream:
            if chunk.usage is not None:
                tokens = (chunk.usage.prompt_tokens, chunk.usage.completion_tokens)
            if chunk.choices and (piece := chunk.choices[0].delta.content):
                pieces.append(piece)
                yield {"type": "delta", "text": piece}
    return "".join(pieces), tokens

def _consume(events, handle):
    """逐条交给回调处理，返回生成器结束时带回的元数据。"""
    while True:
        try:
            event = next(events)  # next() 取出下一条事件，结束时抛 StopIteration。
        except StopIteration as end:
            return end.value
        handle(event)

def stream_reply(client: OpenAI, model: str, messages: list[dict], *, display: bool = True) -> tuple[str, tuple[int, int] | None]:
    """按需流式显示回答，返回全文和用量；缺用量时返回 None。"""
    events = _reply_events(client, model, messages)
    try:
        return _consume(events, lambda event: print(event["text"], end="", flush=True) if display else None)
    finally:
        events.close()  # close() 结束生成器，提前退出时也释放模型连接。
        if display:
            print()  # 正常结束或中途出错都给已显示的内容换行。

def _citation_numbers(answer: str) -> list[int]:
    """返回答案中去重并排序的引用编号，供终端和 API 共用。"""
    return sorted({int(n) for n in re.findall(r"\[(-?[0-9]+)\]", answer)})  # findall() 提取所有引用。

def print_citations(answer: str, blocks: list[dict], headings: dict[str, str]) -> list[int]:
    """打印实际引用及越界警告，返回有效引用编号的升序列表。"""
    valid = []
    for number in _citation_numbers(answer):
        if 1 <= number <= len(blocks):
            valid.append(number)
        else:
            print(f"警告：答案引用了超出资料范围的编号 [{number}]。")
    if valid:
        print("\n引用来源：")
    for number in valid:
        chunk_id = blocks[number - 1]["chunk_id"]  # 引用从 1 开始，列表下标从 0 开始。
        heading = headings.get(chunk_id, "")
        suffix = f"《{heading}》" if heading else ""
        print(f"[{number}] {chunk_id}{suffix}")
    return valid

def append_trace(query: str, blocks: list[dict], answer: str, citations: list[int],
                 started: float, tokens: tuple[int, int] | None, *, refused: bool) -> dict:
    """追加一行回答或拒答日志，并返回同一条记录。"""
    tokens_in, tokens_out = tokens if tokens is not None else (None, None)
    record = {
        "ts": datetime.now(timezone.utc).isoformat(),  # isoformat() 生成带时区的时间文本。
        "query": query, "refused": refused,
        "retrieved": [{"chunk_id": row["chunk_id"], "score": row["score"]} for row in blocks],
        "answer": answer, "citations": citations,
        "latency_ms": round((perf_counter() - started) * 1000),
        "tokens_in": tokens_in, "tokens_out": tokens_out,
    }
    target = ROOT / "out" / "rag_trace.jsonl"
    target.parent.mkdir(parents=True, exist_ok=True)  # mkdir() 创建日志目录，已存在时继续。
    with target.open("a", encoding="utf-8") as output:  # open() 的 a 模式保留旧日志并追加。
        output.write(json.dumps(record, ensure_ascii=False) + "\n")  # dumps() 转义答案里的换行。
    return record

def answer_stream(
    query: str, k: int = 6, min_score: float = 0.5, *, max_chars: int = 120,
    category: str | None = None, use_hybrid: bool | None = None, hybrid_weight: float | None = None,
    use_date_filter: bool | None = None, as_of_date: str | None = None,
) -> Generator[dict, None, dict]:
    """依次交出检索、增量和终态事件，结束时返回日志用的内部数据。"""
    started = perf_counter()  # perf_counter() 返回计时值，前后相减得到整轮耗时。
    load_env(ROOT / ".env")
    # 保留检索结果用于展示，拒答仍按最高分判断；该分数由检索模式决定。
    blocks = search(query, k, min_score=0, category=category, use_hybrid=use_hybrid,
                    hybrid_weight=hybrid_weight, use_date_filter=use_date_filter, as_of_date=as_of_date)
    retrieved = [{"chunk_id": b["chunk_id"], "doc": b["doc"], "score": b["score"], "text_preview": b["text"][:120]}
                 for b in blocks]
    yield {"type": "start", "retrieved": retrieved}
    if not blocks or blocks[0]["score"] < min_score:  # 硬拒时到这里就返回，避免请求生成模型。
        yield {"type": "refused", "refused": True}
        return {"headings": {}, "tokens": (0, 0)}
    data = ROOT / os.getenv("DATA_DIR", "data")  # getenv() 读取数据目录配置。
    headings = load_headings(data / "chunks" / "struct.jsonl")
    messages = build_messages(query, blocks, headings, max_chars=max_chars)
    model = require_setting("CHAT_MODEL")
    with make_client() as client:
        answer, tokens = yield from _reply_events(client, model, messages)
    if "资料里没有提到" in answer or "没有相关内容" in answer:
        answer = REFUSAL
    refused = any(phrase in answer for phrase in ("资料里没有写", "没有相关内容", "转人工"))
    # 合并连续换行，并把行首标点接回上一行。终态、CLI 和日志共用这份完整答案。
    answer = re.sub(r"\n(?:[ \t]*\n)+", "\n", answer.replace("\r\n", "\n").replace("\r", "\n"))
    answer = re.sub(r"(?<=[^\n])\n[ \t]*(?=[。，、；])", "", answer)
    citations = [{"n": n, "chunk_id": blocks[n - 1]["chunk_id"], "doc": blocks[n - 1]["doc"]}
                 for n in _citation_numbers(answer) if 1 <= n <= len(blocks)]
    yield {"type": "done", "answer": answer, "citations": citations, "refused": refused,
           "latency_ms": round((perf_counter() - started) * 1000)}
    return {"headings": headings, "tokens": tokens}

def answer_query(query: str, k: int, min_score: float, *, max_chars: int = 120) -> dict:
    """消费事件流，按原格式打印回答和来源，并返回追踪日志。"""
    started = perf_counter()
    events = []
    meta = _consume(answer_stream(query, k, min_score, max_chars=max_chars), events.append)
    blocks, terminal = events[0]["retrieved"], events[-1]
    refused = terminal["refused"]
    # 用终态中的文本显示回答，拒答标志只用于记录，不参与正文替换。
    answer = REFUSAL if terminal["type"] == "refused" else terminal["answer"]
    print(answer, flush=True)
    citations = print_citations(answer, blocks, meta["headings"])
    return append_trace(query, blocks, answer, citations, started, meta["tokens"], refused=refused)

def main() -> None:
    """解析单条查询的参数并运行，返回 None。"""
    parser = argparse.ArgumentParser(description="生成带来源引用的知识库答案")  # 创建参数解析器。
    parser.add_argument("--query", required=True)  # add_argument() 注册命令行选项。
    parser.add_argument("--k", type=int, default=3)
    hint = "默认 0.5，来自 12 题阈值扫描（out/threshold_sweep.md）。仅作成本闸门，最终是否作答由模型判断。"
    parser.add_argument("--min-score", type=float, default=DEFAULT_MIN_SCORE, help=hint)
    args = parser.parse_args()  # parse_args() 返回本次运行的参数值。
    if not args.query.strip() or args.k < 1 or not isfinite(args.min_score):
        parser.error("需要非空问题、正整数 --k 和有限的 --min-score。")
    answer_query(args.query, args.k, args.min_score)

if __name__ == "__main__":
    try:
        main()
    except APITimeoutError:
        raise SystemExit("请求超时，请检查网络后重试。") from None
    except APIError as exc:
        status = getattr(exc, "status_code", None)
        if status == 401:
            raise SystemExit("密钥验证失败（401），请检查 SILICONFLOW_API_KEY 或 DEEPSEEK_API_KEY。") from None
        raise SystemExit(f"请求失败（{status or type(exc).__name__}），请稍后重试。") from None
    except (OSError, ValueError, EOFError) as exc:
        raise SystemExit(f"问答失败：{exc}") from None
