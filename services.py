import asyncio
from collections import defaultdict
from openai import AsyncOpenAI
import config
from rag_service import rag_service

client = AsyncOpenAI(
    api_key=config.LLM_API_KEY,
    base_url=config.LLM_BASE_URL
)

chat_history = defaultdict(list)


async def stream_chat(session_id: str, message: str, use_rag: bool = False):
    history = chat_history[session_id][-(config.MAX_TURNS * 2):]
    prompt_to_send = message
    temperature = 0.7

    # 开启知识库模式时的前置检索
    if use_rag:
        if rag_service.get_status()["total_chunks"] == 0:
            yield "当前知识库为空，请先上传文档（.pdf / .txt / .md）后再开启知识库问答。"
            return

        # 在后台线程执行同步的向量检索，避免卡住 FastAPI 的异步事件循环
        hits = await asyncio.to_thread(rag_service.retrieve, message)

        if not hits:
            print(f"\n🔍 [RAG 检索] 问题: {message} | 未命中高于阈值的片段，已拦截\n")
            yield "当前知识库中未找到相关信息（相似度低于阈值，未调用大模型）。"
            return

        print(f"\n🔍 [RAG 检索] 问题: {message} | 命中 {len(hits)} 段：")
        for h in hits:
            loc = f"{h['source']} 第{h['page']}页" if h.get("page") else h["source"]
            preview = h["text"][:40].replace("\n", " ")
            print(f"   - [{loc} | 相似度 {h['score']}] {preview}...")

        prompt_to_send = rag_service.build_rag_prompt(message, hits)
        temperature = 0.1  # 知识库问答调低温度，严控幻觉

    messages = history + [{"role": "user", "content": prompt_to_send}]

    stream = await client.chat.completions.create(
        model=config.MODEL_NAME,
        messages=messages,
        temperature=temperature,
        stream=True,
        stream_options={"include_usage": True}
    )

    full_reply = []
    usage = None

    async for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            content = chunk.choices[0].delta.content
            full_reply.append(content)
            yield content

        if chunk.usage:
            usage = chunk.usage

    # 只把原始问题存进多轮历史，不存拼了大段原文的 prompt_to_send，防止撑爆后续 Token
    chat_history[session_id].append({"role": "user", "content": message})
    chat_history[session_id].append({"role": "assistant", "content": "".join(full_reply)})

    if usage:
        input_cost = (usage.prompt_tokens / 1_000_000) * config.INPUT_PRICE_PER_1M
        output_cost = (usage.completion_tokens / 1_000_000) * config.OUTPUT_PRICE_PER_1M
        total_cost = input_cost + output_cost
        mode_tag = "RAG模式" if use_rag else "普通模式"
        print(
            f"\n📊 [计费小票 - {mode_tag}] 用户: {session_id} | "
            f"输入: {usage.prompt_tokens} tokens | "
            f"输出: {usage.completion_tokens} tokens | "
            f"总计: {usage.total_tokens} tokens | "
            f"本次花费: ¥{total_cost:.6f}\n"
        )


def clear_history(session_id: str):
    if session_id in chat_history:
        del chat_history[session_id]