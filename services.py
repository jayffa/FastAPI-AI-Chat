from collections import defaultdict
from openai import AsyncOpenAI
import config

client = AsyncOpenAI(
    api_key=config.LLM_API_KEY,
    base_url=config.LLM_BASE_URL
)

chat_history = defaultdict(list)

async def stream_chat(session_id: str, message: str):
    history = chat_history[session_id][-(config.MAX_TURNS * 2):]
    messages = history + [{"role": "user", "content": message}]

    stream = await client.chat.completions.create(
        model=config.MODEL_NAME,
        messages=messages,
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

    chat_history[session_id].append({"role": "user", "content": message})
    chat_history[session_id].append({"role": "assistant", "content": "".join(full_reply)})


    if usage:
        input_cost = (usage.prompt_tokens / 1_000_000) * config.INPUT_PRICE_PER_1M
        output_cost = (usage.completion_tokens / 1_000_000) * config.OUTPUT_PRICE_PER_1M
        total_cost = input_cost + output_cost
        print(
            f"\n📊 [计费小票] 用户: {session_id} | "
            f"输入: {usage.prompt_tokens} tokens | "
            f"输出: {usage.completion_tokens} tokens | "
            f"总计: {usage.total_tokens} tokens | "
            f"本次花费: ¥{total_cost:.6f}\n"
        )


def clear_history(session_id: str):
    if session_id in chat_history:
        del chat_history[session_id]

