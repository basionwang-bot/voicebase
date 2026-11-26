"""An independent, loopback-only text model backend used for interchange testing."""
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .backends import MLXJudge


class Message(BaseModel):
    role: str
    content: str = Field(max_length=4000)


class Completion(BaseModel):
    model: str
    messages: list[Message] = Field(max_length=12)
    max_tokens: int = Field(default=120, ge=1, le=160)


def create_reply_app(path: Path, model_name="qwen2.5-local"):
    state = {}
    @asynccontextmanager
    async def lifespan(app):
        import asyncio
        state["model"] = await asyncio.to_thread(MLXJudge, path)
        yield
        state.clear()
    app = FastAPI(lifespan=lifespan)

    @app.get("/health")
    def health():
        return {"ready": "model" in state, "model": model_name}

    @app.post("/v1/chat/completions")
    def complete(body: Completion):
        if body.model != model_name:
            raise HTTPException(422, "此服务只加载了 " + model_name)
        if "model" not in state:
            raise HTTPException(503, "回复模型尚未加载")
        system = "没有接入日历、联系人或设备数据；不编造个人安排或声称已完成外部操作。\n" + "\n".join(m.content for m in body.messages if m.role == "system")
        user = "\n".join(m.content for m in body.messages if m.role != "system")
        text = state["model"].generate(system, user, max_tokens=body.max_tokens)
        return {"model": model_name, "choices": [{"message": {"role": "assistant", "content": text}}]}
    return app
