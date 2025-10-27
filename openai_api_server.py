"""
API Server tương thích với định dạng OpenAI và Claude
Cung cấp interface chuẩn /v1/chat/completions, kết nối đến dịch vụ CTO.NEW AI
Đồng thời cung cấp interface /v1/messages tương thích với Claude API
"""
import asyncio
import json
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Optional, List, Dict, Any, Union
import requests
import websockets
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel, Field


# ========== Cấu hình ==========
COOKIES_FILE = Path(__file__).with_name("cookies.txt")
_cookie_lock = threading.Lock()
_cookie_pool: List[str] = []
_cookie_index = 0
_cookie_mtime: Optional[float] = None


def _load_cookie_pool() -> None:
    """Load cookie list from disk and reset round-robin index."""
    global _cookie_pool, _cookie_index, _cookie_mtime
    try:
        current_mtime = COOKIES_FILE.stat().st_mtime
        raw_lines = COOKIES_FILE.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError as exc:
        raise RuntimeError(f"Cookie file not found: {COOKIES_FILE}") from exc

    cookies = [line.strip() for line in raw_lines if line.strip() and not line.strip().startswith("#")]
    if not cookies:
        raise RuntimeError(f"No cookies defined in {COOKIES_FILE}")

    _cookie_pool = cookies
    _cookie_index = 0
    _cookie_mtime = current_mtime


def get_cookie() -> str:
    """Return next cookie using round-robin rotation."""
    global _cookie_index
    with _cookie_lock:
        try:
            current_mtime = COOKIES_FILE.stat().st_mtime
        except FileNotFoundError as exc:
            raise RuntimeError(f"Cookie file not found: {COOKIES_FILE}") from exc

        if not _cookie_pool or _cookie_mtime != current_mtime:
            _load_cookie_pool()

        cookie = _cookie_pool[_cookie_index]
        _cookie_index = (_cookie_index + 1) % len(_cookie_pool)
        return cookie

# Ánh xạ model: Chuyển đổi tên model OpenAI sang adapter của CTO.NEW
MODEL_MAPPING = {
    "gpt-5": "GPT5",
    "claude-sonnet-4-5": "ClaudeSonnet4_5",
}

DEFAULT_ADAPTER = "ClaudeSonnet4_5"


# ========== Pydantic Models ==========
class Message(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str
    messages: List[Message]
    stream: bool = False
    temperature: Optional[float] = 1.0
    top_p: Optional[float] = 1.0
    max_tokens: Optional[int] = None


class Usage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ChatCompletionChoice(BaseModel):
    index: int
    message: Message
    finish_reason: str


class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: List[ChatCompletionChoice]
    usage: Usage


# Claude API Models
class ClaudeMessage(BaseModel):
    role: str
    content: Union[str, List[Dict[str, Any]]]


class ClaudeMessagesRequest(BaseModel):
    model: str
    messages: List[ClaudeMessage]
    max_tokens: int = 4096
    temperature: Optional[float] = 1.0
    top_p: Optional[float] = None
    stream: bool = False
    system: Optional[str] = None


class ClaudeContentBlock(BaseModel):
    type: str
    text: str


class ClaudeUsage(BaseModel):
    input_tokens: int
    output_tokens: int


class ClaudeMessagesResponse(BaseModel):
    id: str
    type: str = "message"
    role: str = "assistant"
    content: List[ClaudeContentBlock]
    model: str
    stop_reason: Optional[str] = "end_turn"
    usage: ClaudeUsage


# ========== FastAPI App ==========
app = FastAPI(title="OpenAI Compatible API", version="1.0.0")


# ========== Hàm hỗ trợ ==========
def get_clerk_info(cookie: str):
    """Lấy thông tin phiên Clerk"""
    url = "https://clerk.cto.new/v1/me/organization_memberships"
    params = {
        "paginated": "true",
        "limit": "10",
        "offset": "0",
        "__clerk_api_version": "2025-04-10",
        "_clerk_js_version": "5.102.0",
    }
    headers = {
        "accept": "application/json",
        "cookie": cookie,
        "user-agent": "Mozilla/5.0",
    }

    r = requests.get(url, headers=headers, params=params)
    r.raise_for_status()
    data = r.json()

    session_id = data["client"]["last_active_session_id"]
    user_id = data["client"]["sessions"][0]["user"]["id"]

    return session_id, user_id


def get_jwt_from_clerk(session_id: str, cookie: str) -> str:
    """Làm mới JWT"""
    url = (
        f"https://clerk.cto.new/v1/client/sessions/{session_id}/tokens"
        "?__clerk_api_version=2025-04-10&_clerk_js_version=5.101.1"
    )
    headers = {
        "accept": "application/json",
        "content-type": "application/x-www-form-urlencoded",
        "cookie": cookie,
        "user-agent": "Mozilla/5.0",
    }
    r = requests.post(url, headers=headers, data={})
    r.raise_for_status()
    jwt = r.json().get("jwt")
    return jwt


def create_chat(jwt: str, prompt: str, adapter: str) -> str:
    """Tạo phiên chat mới"""
    chat_id = str(uuid.uuid4())
    url = "https://api.enginelabs.ai/engine-agent/chat"
    headers = {
        "authorization": f"Bearer {jwt}",
        "accept": "application/json",
        "content-type": "application/json",
        "origin": "https://cto.new",
        "referer": "https://cto.new",
    }
    data = {
        "prompt": prompt,
        "chatHistoryId": chat_id,
        "adapterName": adapter
    }

    r = requests.post(url, headers=headers, json=data)
    r.raise_for_status()

    return chat_id


async def get_ai_response(chat_id: str, ws_user_token: str) -> str:
    """Lấy phản hồi AI đầy đủ từ WebSocket"""
    ws_url = (
        f"wss://api.enginelabs.ai/engine-agent/chat-histories/{chat_id}"
        f"/buffer/stream?token={ws_user_token}"
    )

    buffer = ""
    async with websockets.connect(ws_url, max_size=None) as ws:
        async for msg in ws:
            try:
                data = json.loads(msg)
            except Exception:
                continue

            if data.get("type") == "update" and data.get("buffer"):
                try:
                    inner = json.loads(data["buffer"])
                    if inner.get("type") == "chat":
                        content = inner.get("chat", {}).get("content", "")
                        buffer += content
                except Exception:
                    continue

            elif data.get("type") == "state" and not data["state"].get("inProgress"):
                break

    return buffer.strip()


async def stream_ai_response(chat_id: str, ws_user_token: str):
    """Stream phản hồi AI theo định dạng OpenAI"""
    ws_url = (
        f"wss://api.enginelabs.ai/engine-agent/chat-histories/{chat_id}"
        f"/buffer/stream?token={ws_user_token}"
    )

    async with websockets.connect(ws_url, max_size=None) as ws:
        async for msg in ws:
            try:
                data = json.loads(msg)
            except Exception:
                continue

            if data.get("type") == "update" and data.get("buffer"):
                try:
                    inner = json.loads(data["buffer"])
                    if inner.get("type") == "chat":
                        content = inner.get("chat", {}).get("content", "")
                        if content:
                            # Định dạng streaming OpenAI
                            chunk = {
                                "id": f"chatcmpl-{chat_id}",
                                "object": "chat.completion.chunk",
                                "created": int(time.time()),
                                "model": "gpt-4",
                                "choices": [{
                                    "index": 0,
                                    "delta": {"content": content},
                                    "finish_reason": None
                                }]
                            }
                            yield f"data: {json.dumps(chunk)}\n\n"
                except Exception:
                    continue

            elif data.get("type") == "state" and not data["state"].get("inProgress"):
                # Gửi dấu kết thúc
                final_chunk = {
                    "id": f"chatcmpl-{chat_id}",
                    "object": "chat.completion.chunk",
                    "created": int(time.time()),
                    "model": "gpt-4",
                    "choices": [{
                        "index": 0,
                        "delta": {},
                        "finish_reason": "stop"
                    }]
                }
                yield f"data: {json.dumps(final_chunk)}\n\n"
                yield "data: [DONE]\n\n"
                break


# ========== API Routes ==========
@app.get("/")
async def root():
    """Đường dẫn gốc"""
    return {
        "message": "OpenAI & Claude Compatible API Server",
        "endpoints": {
            "openai_chat": "/v1/chat/completions",
            "claude_messages": "/v1/messages",
            "models": "/v1/models"
        }
    }


@app.get("/v1/models")
async def list_models():
    """Liệt kê các model có sẵn"""
    return {
        "object": "list",
        "data": [
            {
                "id": model_name,
                "object": "model",
                "created": int(time.time()),
                "owned_by": "cto-new"
            }
            for model_name in MODEL_MAPPING.keys()
        ]
    }


@app.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest):
    """
    Interface chat completion tương thích OpenAI
    Hỗ trợ cả streaming và non-streaming
    """
    try:
        cookie = get_cookie()
        # Lấy thông tin xác thực
        session_id, ws_user_token = get_clerk_info(cookie)
        jwt = get_jwt_from_clerk(session_id, cookie)

        # Xác định adapter sử dụng
        adapter = MODEL_MAPPING.get(request.model, DEFAULT_ADAPTER)

        # Trích xuất tin nhắn cuối cùng của user làm prompt
        user_messages = [msg for msg in request.messages if msg.role == "user"]
        if not user_messages:
            raise HTTPException(status_code=400, detail="No user message found")

        prompt = user_messages[-1].content

        # Tạo phiên chat
        chat_id = create_chat(jwt, prompt, adapter)

        # Phản hồi streaming
        if request.stream:
            return StreamingResponse(
                stream_ai_response(chat_id, ws_user_token),
                media_type="text/event-stream"
            )

        # Phản hồi non-streaming
        response_content = await get_ai_response(chat_id, ws_user_token)

        return ChatCompletionResponse(
            id=f"chatcmpl-{chat_id}",
            created=int(time.time()),
            model=request.model,
            choices=[
                ChatCompletionChoice(
                    index=0,
                    message=Message(role="assistant", content=response_content),
                    finish_reason="stop"
                )
            ],
            usage=Usage(
                prompt_tokens=len(prompt) // 4,  # Ước tính sơ bộ
                completion_tokens=len(response_content) // 4,
                total_tokens=(len(prompt) + len(response_content)) // 4
            )
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


async def stream_claude_format(chat_id: str, ws_user_token: str, model: str):
    """Stream phản hồi theo định dạng Claude API"""
    ws_url = (
        f"wss://api.enginelabs.ai/engine-agent/chat-histories/{chat_id}"
        f"/buffer/stream?token={ws_user_token}"
    )

    # Gửi event khởi tạo
    message_id = f"msg_{uuid.uuid4().hex}"
    
    # message_start event
    yield f"event: message_start\ndata: {json.dumps({'type': 'message_start', 'message': {'id': message_id, 'type': 'message', 'role': 'assistant', 'content': [], 'model': model, 'usage': {'input_tokens': 0, 'output_tokens': 0}}})}\n\n"
    
    # content_block_start event
    yield f"event: content_block_start\ndata: {json.dumps({'type': 'content_block_start', 'index': 0, 'content_block': {'type': 'text', 'text': ''}})}\n\n"

    async with websockets.connect(ws_url, max_size=None) as ws:
        async for msg in ws:
            try:
                data = json.loads(msg)
            except Exception:
                continue

            if data.get("type") == "update" and data.get("buffer"):
                try:
                    inner = json.loads(data["buffer"])
                    if inner.get("type") == "chat":
                        content = inner.get("chat", {}).get("content", "")
                        if content:
                            # content_block_delta event
                            delta_event = {
                                "type": "content_block_delta",
                                "index": 0,
                                "delta": {"type": "text_delta", "text": content}
                            }
                            yield f"event: content_block_delta\ndata: {json.dumps(delta_event)}\n\n"
                except Exception:
                    continue

            elif data.get("type") == "state" and not data["state"].get("inProgress"):
                # content_block_stop event
                yield f"event: content_block_stop\ndata: {json.dumps({'type': 'content_block_stop', 'index': 0})}\n\n"
                
                # message_delta event
                yield f"event: message_delta\ndata: {json.dumps({'type': 'message_delta', 'delta': {'stop_reason': 'end_turn'}, 'usage': {'output_tokens': 0}})}\n\n"
                
                # message_stop event
                yield f"event: message_stop\ndata: {json.dumps({'type': 'message_stop'})}\n\n"
                break


@app.get("/v1/messages")
async def claude_messages_info():
    """
    Thông tin về endpoint Claude Messages API
    """
    return {
        "endpoint": "/v1/messages",
        "method": "POST",
        "description": "Claude API compatible messages endpoint",
        "supported_models": list(MODEL_MAPPING.keys()),
        "example": {
            "model": "claude-sonnet-4-5",
            "messages": [
                {"role": "user", "content": "Hello!"}
            ],
            "max_tokens": 4096,
            "stream": False
        }
    }


@app.post("/v1/messages")
async def claude_messages(request: ClaudeMessagesRequest):
    """
    Interface messages tương thích Claude API
    Hỗ trợ cả streaming và non-streaming
    """
    try:
        cookie = get_cookie()
        # Lấy thông tin xác thực
        session_id, ws_user_token = get_clerk_info(cookie)
        jwt = get_jwt_from_clerk(session_id, cookie)

        # Xác định adapter sử dụng
        adapter = MODEL_MAPPING.get(request.model, DEFAULT_ADAPTER)

        # Trích xuất tin nhắn cuối cùng của user làm prompt
        user_messages = [msg for msg in request.messages if msg.role == "user"]
        if not user_messages:
            raise HTTPException(status_code=400, detail="No user message found")

        # Xử lý content (có thể là string hoặc list)
        last_msg = user_messages[-1]
        if isinstance(last_msg.content, str):
            prompt = last_msg.content
        elif isinstance(last_msg.content, list):
            # Trích xuất content kiểu text
            text_parts = [block.get("text", "") for block in last_msg.content if block.get("type") == "text"]
            prompt = " ".join(text_parts)
        else:
            prompt = str(last_msg.content)

        # Tạo phiên chat
        chat_id = create_chat(jwt, prompt, adapter)

        # Phản hồi streaming
        if request.stream:
            return StreamingResponse(
                stream_claude_format(chat_id, ws_user_token, request.model),
                media_type="text/event-stream"
            )

        # Phản hồi non-streaming
        response_content = await get_ai_response(chat_id, ws_user_token)

        return ClaudeMessagesResponse(
            id=f"msg_{uuid.uuid4().hex}",
            type="message",
            role="assistant",
            content=[ClaudeContentBlock(type="text", text=response_content)],
            model=request.model,
            stop_reason="end_turn",
            usage=ClaudeUsage(
                input_tokens=len(prompt) // 4,
                output_tokens=len(response_content) // 4
            )
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
