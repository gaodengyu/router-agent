"""
Router Agent — FastAPI 服务器
=============================================
启动方式:
    python router_server.py

接口:
    POST   /api/chat             — 总对话接口（Router 调度所有 Agent）
    GET    /api/health           — 健康检查
    GET    /api/sessions         — 活跃会话列表
    DELETE /api/sessions/{id}    — 清除会话
"""
import os
import sys
import logging
import time
import json
from contextlib import asynccontextmanager
from collections import deque

# 确保可以 import router_agent
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from router_agent import invoke_router, invoke_router_structured, clear_session, check_health, DEFAULT_AGENTS

# ==========================================
# 日志
# ==========================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] RouterServer - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("RouterServer")

# 最近 200 条调用日志
recent_logs = deque(maxlen=200)


def _add_log(session_id, message, reply, subtask_count, elapsed):
    recent_logs.append({
        "time": time.strftime("%H:%M:%S"),
        "session": session_id,
        "input": message[:80],
        "reply": reply[:80],
        "subtasks": subtask_count,
        "elapsed": f"{elapsed:.1f}s",
    })


# ==========================================
# 数据模型
# ==========================================

class ChatRequest(BaseModel):
    """对话请求"""
    message: str = Field(..., description="客人消息", min_length=1, max_length=2000)
    session_id: str = Field(default="default", description="会话标识，建议用房间号")
    room_id: str = Field(default="", description="房间号（可选，帮助 Router 理解上下文）")


class ChatResponse(BaseModel):
    """对话响应 — Router 版本"""
    response: str = Field(..., description="Router 融合后的自然语言回复")
    session_id: str = Field(..., description="会话标识（回传）")
    subtask_count: int = Field(default=0, description="分解出的子任务数")
    dispatch_results: list[dict] = Field(default_factory=list, description="各 Agent 的返回详情")


class HealthResponse(BaseModel):
    """健康检查响应"""
    status: str
    agent: str
    model: str
    agents_available: list[str]


# ==========================================
# FastAPI 应用 & 生命周期
# ==========================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """启动 / 关闭时的钩子"""
    logger.info("=" * 50)
    logger.info("🧭 Router Agent 服务器启动")
    logger.info("   已注册 Agent:")
    for a in DEFAULT_AGENTS:
        logger.info("     • %s (%s) → %s", a.display_name, a.name, a.endpoint)
    logger.info("=" * 50)
    yield
    logger.info("Router 服务器已关闭")


app = FastAPI(
    title="Hotel Router Agent",
    description="酒店智能语音助手 — Router 调度中枢，协调客房、点餐、控制、问询四个专业 Agent",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS — 允许语音 Agent / 前端从任何来源调用
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==========================================
# API 端点
# ==========================================

@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    核心对话接口 — Router 调度所有专业 Agent。

    语音 Agent 将 STT 后的文字 POST 到此端点，
    Router 自动分解多意图、并行调 Agent、融合回复。
    """
    logger.info("会话[%s] 收到: %s", request.session_id, request.message[:100])

    t0 = time.time()
    try:
        structured = invoke_router_structured(
            message=request.message,
            session_id=request.session_id,
            room_id=request.room_id,
        )
    except Exception as e:
        logger.error("会话[%s] 处理失败: %s", request.session_id, str(e))
        raise HTTPException(status_code=500, detail="内部处理错误，请稍后重试")

    elapsed = time.time() - t0
    reply = structured.get("response_text", "")
    subtask_count = structured.get("subtask_count", 0)
    dispatch_results = structured.get("dispatch_results", [])

    _add_log(request.session_id, request.message, reply, subtask_count, elapsed)

    return ChatResponse(
        response=reply,
        session_id=request.session_id,
        subtask_count=subtask_count,
        dispatch_results=dispatch_results,
    )


@app.get("/api/health", response_model=HealthResponse)
async def health():
    """
    健康检查接口。
    返回 Router 自身状态 + 所有子 Agent 的连通性。
    """
    agent_status = check_health()
    available = [name for name, h in agent_status.items() if h.get("online")]
    return HealthResponse(
        status="ok",
        agent="RouterAgent",
        model="qwen35-4b (vLLM)",
        agents_available=available,
    )


@app.get("/api/monitor/logs")
async def monitor_logs():
    """返回最近 200 条调用记录"""
    return {"total": len(recent_logs), "logs": list(recent_logs)}


@app.post("/api/monitor/logs/clear")
async def clear_monitor_logs():
    """清空监控日志"""
    count = len(recent_logs)
    recent_logs.clear()
    logger.info("监控日志已清空（共 %d 条）", count)
    return {"status": "ok", "message": f"已清空 {count} 条日志"}


@app.get("/api/agents")
async def list_agents():
    """列出所有注册的专业 Agent 及健康状态"""
    return check_health()


@app.get("/api/monitor/agents")
async def monitor_agents():
    """
    实时监测所有 Agent — 用 POST /api/chat 真实 ping 每个 Agent。
    浏览器跨域不能直接调 192.168.x.x，由 Router 服务端中转。
    返回每个 Agent 的在线状态 + 延迟 + 回复摘要。
    """
    import time as _time
    from urllib.request import Request, urlopen as _urlopen
    from urllib.error import URLError as _URLError, HTTPError as _HTTPError
    from concurrent.futures import ThreadPoolExecutor

    def _ping_one(a):
        t0 = _time.time()
        try:
            payload = json.dumps({"message": "ping", "session_id": "monitor"}).encode("utf-8")
            headers = {"Content-Type": "application/json; charset=utf-8"}
            if a.auth_header:
                headers["Authorization"] = a.auth_header
            req = Request(a.endpoint, data=payload, headers=headers, method="POST")
            with _urlopen(req, timeout=8) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                reply = body.get(a.response_field, "")[:40]
                ms = round((_time.time() - t0) * 1000)
                return {"name": a.name, "display": a.display_name,
                        "online": True, "latency_ms": ms, "reply_preview": reply,
                        "endpoint": a.endpoint}
        except Exception as e:
            ms = round((_time.time() - t0) * 1000)
            return {"name": a.name, "display": a.display_name,
                    "online": False, "latency_ms": ms, "error": str(e)[:100],
                    "endpoint": a.endpoint}

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_ping_one, DEFAULT_AGENTS))

    online_count = sum(1 for r in results if r["online"])
    return {
        "total": len(results),
        "online": online_count,
        "checked_at": _time.strftime("%H:%M:%S"),
        "agents": results,
    }


@app.get("/api/sessions")
async def list_sessions():
    """列出当前活跃会话"""
    return {
        "message": "MemorySaver 模式下会话存储在内存中，重启后自动清除",
        "note": "升级为持久化存储后可查询完整会话列表",
    }


@app.delete("/api/sessions/{session_id}")
async def delete_session(session_id: str):
    """清除指定会话的对话历史"""
    clear_session(session_id)
    logger.info("会话[%s] 已手动清除", session_id)
    return {"status": "ok", "message": f"会话 {session_id} 已清除"}


# ==========================================
# 页面路由
# ==========================================

@app.get("/", response_class=HTMLResponse)
async def panel_page():
    """启动面板（点击操作）"""
    panel_path = os.path.join(os.path.dirname(__file__), "面板.html")
    if os.path.exists(panel_path):
        with open(panel_path, "r", encoding="utf-8") as f:
            return f.read()
    return "<h1>面板未找到</h1>"


@app.get("/chat", response_class=HTMLResponse)
async def chat_page():
    """总对话聊天界面"""
    chat_path = os.path.join(os.path.dirname(__file__), "chat_ui.html")
    if os.path.exists(chat_path):
        with open(chat_path, "r", encoding="utf-8") as f:
            return f.read()
    return "<h1>聊天界面未找到</h1>"


@app.get("/test", response_class=HTMLResponse)
async def test_page():
    """极简连通测试页"""
    test_path = os.path.join(os.path.dirname(__file__), "test.html")
    if os.path.exists(test_path):
        with open(test_path, "r", encoding="utf-8") as f:
            return f.read()
    return "<h1>测试页未找到</h1>"


# ==========================================
# 直接运行
# ==========================================

if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("ROUTER_PORT", "8080"))
    uvicorn.run(
        "router_server:app",
        host="0.0.0.0",
        port=port,
        reload=False,
        log_level="info",
    )
