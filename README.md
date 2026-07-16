# 🧭 Router Agent — 多智能体路由调度中枢

## 架构位置

```
用户在客房说话
       │
       ▼  (语音输入)
┌─────────────────────┐
│   🎤 语音 Agent      │  ← STT: 语音 → 文字
│                     │
│  ② 文字传给 Router   │
│  ┌─────────────────┐│
│  │  🧭 Router Agent ││  ← 本模块
│  │  (LangGraph)    ││
│  │                 ││
│  │  RAG → 分解 →   ││     四步线性流水线
│  │  分发 → 融合     ││
│  └────────┬───┬───┬┘│
│           │   │   │  │
│  ┌────────▼─▼─▼─▼──┐│
│  │ 客房 点餐 控制 礼宾││  ← 4 个专业 Agent
│  └────────┬───┬───┬┘│
│           │   │   │  │
│  ⑤ 融合回复          │
│  ⑥ TTS: 文字 → 语音  │
└─────────────────────┘
       │
       ▼  (语音输出)
  客人听到回复
```

## 与客房 Agent 同架构

| 组件 | 客房 Agent | Router Agent |
|------|-----------|-------------|
| 框架 | LangGraph | LangGraph ✅ |
| State | messages + context | messages + context ✅ |
| RAG | TF-IDF SimpleRetriever | TF-IDF SimpleRetriever ✅ |
| System Prompt | 客房服务管家 | 路由调度中枢 ✅ |
| 图结构 | RAG → agent ⇄ tools (ReAct) | RAG → decompose → dispatch → fuse (Pipeline) |
| 记忆 | MemorySaver + JSON | MemorySaver + JSON ✅ |
| 接口 | invoke_agent / invoke_agent_structured | invoke_router / invoke_router_structured ✅ |

**唯一的区别**：客房 Agent 是 ReAct 循环（LLM ⇄ 工具，有条件边），Router 是线性流水线（没有循环，一次走完）。

## 四步流水线

```
START → RAG → decompose → dispatch → fuse → END
  │       │        │           │          │
  │    检索酒店   LLM拆解    并行HTTP    LLM融合
  │    全服务知识  多意图      调各Agent   多回复→一句话
```

### 节点详解

| 节点 | 做什么 | 怎么做的 |
|------|--------|---------|
| **RAG** | 检索全酒店服务知识 | TF-IDF 向量检索 `hotel_services.txt` |
| **decompose** | 「关灯送毛巾」→ `[{control:关灯}, {room_service:送毛巾}]` | LLM 分析 → JSON 子任务列表 |
| **dispatch** | 同时调多个 Agent | `ThreadPoolExecutor` 并行 HTTP POST |
| **fuse** | 「灯已关」+「毛巾马上到」→ 一句自然的话 | LLM 合并为口语化回复 |

## 快速使用

```python
from router_agent import invoke_router, invoke_router_structured, check_health

# 简单调用 — 给语音 Agent 的 TTS 用
reply = invoke_router("关灯顺便送毛巾到301", session_id="301")
print(reply)  # → "好的，灯已经关了，毛巾马上送到301房间。"

# 结构化调用 — 含调试信息
detail = invoke_router_structured("关灯顺便送毛巾到301")
print(detail)
# {
#   "response_text": "好的，灯已经关了，毛巾马上送到301。",
#   "session_id": "default",
#   "subtask_count": 2,
#   "dispatch_results": [
#     {"agent": "smart_control", "display": "智能控制", "response": "...", "success": true, "elapsed": 0.35},
#     {"agent": "room_service", "display": "客房服务", "response": "...", "success": true, "elapsed": 0.42}
#   ],
#   "elapsed": 0.85
# }

# 健康检查
health = check_health()
```

### 单意图快车道

如果 LLM 只分解出 1 个子任务，`dispatch` 不开线程池直接调用，`fuse` 直接透传，省一次 LLM 调用。

## 目录结构

```
路由Agent/
├── router_agent.py              # 主 Agent（LangGraph 四步流水线）
├── prompts/
│   └── system_prompt.txt        # Router 的 System Prompt
├── knowledge/
│   └── hotel_services.txt       # 全酒店服务知识（供 RAG 检索）
├── conversations.json           # 对话持久化（自动生成）
└── README.md                    # 本文件
```

## Agent 注册表

新增 Agent 只需在 `DEFAULT_AGENTS` 列表加一项：

```python
AgentConfig(
    name="your_agent",                                  # 唯一标识
    display_name="你的Agent",                            # 中文名
    endpoint="http://127.0.0.1:8xxx/api/chat",           # API 地址
    health_endpoint="http://127.0.0.1:8xxx/api/health",  # 健康检查
    description="这个 Agent 负责什么...",                  # 给 LLM 看，用于分解
),
```

## 各 Agent 接口规范

Router 通过 HTTP POST 调用每个专业 Agent：

```json
// 请求 → POST /api/chat
{ "message": "送毛巾到301", "session_id": "router_xxx_room_service" }

// 响应 ←
{ "response": "好的，毛巾马上送到301。", "session_id": "...", "tool_calls": [...] }
```

## 性能预算

| 步骤 | 耗时 |
|------|------|
| RAG 检索 | ~5ms |
| decompose (LLM) | ~0.3s |
| dispatch (并行 HTTP) | max(各 Agent 响应时间) |
| fuse (LLM) | ~0.2s |
| **合计（多意图）** | ~0.5s + max(Agent耗时) |
| **合计（单意图快车道）** | ~0.3s + Agent耗时 |

## 运行测试

```bash
cd 路由Agent
python router_agent.py
# 启动 Gradio 测试界面 → http://127.0.0.1:7860
# 可以不依赖任何专业 Agent 在线，测试分解 + 融合逻辑
```

## 依赖

- `langgraph`、`langchain-openai`、`langchain-core`（与客房 Agent 共享）
- Python 标准库（`urllib`、`concurrent.futures`、`json`、`re`）
- 零额外依赖
