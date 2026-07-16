"""
Router Agent — 多智能体路由调度中枢 (LangGraph 架构)
=====================================================
架构位置:
  用户在客房说话 → 语音Agent(STT) → Router Agent → 专业Agent们 → Router(fuse) → 语音Agent(TTS)

架构:
  LangGraph 线性流水线 — RAG → decompose → dispatch → fuse

核心能力:
  1. RAG 知识检索:        TF-IDF 检索全酒店服务知识
  2. 意图分解 (decompose): LLM 拆解多意图 → JSON 子任务列表
  3. 并行分发 (dispatch):  ThreadPool 同时调多个专业 Agent
  4. 回复融合 (fuse):      LLM 合并多回复为一段自然口语

设计原则:
  - 与 room_service_agent.py 同架构：System Prompt + RAG + State + LangGraph
  - 不依赖任何外部 Agent 代码，纯 HTTP 调用
  - Agent 注册表可扩展，组员新增 Agent 只需加一行配置
"""

# ============================================================
# import
# ============================================================
import os
import json
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.request import Request, urlopen
from urllib.error import URLError, HTTPError
from dataclasses import dataclass, field
from typing import Annotated, Optional
from typing_extensions import TypedDict

# --- LangGraph ---
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver

# --- LangChain ---
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_openai import ChatOpenAI

# ============================================================
# 日志配置
# ============================================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] Router - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("RouterAgent")


# ============================================================
# 数据模型
# ============================================================

@dataclass
class AgentConfig:
    """一个专业 Agent 的注册信息"""
    name: str                                    # 唯一标识: "room_service"
    display_name: str                            # 中文名: "客房服务"
    endpoint: str                                # API 地址
    health_endpoint: str                         # 健康检查（空字符串 = 跳过检查）
    description: str                             # 职责描述（给 LLM 看）
    response_field: str = "response"             # 响应里哪个字段是回复文本（有的用 "reply"）
    auth_header: str = ""                        # 鉴权 Header，如 "Bearer xxx"（空 = 无鉴权）


# ============================================================
# Agent 注册表 — 组员新增 Agent 在这里加
# ============================================================

DEFAULT_AGENTS: list[AgentConfig] = [
    AgentConfig(
        name="room_service",
        display_name="客房服务",
        endpoint="http://127.0.0.1:8000/api/chat",
        health_endpoint="http://127.0.0.1:8000/api/health",
        description="处理客房物品补给（毛巾、矿泉水、牙刷、拖鞋、被子、枕头）、清洁打扫、"
                    "报修维护（灯泡、空调、马桶、WiFi、电视）、洗衣服务（干洗、水洗、熨烫）、"
                    "叫醒服务、呼叫前台。",
    ),
    AgentConfig(
        name="food_order",
        display_name="餐饮点餐",
        endpoint="http://192.168.252.238:8011/api/chat",
        health_endpoint="http://192.168.252.238:8011/api/health",
        description="处理客人餐饮相关需求：点餐、送餐、菜单查询、推荐菜品、早餐、午餐、晚餐、"
                    "夜宵、饮料、酒水、咖啡、茶。",
    ),
    AgentConfig(
        name="smart_control",
        display_name="智能控制",
        endpoint="http://192.168.252.4:8100/api/device-control",
        health_endpoint="http://192.168.252.4:8100/api/device-control",
        description="控制客房设备：灯光（开灯、关灯、调亮度）、空调（开关、调温度、模式）、"
                    "窗帘（开、关）、电视（开关、换台、调音量）。",
        response_field="reply",
    ),
    AgentConfig(
        name="concierge",
        display_name="礼宾问询",
        endpoint="http://192.168.252.8:3009/engine/chat",
        health_endpoint="http://192.168.252.8:3009/engine/chat",
        description="回答酒店相关信息：设施位置和开放时间（泳池、健身房、餐厅、SPA）、"
                    "WiFi密码、周边推荐（景点、餐厅、购物）、交通（叫车、地铁、机场）、"
                    "入住退房时间、行李寄存。",
        auth_header="Bearer hotel-agent-2026",
        response_field="reply",
    ),
]


# ============================================================
# 第一部分：State — Router 的"草稿纸"
# ============================================================

class State(TypedDict):
    """Router 内部状态 — 3 个字段"""
    messages: Annotated[list, add_messages]   # 对话历史
    context: str                               # RAG 知识库文本
    room_id: str                               # 房间号（用于分解时补充上下文）


# ============================================================
# System Prompt 构造函数
# ============================================================

def build_system_prompt(rag_context: str = "", agent_registry_text: str = "") -> str:
    """加载缓存的 System Prompt，拼接 RAG 知识 + Agent 注册表"""
    parts = [_base_prompt]
    if rag_context:
        parts.append(f"\n\n【酒店服务知识库参考】\n{rag_context}")
    if agent_registry_text:
        parts.append(f"\n\n【当前可用 Agent】\n{agent_registry_text}")
    return "\n".join(parts)


# ============================================================
# 纯 Python RAG：TF-IDF 向量检索器（与 room_service_agent 共用同一实现）
# ============================================================

class SimpleRetriever:
    """
    TF-IDF 向量检索器，纯 Python 实现。
    流程：分词 → TF-IDF 向量化 → 余弦相似度匹配。
    不需要 Chroma、HuggingFace、numpy——只用标准库。
    """

    def __init__(self, knowledge_path: str):
        with open(knowledge_path, "r", encoding="utf-8") as f:
            text = f.read()
        self.chunks = [c.strip() for c in text.split("\n\n") if c.strip()]
        self.vocab, self.idf, self.chunk_vecs = self._build_index()

    def _tokenize(self, text: str) -> list:
        """中文分词：按非中文字符切割，保留长度>=1的词"""
        words = re.split(r"[^一-鿿a-zA-Z0-9]+", text)
        return [w.lower() for w in words if len(w) >= 1]

    def _build_index(self):
        """构建倒排索引：词表 + IDF + 每条文档的 TF-IDF 向量"""
        doc_count = len(self.chunks)
        df = {}
        doc_words = []

        for chunk in self.chunks:
            words = self._tokenize(chunk)
            doc_words.append(words)
            for w in set(words):
                df[w] = df.get(w, 0) + 1

        vocab = sorted(df.keys())

        import math
        idf = {w: math.log((doc_count + 1) / (df[w] + 1)) + 1 for w in vocab}

        vecs = []
        for words in doc_words:
            tf = {}
            for w in words:
                tf[w] = tf.get(w, 0) + 1
            vec = {w: (tf[w] / len(words)) * idf[w] for w in tf}
            vecs.append(vec)

        return vocab, idf, vecs

    def _query_vec(self, query: str) -> dict:
        """查询文本 → TF-IDF 向量"""
        words = self._tokenize(query)
        if not words:
            return {}
        tf = {}
        for w in words:
            if w in self.idf:
                tf[w] = tf.get(w, 0) + 1
        return {w: (tf[w] / len(words)) * self.idf[w] for w in tf}

    def _cosine(self, a: dict, b: dict) -> float:
        """两个稀疏向量的余弦相似度"""
        if not a or not b:
            return 0.0
        dot = sum(a.get(k, 0) * b.get(k, 0) for k in set(a) & set(b))
        norm_a = sum(v ** 2 for v in a.values()) ** 0.5
        norm_b = sum(v ** 2 for v in b.values()) ** 0.5
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)

    def invoke(self, query: str) -> list:
        """搜索：查询向量 × 每条文档向量 → 余弦相似度 → 返回最高分文档"""
        qv = self._query_vec(query)

        if not qv:
            top = self.chunks[0] if self.chunks else ""
        else:
            best_score, best_chunk = -1, self.chunks[0]
            for i, dv in enumerate(self.chunk_vecs):
                s = self._cosine(qv, dv)
                if s > best_score:
                    best_score, best_chunk = s, self.chunks[i]
            top = best_chunk if best_score > 0 else self.chunks[0]

        Doc = type('Doc', (), {})
        doc = Doc()
        doc.page_content = top
        return [doc]


def get_rag_retriever():
    """初始化纯 Python TF-IDF 检索器"""
    knowledge_path = os.path.join(os.path.dirname(__file__), "knowledge", "hotel_services.txt")
    return SimpleRetriever(knowledge_path)


# ============================================================
# 第二部分：配置 & LLM 初始化
# ============================================================

VLLM_BASE_URL = "http://192.168.253.95:8013/v1"
VLLM_MODEL = "qwen35-4b"

# 缓存 System Prompt，启动时读一次
_base_prompt = ""
_prompt_path = os.path.join(os.path.dirname(__file__), "prompts", "system_prompt.txt")
if os.path.exists(_prompt_path):
    with open(_prompt_path, "r", encoding="utf-8") as _f:
        _base_prompt = _f.read()

# --- LLM 实例（分解 + 融合共用，不需要工具绑定） ---
llm = ChatOpenAI(
    model=VLLM_MODEL,
    temperature=0.3,
    max_tokens=512,
    top_p=0.85,
    api_key="vllm",
    base_url=VLLM_BASE_URL,
    model_kwargs={"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}},
)

# --- 初始化 RAG 检索器 ---
retriever = get_rag_retriever()

logger.info("Router LLM 已初始化: %s (vLLM 服务器)", VLLM_MODEL)


# ============================================================
# 第三部分：图节点 — 四步流水线
# ============================================================

# --- 节点 1：RAG 知识检索 ---
def rag_node(state: State) -> dict:
    """
    拿客人的消息去全酒店服务知识库搜索最相关知识。
    内部流程: 客人消息 → TF-IDF 向量 → 余弦相似度 → 最匹配段落 → 写入 context
    """
    last_message = state["messages"][-1].content
    docs = retriever.invoke(last_message)
    context_str = "\n".join([d.page_content for d in docs])
    logger.info("RAG 检索完成，上下文长度: %d 字符", len(context_str))
    return {"context": context_str}


# --- 节点 2：意图分解 ---
def decompose_node(state: State) -> dict:
    """
    LLM 分析客人输入，拆解为子任务 JSON。

    输入: 客人说"关灯顺便送毛巾到301"
    输出: AIMessage 内含 JSON [{"target_agent":"smart_control","task":"关灯"},
                                 {"target_agent":"room_service","task":"送毛巾到301"}]
    """
    # 构建 Agent 注册表文本
    registry_lines = []
    for a in DEFAULT_AGENTS:
        registry_lines.append(f"- {a.name} ({a.display_name}): {a.description}")
    registry_text = "\n".join(registry_lines)

    # 构造 System Prompt
    sys_prompt = build_system_prompt(state.get("context", ""), registry_text)

    # 构造消息列表（只保留最近消息 + 分解指令）
    MAX_HISTORY = 10
    history = state["messages"][-MAX_HISTORY:] if len(state["messages"]) > MAX_HISTORY else state["messages"]
    room_id = state.get("room_id", "")
    room_hint = f"当前房间号: {room_id}。" if room_id else "客人未提供房间号。"
    decompose_instruction = HumanMessage(content=(
        f"{room_hint}请分析上面客人的话，拆解为子任务 JSON 数组。"
        "每个子任务包含 target_agent 和 task 两个字段。"
        "如果一个意图不属于任何 Agent，分配给 concierge。"
        "只输出 JSON 数组，不要任何额外文字。"
    ))
    messages = [SystemMessage(content=sys_prompt)] + history + [decompose_instruction]

    # ★ 调 LLM
    t0 = time.time()
    response = llm.invoke(messages)
    elapsed = time.time() - t0

    raw = (response.content or "").strip()
    logger.info("分解完成 (%.2fs): %s", elapsed, raw[:120])

    return {"messages": [response]}


# --- 节点 3：并行分发 ---
def dispatch_node(state: State) -> dict:
    """
    从 decompose 的输出中提取 JSON 子任务，并行 HTTP 调用各专业 Agent。

    这是整个 Router 唯一"干活"的节点——真正发出网络请求。
    """
    # 取最后一条 AI 消息中的 JSON 子任务
    subtasks_raw = []
    for msg in reversed(state["messages"]):
        if isinstance(msg, AIMessage) and msg.content:
            subtasks_raw = _extract_json_array(msg.content)
            if subtasks_raw:
                break

    if not subtasks_raw:
        logger.warning("未找到有效的子任务 JSON，将全文路由到礼宾")
        # Fallback: 取用户原始输入发给礼宾
        user_msg = ""
        for msg in state["messages"]:
            if isinstance(msg, HumanMessage):
                user_msg = msg.content
        subtasks_raw = [{"target_agent": "concierge", "task": user_msg}]

    # 校验 agent_name
    valid_agents = {a.name for a in DEFAULT_AGENTS}
    subtasks = []
    for i, item in enumerate(subtasks_raw):
        agent_name = item.get("target_agent", "").strip()
        task = item.get("task", "").strip()
        if agent_name not in valid_agents:
            logger.warning("未知 Agent '%s'，fallback 到 concierge", agent_name)
            agent_name = "concierge"
        if task:
            subtasks.append({"agent": agent_name, "task": task, "idx": i})

    if not subtasks:
        # 最后的 fallback
        user_msg = ""
        for msg in state["messages"]:
            if isinstance(msg, HumanMessage):
                user_msg = msg.content
        subtasks = [{"agent": "concierge", "task": user_msg, "idx": 0}]

    logger.info("准备分发 %d 个子任务: %s", len(subtasks),
                [(s["agent"], s["task"][:40]) for s in subtasks])

    # --- 并行 HTTP 调用 ---
    session_id = f"router_{int(time.time())}"
    agent_map = {a.name: a for a in DEFAULT_AGENTS}
    results: list[Optional[dict]] = [None] * len(subtasks)

    if len(subtasks) == 1:
        # 单任务快车道：不开线程池
        results[0] = _call_one_agent(subtasks[0], session_id, agent_map)
    else:
        with ThreadPoolExecutor(max_workers=min(len(subtasks), 8)) as pool:
            futures = {}
            for st in subtasks:
                future = pool.submit(_call_one_agent, st, session_id, agent_map)
                futures[future] = st["idx"]
            for future in as_completed(futures):
                idx = futures[future]
                try:
                    results[idx] = future.result()
                except Exception as e:
                    results[idx] = {
                        "agent": subtasks[idx]["agent"],
                        "task": subtasks[idx]["task"],
                        "response": f"调用失败: {e}",
                        "success": False,
                        "error": str(e),
                    }

    results = [r for r in results if r is not None]

    # 将分发结果打包为 HumanMessage，传给 fuse 节点
    results_text = json.dumps(results, ensure_ascii=False, indent=2)
    dispatch_msg = HumanMessage(content=f"【各Agent返回结果】\n{results_text}")

    logger.info("分发完成: %d/%d 成功",
                sum(1 for r in results if r.get("success")), len(results))

    return {"messages": [dispatch_msg]}


def _call_one_agent(subtask: dict, session_id: str, agent_map: dict) -> dict:
    """HTTP 调用单个专业 Agent"""
    agent_name = subtask["agent"]
    task = subtask["task"]
    agent_config = agent_map.get(agent_name)

    if not agent_config:
        return {"agent": agent_name, "task": task, "response": "", "success": False,
                "error": f"Unknown agent: {agent_name}"}

    payload = json.dumps({
        "message": task,
        "session_id": f"{session_id}_{agent_name}",
    }, ensure_ascii=False).encode("utf-8")

    headers = {"Content-Type": "application/json; charset=utf-8"}
    if agent_config.auth_header:
        headers["Authorization"] = agent_config.auth_header

    req = Request(
        agent_config.endpoint,
        data=payload,
        headers=headers,
        method="POST",
    )

    t0 = time.time()
    try:
        with urlopen(req, timeout=15) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            elapsed = time.time() - t0
            reply = body.get(agent_config.response_field, "")
            tools = body.get("tool_calls", [])
            logger.info("← %s 回复 (%.2fs): %s", agent_name, elapsed, reply[:60])
            return {
                "agent": agent_name,
                "display": agent_config.display_name,
                "task": task,
                "response": reply,
                "tool_calls": tools,
                "success": True,
                "elapsed": round(elapsed, 3),
            }
    except HTTPError as e:
        elapsed = time.time() - t0
        logger.error("← %s HTTP %d (%.2fs)", agent_name, e.code, elapsed)
        return {"agent": agent_name, "display": agent_config.display_name, "task": task,
                "response": f"{agent_config.display_name}暂时无法响应。", "success": False,
                "error": f"HTTP {e.code}", "elapsed": round(elapsed, 3)}
    except URLError as e:
        elapsed = time.time() - t0
        logger.error("← %s 连接失败 (%.2fs): %s", agent_name, elapsed, e.reason)
        return {"agent": agent_name, "display": agent_config.display_name, "task": task,
                "response": f"{agent_config.display_name}暂时无法响应。", "success": False,
                "error": str(e.reason), "elapsed": round(elapsed, 3)}
    except Exception as e:
        elapsed = time.time() - t0
        logger.error("← %s 异常 (%.2fs): %s", agent_name, elapsed, str(e))
        return {"agent": agent_name, "display": agent_config.display_name, "task": task,
                "response": f"{agent_config.display_name}暂时无法响应。", "success": False,
                "error": str(e), "elapsed": round(elapsed, 3)}


def _extract_json_array(text: str) -> list:
    """从 LLM 输出中提取 JSON 数组（处理 ```json ... ``` 包裹和 think 标签）"""
    # 去 think 标签
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    text = text.strip()

    # 尝试直接解析
    try:
        result = json.loads(text)
        if isinstance(result, list):
            return result
        if isinstance(result, dict):
            return [result]
    except json.JSONDecodeError:
        pass

    # 尝试匹配 ```json ... ``` 包裹
    match = re.search(r'```(?:json)?\s*([\s\S]*?)\s*```', text)
    if match:
        try:
            result = json.loads(match.group(1))
            if isinstance(result, list):
                return result
            if isinstance(result, dict):
                return [result]
        except json.JSONDecodeError:
            pass

    # 尝试匹配 [...] 数组
    match = re.search(r'\[[\s\S]*\]', text)
    if match:
        try:
            result = json.loads(match.group(0))
            if isinstance(result, list):
                return result
        except json.JSONDecodeError:
            pass

    logger.warning("无法从 LLM 输出中提取 JSON: %s", text[:200])
    return []


# --- 节点 4：回复融合 ---
def fuse_node(state: State) -> dict:
    """
    LLM 把各 Agent 的返回结果融合成一段自然的管家回复。

    输入: dispatch_node 写入的 HumanMessage（含各 Agent 返回结果）
    输出: AIMessage（融合后的一段话，给语音 Agent 做 TTS）
    """
    sys_prompt = build_system_prompt(state.get("context", ""))

    # 取最近消息：用户原始输入 + 分发结果
    MAX_HISTORY = 10
    history = state["messages"][-MAX_HISTORY:] if len(state["messages"]) > MAX_HISTORY else state["messages"]
    fuse_instruction = HumanMessage(content=(
        "请把上面各Agent的返回结果融合成一段自然的话。\n"
        "规则：\n"
        "1. 串成一段话，不要分条列举，不要用编号、括号、Markdown\n"
        "2. 简短、口语化，适合语音播报\n"
        "3. 如果某个Agent回复说这不归它管，忽略那一条\n"
        "4. 保持各回复的原始信息不丢失\n"
        "5. 像真正的管家在说话，有温度"
    ))
    messages = [SystemMessage(content=sys_prompt)] + history + [fuse_instruction]

    t0 = time.time()
    response = llm.invoke(messages)
    elapsed = time.time() - t0

    fused = _strip_thinking(response.content or "")
    logger.info("融合完成 (%.2fs): %s", elapsed, fused[:80])

    return {"messages": [AIMessage(content=fused)]}


def _strip_thinking(text: str) -> str:
    """过滤 Qwen3 思考模式：去掉 </think> 之前的所有内容"""
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    return text.strip()


# ============================================================
# 第四部分：搭图 — 四步线性流水线
# ============================================================

def build_graph():
    """
    用 LangGraph 搭有向图。

    图的流转:
        START → RAG → decompose → dispatch → fuse → END
    """
    graph_builder = StateGraph(State)

    graph_builder.add_node("rag_retrieve", rag_node)
    graph_builder.add_node("decompose", decompose_node)
    graph_builder.add_node("dispatch", dispatch_node)
    graph_builder.add_node("fuse", fuse_node)

    # 线性连接：一步接一步，没有条件分支
    graph_builder.add_edge(START, "rag_retrieve")
    graph_builder.add_edge("rag_retrieve", "decompose")
    graph_builder.add_edge("decompose", "dispatch")
    graph_builder.add_edge("dispatch", "fuse")
    graph_builder.add_edge("fuse", END)

    return graph_builder


# --- 编译图 + 绑定记忆 ---
MEMORY_FILE = os.path.join(os.path.dirname(__file__), "conversations.json")
router_memory = MemorySaver()
router_graph = build_graph().compile(checkpointer=router_memory)


# ============================================================
# JSON 文件持久化
# ============================================================
def _load_sessions():
    """从 JSON 文件恢复历史对话到 MemorySaver"""
    if not os.path.exists(MEMORY_FILE):
        return
    try:
        with open(MEMORY_FILE, "r", encoding="utf-8") as f:
            saved = json.load(f)
        for thread_id, messages in saved.items():
            config = {"configurable": {"thread_id": thread_id}}
            try:
                router_graph.update_state(config, {"messages": [
                    HumanMessage(content=m["content"]) if m["role"] == "user" else
                    AIMessage(content=m["content"])
                    for m in messages
                ]})
            except Exception:
                pass
        logger.info("已从文件恢复 %d 个会话", len(saved))
    except Exception as e:
        logger.warning("会话恢复失败: %s", str(e))


def _save_sessions():
    """把当前活跃会话写入 JSON 文件"""
    try:
        snapshots = {}
        for thread_id in _active_sessions:
            config = {"configurable": {"thread_id": thread_id}}
            try:
                state = router_graph.get_state(config)
                if state.values:
                    msgs = state.values.get("messages", [])
                    snapshots[thread_id] = [
                        {"role": "user" if isinstance(m, HumanMessage) else "assistant",
                         "content": m.content}
                        for m in msgs if hasattr(m, "content") and m.content
                    ]
            except Exception:
                pass
        if snapshots:
            with open(MEMORY_FILE, "w", encoding="utf-8") as f:
                json.dump(snapshots, f, ensure_ascii=False, indent=2)
    except Exception as e:
        logger.warning("会话保存失败: %s", str(e))


_active_sessions = set()
_load_sessions()

logger.info("Router 图编译完成 (RAG → decompose → dispatch → fuse)")


# ============================================================
# 第五部分：对外接口
# ============================================================

def invoke_router_structured(message: str, session_id: str = "default", room_id: str = "") -> dict:
    """
    结构化调用接口。返回 {response_text, session_id, subtasks, dispatch_results, elapsed}。
    """
    config = {"configurable": {"thread_id": session_id}}
    t_start = time.time()

    try:
        result = router_graph.invoke(
            {"messages": [HumanMessage(content=message)], "room_id": room_id},
            config=config,
        )

        # 取最后一条 AI 消息作为最终回复
        final_reply = ""
        for msg in reversed(result["messages"]):
            if isinstance(msg, AIMessage) and msg.content:
                final_reply = _strip_thinking(msg.content)
                break

        # 提取分发结果
        dispatch_results = []
        for msg in result["messages"]:
            if isinstance(msg, HumanMessage) and "各Agent返回结果" in (msg.content or ""):
                try:
                    json_str = msg.content.split("各Agent返回结果】\n", 1)[-1]
                    dispatch_results = json.loads(json_str)
                except Exception:
                    pass

        # 提取子任务数
        subtask_count = len(dispatch_results)

        _active_sessions.add(session_id)
        _save_sessions()

        elapsed = time.time() - t_start
        logger.info("会话[%s] 完成 (%.2fs): %d 子任务 → %s",
                    session_id, elapsed, subtask_count, final_reply[:60])

        return {
            "response_text": final_reply,
            "session_id": session_id,
            "subtask_count": subtask_count,
            "dispatch_results": dispatch_results,
            "elapsed": round(elapsed, 3),
        }

    except Exception as e:
        logger.error("会话[%s] 异常: %s", session_id, str(e), exc_info=True)
        return {
            "response_text": "非常抱歉，系统暂时遇到了一些问题。请致电前台（电话：0000），我们的工作人员会立即为您处理。",
            "session_id": session_id,
            "subtask_count": 0,
            "dispatch_results": [],
            "elapsed": 0,
        }


def invoke_router(message: str, session_id: str = "default", room_id: str = "") -> str:
    """最简调用接口，返回纯文本回复。"""
    return invoke_router_structured(message, session_id, room_id)["response_text"]


def clear_session(session_id: str) -> bool:
    """清除指定会话，从内存和 JSON 文件同时删除。"""
    _active_sessions.discard(session_id)
    _save_sessions()
    logger.info("会话[%s] 已清除", session_id)
    return True


def check_health() -> dict:
    """检查所有注册 Agent 的健康状态"""
    status = {}
    for a in DEFAULT_AGENTS:
        try:
            req = Request(a.health_endpoint, method="GET")
            with urlopen(req, timeout=5) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                status[a.name] = {
                    "display": a.display_name,
                    "online": body.get("status") == "ok",
                    "model": body.get("model", "?"),
                }
        except Exception as e:
            status[a.name] = {
                "display": a.display_name,
                "online": False,
                "error": str(e),
            }
    return status


# ============================================================
# 第六部分：Gradio 本地测试界面
# ============================================================

if __name__ == "__main__":
    import gradio as gr

    def chat_interface(user_message, history):
        """Gradio 回调函数"""
        return invoke_router(user_message, session_id="gradio_router")

    with gr.Blocks(title="Router Agent — 多智能体调度中枢") as demo:
        gr.Markdown("## 🧭 Router Agent — 多智能体调度中枢")
        gr.Markdown("输入多意图请求测试路由分解与融合，如：*关灯顺便送毛巾到301*")

        chatbot = gr.Chatbot(height=520)
        msg = gr.Textbox(placeholder="输入多意图请求...", show_label=False)

        def respond(message, history):
            structured = invoke_router_structured(message, session_id="gradio_router")
            history.append({"role": "user", "content": message})

            # 显示分解信息
            if structured["subtask_count"] > 1:
                subtasks_desc = " → ".join([
                    f"[{r.get('display', r.get('agent', '?'))}] {r.get('task', '')[:20]}"
                    for r in structured["dispatch_results"]
                ])
                reply = f"🔀 分解为 {structured['subtask_count']} 个子任务:\n{subtasks_desc}\n\n💬 {structured['response_text']}"
            else:
                reply = structured["response_text"]

            history.append({"role": "assistant", "content": reply})
            return "", history

        msg.submit(respond, inputs=[msg, chatbot], outputs=[msg, chatbot])

        gr.Examples(
            examples=[
                "关灯顺便送毛巾到301",
                "帮我打扫房间然后看看泳池几点关门",
                "空调太冷了调高一点，再帮我叫份早餐",
                "送两瓶水到8012",
                "帮我开窗帘然后问下WiFi密码是多少",
            ],
            inputs=msg,
        )

    print("\n" + "=" * 60)
    print("🧭 Router Agent — 自检")
    print("=" * 60)
    health = check_health()
    for name, h in health.items():
        icon = "✅" if h["online"] else "❌"
        extra = f"({h.get('model', h.get('error', '?'))})"
        print(f"  {icon} {h['display']} ({name}) {extra}")
    print("=" * 60)
    print("Gradio 测试界面 → http://127.0.0.1:7860")
    print("=" * 60)

    demo.launch(inbrowser=False, share=False)
