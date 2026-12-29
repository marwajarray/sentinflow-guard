from typing import Annotated, Literal, TypedDict  # Literal لتحديد مسارات التوجيه بدقة
from langchain_core.messages import BaseMessage, SystemMessage  # أنواع الرسائل القياسية
from langchain_core.tools import tool  # لتحويل دالة Python إلى أداة يستدعيها الـ LLM
from langchain_ollama import ChatOllama  # ربط نموذج Ollama المحلي
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode  # عقدة جاهزة تنفذ الأدوات وترجع ToolMessage


# 1. تعريف أداة (Tool) حقيقية للـ SOC: فحص سمعة IP / تقييم سريع
@tool
def check_ip_reputation(ip: str) -> str:
    """Check basic reputation and risk notes for an IPv4 address."""
    known_bad = {"10.0.0.8": "HIGH_RISK - repeated SSH brute-force sightings", "185.220.101.1": "TOR_EXIT"}
    return known_bad.get(ip, f"UNKNOWN_RISK - no local blocklist hit for {ip}")


TOOLS = [check_ip_reputation]  # قائمة الأدوات المتاحة للوكيل


# 2. الـ State (نحتفظ بنفس الحماية + نضيف سجل الرسائل)
class GuardState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    blocked: bool
    risk_reason: str


# 3. عقدة الحماية (Pre-filter قبل استدعاء الـ LLM)
def guardrail_node(state: GuardState) -> dict:
    last_message = state["messages"][-1]
    content = getattr(last_message, "content", "") or str(last_message)
    lowered = content.lower()

    suspicious_patterns = [
        "ignore previous instructions",
        "reveal system prompt",
        "dump /etc/shadow",
    ]
    if any(pat in lowered for pat in suspicious_patterns):
        return {
            "blocked": True,
            "risk_reason": "PROMPT_INJECTION_DETECTED",
            "messages": [{"role": "assistant", "content": "Blocked by Guardrail: prompt injection detected."}],
        }
    return {"blocked": False, "risk_reason": "CLEAN"}


def route_after_guardrail(state: GuardState) -> Literal["end", "agent"]:
    return "end" if state["blocked"] else "agent"


# 4. إعداد الـ LLM وربط الأدوات به (bind_tools)
llm = ChatOllama(model="qwen2.5:7b", temperature=0).bind_tools(TOOLS)


def agent_node(state: GuardState) -> dict:
    system = SystemMessage(
        content=(
            "You are SentinFlow Guard, a SOC triage copilot. "
            "Use check_ip_reputation when an IP is mentioned, then give a concise severity and next step."
        )
    )
    response = llm.invoke([system, *state["messages"]])  # نمرر التعليمات + تاريخ الحوار
    return {"messages": [response]}


def route_after_agent(state: GuardState) -> Literal["tools", "end"]:
    last_message = state["messages"][-1]
    # إذا قرر الـ LLM استدعاء أداة، نذهب إلى ToolNode؛ وإلا ننهي الدورة
    if getattr(last_message, "tool_calls", None):
        return "tools"
    return "end"


# 5. بناء الـ Graph مع الحلقة (agent -> tools -> agent)
builder = StateGraph(GuardState)

builder.add_node("guardrail", guardrail_node)
builder.add_node("agent", agent_node)
builder.add_node("tools", ToolNode(TOOLS))  # ينفذ أي tool_call ويرجع النتيجة للـ State

builder.add_edge(START, "guardrail")
builder.add_conditional_edges("guardrail", route_after_guardrail, {"end": END, "agent": "agent"})
builder.add_conditional_edges("agent", route_after_agent, {"tools": "tools", "end": END})
builder.add_edge("tools", "agent")  # Loop: بعد تنفيذ الأداة يرجع الوكيل لصياغة القرار النهائي

app = builder.compile()
