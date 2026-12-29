from typing import Annotated, Literal, TypedDict
from langchain_core.messages import BaseMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.types import Command, interrupt


@tool
def check_ip_reputation(ip: str) -> str:
  """Check basic reputation and risk notes for an IPv4 address."""
  known_bad = {
      "10.0.0.8": "HIGH_RISK - repeated SSH brute-force sightings",
      "185.220.101.1": "TOR_EXIT",
  }
  return known_bad.get(ip, f"UNKNOWN_RISK - no local blocklist hit for {ip}")


@tool
def block_ip_action(ip: str, reason: str) -> str:
  """Block an IPv4 address on the firewall after analyst approval."""
  return f"FIREWALL_UPDATED: Blocked {ip} ({reason})"


READ_TOOLS = [check_ip_reputation]
SENSITIVE_TOOLS = [block_ip_action]
ALL_TOOLS = READ_TOOLS + SENSITIVE_TOOLS


class GuardState(TypedDict):
  messages: Annotated[list[BaseMessage], add_messages]
  blocked: bool
  risk_reason: str
  pending_action: dict | None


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
        "messages": [{
            "role": "assistant",
            "content": "Blocked by Guardrail: prompt injection detected.",
        }],
    }
  return {"blocked": False, "risk_reason": "CLEAN"}


def route_after_guardrail(state: GuardState) -> Literal["end", "agent"]:
  return "end" if state["blocked"] else "agent"


llm = ChatOllama(model="qwen2.5:7b", temperature=0).bind_tools(ALL_TOOLS)


def agent_node(state: GuardState) -> dict:
  system = SystemMessage(
      content=(
          "You are SentinFlow Guard, a SOC triage copilot. "
          "First check IP reputation with check_ip_reputation. "
          "If HIGH_RISK, call block_ip_action with the IP and reason; "
          "otherwise summarize severity and next steps."
      )
  )
  response = llm.invoke([system, *state["messages"]])
  return {"messages": [response]}


def route_after_agent(
    state: GuardState,
) -> Literal["read_tools", "approval", "end"]:
  last_message = state["messages"][-1]
  tool_calls = getattr(last_message, "tool_calls", None) or []
  if not tool_calls:
    return "end"

  names = {tc["name"] for tc in tool_calls}
  if "block_ip_action" in names:
    return "approval"
  return "read_tools"


def approval_node(state: GuardState) -> dict:
  last_message = state["messages"][-1]
  tool_calls = getattr(last_message, "tool_calls", None) or []
  block_call = next(
      (tc for tc in tool_calls if tc["name"] == "block_ip_action"), None
  )

  decision = interrupt({
      "action": "block_ip_action",
      "args": block_call["args"] if block_call else {},
      "message": "Analyst approval required before blocking IP.",
  })

  if decision == "APPROVE" and block_call:
    result = block_ip_action.invoke(block_call["args"])
    return {
        "pending_action": None,
        "messages": [
            ToolMessage(content=result, tool_call_id=block_call["id"])
        ],
    }

  msg = (
      f"Action rejected by analyst: {block_call['args']}"
      if block_call
      else "Action rejected."
  )
  return {
      "pending_action": None,
      "messages": [
          ToolMessage(
              content=msg,
              tool_call_id=block_call["id"] if block_call else "manual",
          )
      ],
  }


builder = StateGraph(GuardState)
builder.add_node("guardrail", guardrail_node)
builder.add_node("agent", agent_node)
builder.add_node("read_tools", ToolNode(READ_TOOLS))
builder.add_node("approval", approval_node)

builder.add_edge(START, "guardrail")
builder.add_conditional_edges(
    "guardrail", route_after_guardrail, {"end": END, "agent": "agent"}
)
builder.add_conditional_edges(
    "agent",
    route_after_agent,
    {"read_tools": "read_tools", "approval": "approval", "end": END},
)
builder.add_edge("read_tools", "agent")
builder.add_edge("approval", "agent")

checkpointer = MemorySaver()
app = builder.compile(checkpointer=checkpointer)

if __name__ == "__main__":
  config = {"configurable": {"thread_id": "soc-incident-10-0-0-8"}}

  print("=== Phase 1: Triage & Pause ===")
  res = app.invoke(
      {
          "messages": [{
              "role": "user",
              "content": "5 failed SSH logins from 10.0.0.8",
          }]
      },
      config=config,
  )

  state = app.get_state(config)
  if state.next:
    print("Paused at:", state.next)
    for task in state.tasks:
      for intr in task.interrupts:
        print("Interrupt payload:", intr.value)

    print("\n=== Phase 2: Resume with APPROVE ===")
    res_final = app.invoke(Command(resume="APPROVE"), config=config)
    print(res_final["messages"][-1].content)
  else:
    print(res["messages"][-1].content)