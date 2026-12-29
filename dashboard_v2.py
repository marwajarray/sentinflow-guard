"""
SentinFlow Guard — dashboard_v2.py (Étape 5 : console branchée sur la persistance)

Différences avec dashboard.py (v3) :
  - importe guard_agent_v4 (SqliteSaver + audit SQLite + guardrail renforcé)
  - l'état des thread_id SURVIT au redémarrage d'Uvicorn (plus de THREADS_REGISTRY en RAM)
  - endpoints d'audit : GET /api/audit (JSON) et GET /api/audit/export (CSV)
  - le champ "analyste" est enregistré avec chaque décision APPROVE / REJECT
  - UI claire : fond blanc, accents bleus

Installation & lancement (PowerShell) :
    pip install -U fastapi uvicorn
    uvicorn dashboard_v2:app --reload
    -> http://127.0.0.1:8000
"""

import csv
import datetime
import io
import uuid

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from langgraph.types import Command
from pydantic import BaseModel

from guard_agent_v5 import agent_app, read_audit, current_thread_id


# ---------------------------------------------------------------------------
# Modèles de requêtes
# ---------------------------------------------------------------------------
class TriageRequest(BaseModel):
    message: str
    thread_id: str = ""


class DecisionRequest(BaseModel):
    thread_id: str
    decision: str  # "APPROVE" ou "REJECT"
    analyst: str = "anonymous"


# ---------------------------------------------------------------------------
# Sérialisation de l'état (source de vérité = checkpointer SQLite, plus de RAM)
# ---------------------------------------------------------------------------
def serialize_state(thread_id: str) -> dict:
    config = {"configurable": {"thread_id": thread_id}}
    state = agent_app.get_state(config)
    values = state.values or {}

    interrupts = []
    for task in state.tasks or []:
        for intr in getattr(task, "interrupts", []) or []:
            interrupts.append(intr.value)

    messages = []
    for m in values.get("messages", []) or []:
        if isinstance(m, dict):
            role, content = m.get("role", "assistant"), m.get("content", "")
            tool_calls = m.get("tool_calls") or []
        else:
            role = getattr(m, "type", "assistant")
            content = getattr(m, "content", "")
            tool_calls = getattr(m, "tool_calls", None) or []
        messages.append({
            "role": role,
            "content": content,
            "tool_calls": [
                {"name": tc.get("name"), "args": tc.get("args")}
                for tc in tool_calls if isinstance(tc, dict)
            ],
        })

    paused_at = list(state.next or [])
    blocked = bool(values.get("blocked", False))
    risk_reason = values.get("risk_reason", "PENDING")

    status = "PAUSED_HITL" if paused_at else ("BLOCKED" if blocked else "READY")
    if not messages:
        status = "EMPTY"
    elif not paused_at and not blocked and messages[-1]["role"] in ("ai", "assistant"):
        status = "RESOLVED"

    return {
        "thread_id": thread_id,
        "updated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "status": status,
        "blocked": blocked,
        "risk_reason": risk_reason,
        "paused_at": paused_at,
        "interrupts": interrupts,
        "messages": messages,
    }


def list_threads() -> list[dict]:
    """Parcourt l'historique des threads persistés dans le checkpointer SQLite."""
    threads = []
    try:
        for state in agent_app.get_state_history(
            {"configurable": {"thread_id": "*"}}, limit=50
        ):
            values = state.values or {}
            if not values.get("messages"):
                continue
            last = values["messages"][-1]
            preview = getattr(last, "content", "") or ""
            if isinstance(preview, list):
                preview = " ".join(str(p) for p in preview)
            threads.append({
                "thread_id": (state.config or {}).get("configurable", {}).get("thread_id", "?"),
                "status": "PAUSED_HITL" if list(state.next or []) else "SAVED",
                "risk_reason": values.get("risk_reason", "PENDING"),
                "preview": preview[:80],
            })
    except Exception:
        pass
    # dédoublonnage par thread_id en gardant le plus récent
    seen, unique = set(), []
    for t in threads:
        if t["thread_id"] not in seen:
            seen.add(t["thread_id"])
            unique.append(t)
    return unique


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------
app = FastAPI(title="SentinFlow Guard Console v2")


@app.post("/api/triage")
def run_triage(req: TriageRequest):
    thread_id = (req.thread_id or "").strip() or f"soc-{uuid.uuid4().hex[:8]}"
    current_thread_id.thread_id = thread_id
    config = {"configurable": {"thread_id": thread_id}}
    agent_app.invoke(
        {"messages": [{"role": "user", "content": req.message}]},
        config=config,
    )
    result = serialize_state(thread_id)
    result["threads"] = list_threads()
    return result


@app.post("/api/decision")
def decide(req: DecisionRequest):
    current_thread_id.thread_id = req.thread_id
    config = {"configurable": {"thread_id": req.thread_id}}
    decision = "APPROVE" if req.decision.upper() == "APPROVE" else "REJECT"
    agent_app.invoke(
        Command(resume={"decision": decision, "analyst": req.analyst or "anonymous"}),
        config=config,
    )
    result = serialize_state(req.thread_id)
    result["threads"] = list_threads()
    return result


@app.get("/api/state/{thread_id}")
def get_state(thread_id: str):
    result = serialize_state(thread_id)
    result["threads"] = list_threads()
    return result


@app.get("/api/audit")
def audit_json(limit: int = 100):
    return JSONResponse({"entries": read_audit(limit=limit)})


@app.get("/api/audit/export")
def audit_export_csv():
    """Export CSV du journal d'audit (pour le rapport PFE / la soutenance)."""
    entries = read_audit(limit=10000)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(entries[0].keys()) if entries else
                            ["audit_id", "thread_id", "ts_utc", "event", "decision", "analyst", "target", "risk_reason"])
    writer.writeheader()
    writer.writerows(entries)
    buffer.seek(0)
    return StreamingResponse(
        iter([buffer.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=sentinflow_audit.csv"},
    )


# ---------------------------------------------------------------------------
# Console web — thème clair (fond blanc + accents bleus)
# ---------------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
def index():
    return """<!doctype html>
<html lang="fr">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>SentinFlow Guard — SOC Console v2</title>
  <style>
    :root{
      --bg:#ffffff; --panel:#ffffff; --panel2:#f4f7fc; --border:#dce4f2;
      --text:#1a2433; --muted:#64748f; --accent:#2563eb; --accent-soft:#eff4ff;
      --ok:#16a34a; --ok-soft:#ecfdf3; --err:#dc2626; --err-soft:#fef2f2;
      --warn:#d97706; --warn-soft:#fffbeb;
    }
    *{box-sizing:border-box}
    body{margin:0;font-family:Inter,system-ui,-apple-system,sans-serif;
      background:linear-gradient(180deg,#f8fafc 0%,#ffffff 220px);color:var(--text);min-height:100vh}
    .main{padding:24px 28px;display:flex;flex-direction:column;gap:16px;max-width:1100px;margin:auto}
    .topbar{display:flex;align-items:center;gap:12px}
    .dot{width:12px;height:12px;border-radius:50%;background:var(--ok);box-shadow:0 0 0 4px var(--ok-soft)}
    h1{font-size:19px;margin:0;letter-spacing:.2px}
    h1 span{color:var(--muted);font-size:12px;display:block;font-weight:500}
    .kpis{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}
    .kpi{background:var(--panel);border:1px solid var(--border);border-radius:12px;padding:14px 16px;
      box-shadow:0 1px 2px rgba(16,35,77,.05)}
    .kpi .label{font-size:11px;color:var(--muted);text-transform:uppercase;letter-spacing:.6px}
    .kpi .val{font-size:21px;font-weight:700;margin-top:6px;color:var(--accent)}
    .card{background:var(--panel);border:1px solid var(--border);border-radius:12px;padding:16px;
      display:flex;flex-direction:column;gap:10px;box-shadow:0 1px 2px rgba(16,35,77,.05)}
    .card b{font-size:14px}
    textarea,input{width:100%;background:var(--panel2);border:1px solid var(--border);border-radius:8px;
      padding:10px;color:var(--text);font-size:13px;font-family:inherit;outline:none}
    textarea:focus,input:focus{border-color:var(--accent);box-shadow:0 0 0 3px var(--accent-soft)}
    .btn{border:none;border-radius:8px;padding:10px 16px;font-weight:600;cursor:pointer;font-size:13px;
      color:#fff;background:var(--accent);transition:filter .15s}
    .btn:hover{filter:brightness(1.08)}
    .btn.approve{background:var(--ok);color:#fff}
    .btn.reject{background:var(--err);color:#fff}
    .btn.ghost{background:#fff;border:1px solid var(--border);color:var(--text)}
    .btn:disabled{opacity:.5;cursor:not-allowed}
    .row{display:flex;gap:8px;flex-wrap:wrap;align-items:center}
    pre{background:var(--panel2);border:1px solid var(--border);border-radius:8px;padding:12px;
      font-size:12px;overflow:auto;max-height:320px;white-space:pre-wrap}
    .msg{border-left:3px solid var(--accent);padding:8px 12px;font-size:13px;background:var(--panel2);border-radius:0 8px 8px 0}
    .msg.user{border-left-color:var(--warn)}
    .tag{font-size:10px;padding:2px 8px;border-radius:999px;background:var(--accent-soft);color:var(--accent);
      font-weight:700;text-transform:uppercase;letter-spacing:.4px;margin-right:6px}
    .badge{font-size:11px;padding:3px 10px;border-radius:999px;font-weight:700}
    .badge.ok{background:var(--ok-soft);color:var(--ok)}
    .badge.err{background:var(--err-soft);color:var(--err)}
    .badge.warn{background:var(--warn-soft);color:var(--warn)}
    table{width:100%;border-collapse:collapse;font-size:12px}
    th,td{text-align:left;padding:7px 8px;border-bottom:1px solid var(--border)}
    th{color:var(--muted);text-transform:uppercase;font-size:10px;letter-spacing:.5px}
    a{color:var(--accent);font-size:13px;text-decoration:none}
    a:hover{text-decoration:underline}
  </style>
</head>
<body>
<div class="main">
  <div class="topbar">
    <div class="dot"></div>
    <h1>SentinFlow Guard <span>console SOC — persistance SQLite + journal d'audit</span></h1>
  </div>

  <div class="kpis">
    <div class="kpi"><div class="label">Statut thread</div><div class="val" id="kStatus">—</div></div>
    <div class="kpi"><div class="label">Risk reason</div><div class="val" id="kRisk">—</div></div>
    <div class="kpi"><div class="label">Audit entries (BDD)</div><div class="val" id="kAudit">—</div></div>
  </div>

  <div class="card">
    <b>Nouveau triage</b>
    <input id="tid" placeholder="thread_id (vide = auto, ex: soc-a1b2c3d4)"/>
    <textarea id="msg" rows="3" placeholder="Ex: 5 failed SSH logins from 10.0.0.8"></textarea>
    <div class="row">
      <button class="btn" id="btnTriage" onclick="triage()">Lancer le triage</button>
      <button class="btn ghost" onclick="refreshState()">Rafraîchir l'état</button>
      <a href="/api/audit/export">⬇ Export audit CSV</a>
    </div>
  </div>

  <div class="card" id="hitlCard" style="display:none;border-color:var(--warn)">
    <b>⏸ Action sensible en attente de validation (Human-in-the-Loop)</b>
    <pre id="hitlPayload"></pre>
    <div class="row">
      <input id="analyst" placeholder="Nom de l'analyste" style="flex:1"/>
      <button class="btn approve" onclick="decide('APPROVE')">✔ APPROVE</button>
      <button class="btn reject" onclick="decide('REJECT')">✘ REJECT</button>
    </div>
  </div>

  <div class="card">
    <b>Conversation du thread</b>
    <div id="msgs" style="display:flex;flex-direction:column;gap:6px"></div>
    <pre id="rawState"></pre>
  </div>

  <div class="card">
    <b>Journal d'audit (persistant, SQLite)</b>
    <table><thead><tr><th>Horodatage</th><th>Event</th><th>Décision</th><th>Analyste</th><th>Cible</th><th>Audit ID</th></tr></thead>
    <tbody id="auditBody"></tbody></table>
  </div>
</div>

<script>
const $ = id => document.getElementById(id);
function esc(s){return String(s||'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));}
function badge(status){
  if(status==='PAUSED_HITL') return '<span class="badge warn">PAUSED_HITL</span>';
  if(status==='BLOCKED') return '<span class="badge err">BLOCKED</span>';
  if(status==='RESOLVED') return '<span class="badge ok">RESOLVED</span>';
  return '<span class="badge ok">'+esc(status||'—')+'</span>';
}
function setBusy(b){ $('btnTriage').disabled=b; }
function render(data){
  $('kStatus').innerHTML = badge(data.status);
  $('kRisk').textContent = data.risk_reason || '—';
  $('tid').value = data.thread_id || $('tid').value;
  const hitl = $('hitlCard');
  if (data.interrupts && data.interrupts.length){
    hitl.style.display='flex';
    $('hitlPayload').textContent = JSON.stringify(data.interrupts, null, 2);
  } else hitl.style.display='none';
  $('msgs').innerHTML = (data.messages||[]).map(m =>
    `<div class="msg ${m.role==='user'?'user':''}"><span class="tag">${esc(m.role)}</span>${esc(m.content)}</div>`
  ).join('') || '<div class="tag">Aucun message sur ce thread.</div>';
  $('rawState').textContent = JSON.stringify({thread_id:data.thread_id, blocked:data.blocked,
    risk_reason:data.risk_reason, paused_at:data.paused_at}, null, 2);
  loadAudit();
}
async function triage(){
  setBusy(true);
  try{
    const res = await fetch('/api/triage', {method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({message: $('msg').value, thread_id: $('tid').value})});
    render(await res.json());
  } finally { setBusy(false); }
}
async function decide(d){
  setBusy(true);
  try{
    const res = await fetch('/api/decision', {method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({thread_id: $('tid').value, decision: d, analyst: $('analyst').value || 'anonymous'})});
    render(await res.json());
  } finally { setBusy(false); }
}
async function refreshState(){
  const id = $('tid').value.trim();
  if(!id) return;
  const res = await fetch('/api/state/' + encodeURIComponent(id));
  render(await res.json());
}
async function loadAudit(){
  try{
    const res = await fetch('/api/audit?limit=20');
    const data = await res.json();
    const n = (data.entries||[]).length;
    $('kAudit').textContent = n ? n + ' (20 récents)' : '0';
    $('auditBody').innerHTML = (data.entries||[]).map(e =>
      `<tr><td>${esc(e.ts_utc)}</td><td>${esc(e.event)}</td>
       <td>${e.decision==='APPROVE'?'<span class="badge ok">APPROVE</span>':e.decision==='BLOCKED'||e.decision==='REJECT'?'<span class="badge err">'+esc(e.decision)+'</span>':esc(e.decision||'')}</td>
       <td>${esc(e.analyst||'')}</td><td>${esc(e.target||'')}</td><td>${esc(e.audit_id)}</td></tr>`
    ).join('');
  }catch(e){}
}
</script>
</body>
</html>"""
