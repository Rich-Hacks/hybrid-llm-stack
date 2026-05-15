#!/usr/bin/env python3
"""
Hybrid LLM Chat Server v2
- Local Ollama first, Claude API fallback
- Brave + DuckDuckGo web search tools
- Persistent chat history with sidebar
"""
import os, json, urllib.request, urllib.error, urllib.parse, traceback, uuid, time
from http.server import HTTPServer, BaseHTTPRequestHandler

OLLAMA_ENDPOINT   = os.environ.get("OLLAMA_ENDPOINT",   "http://localhost:11434")
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
BRAVE_API_KEY     = os.environ.get("BRAVE_API_KEY",     "")
CLAUDE_MODEL      = "claude-sonnet-4-6"
OLLAMA_TIMEOUT    = int(os.environ.get("OLLAMA_TIMEOUT", "600"))
PORT              = int(os.environ.get("PORT", "8765"))
MAX_TOOL_ROUNDS   = 4
DEFAULT_MODEL     = "richard-fast:latest"

CHAT_DIR = os.path.expanduser("~/hybrid-llm/chats")
os.makedirs(CHAT_DIR, exist_ok=True)

try:
    from ddgs import DDGS
    DDG_AVAILABLE = True
except ImportError:
    DDG_AVAILABLE = False

# Chat persistence

def save_chat(chat_id, messages, title=None):
    path = os.path.join(CHAT_DIR, f"{chat_id}.json")
    existing = {}
    if os.path.exists(path):
        try: existing = json.load(open(path))
        except: pass
    data = {
        "id": chat_id,
        "title": title or existing.get("title") or (messages[0]["content"][:60] if messages else "New chat"),
        "updated": int(time.time()),
        "messages": messages
    }
    json.dump(data, open(path, "w"), ensure_ascii=False, indent=2)

def list_chats():
    chats = []
    for f in os.listdir(CHAT_DIR):
        if f.endswith(".json"):
            try:
                d = json.load(open(os.path.join(CHAT_DIR, f)))
                chats.append({"id": d["id"], "title": d.get("title","Untitled"), "updated": d.get("updated",0)})
            except: pass
    return sorted(chats, key=lambda x: x["updated"], reverse=True)

def load_chat(chat_id):
    path = os.path.join(CHAT_DIR, f"{chat_id}.json")
    if os.path.exists(path):
        return json.load(open(path))
    return None

def delete_chat(chat_id):
    path = os.path.join(CHAT_DIR, f"{chat_id}.json")
    if os.path.exists(path):
        os.remove(path)
        return True
    return False

# Search

def search_brave(query, count=5):
    """Use Brave LLM Context API - pre-extracted page content optimised for LLM grounding."""
    if not BRAVE_API_KEY:
        return [{"error": "BRAVE_API_KEY not set"}]
    try:
        params = {
            "q": query,
            "count": count,
            "maximum_number_of_urls": count,
            "maximum_number_of_tokens": 4096,
            "context_threshold_mode": "balanced",
        }
        url = "https://api.search.brave.com/res/v1/llm/context?" + urllib.parse.urlencode(params)
        req = urllib.request.Request(url, headers={
            "Accept": "application/json",
            "Accept-Encoding": "gzip",
            "X-Subscription-Token": BRAVE_API_KEY,
        })
        with urllib.request.urlopen(req, timeout=15) as r:
            raw = r.read()
            try:
                import gzip; raw = gzip.decompress(raw)
            except Exception:
                pass
            data = json.loads(raw)

        results = []
        generic = data.get("grounding", {}).get("generic", [])
        sources = data.get("sources", {})

        for item in generic[:count]:
            url_key = item.get("url", "")
            snippets = item.get("snippets", [])
            # Combine multi-chunk content into single snippet field for LLM consumption
            content = "\n\n".join(s if isinstance(s, str) else json.dumps(s) for s in snippets)
            source_meta = sources.get(url_key, {})
            age = source_meta.get("age")
            age_str = age[0] if isinstance(age, list) and age else ""
            results.append({
                "title": item.get("title", ""),
                "url": url_key,
                "snippet": content[:8000],  # cap to keep context manageable
                "age": age_str,
            })

        # Handle POI/map results if present (local queries)
        poi = data.get("grounding", {}).get("poi")
        if poi:
            results.insert(0, {
                "title": poi.get("name", ""),
                "url": poi.get("url", ""),
                "snippet": "\n\n".join(poi.get("snippets", [])),
                "age": "",
            })

        return results if results else [{"error": "No relevant content found"}]
    except urllib.error.HTTPError as e:
        return [{"error": f"Brave LLM Context HTTP {e.code}: {e.reason}"}]
    except Exception as e:
        return [{"error": f"Brave LLM Context failed: {e}"}]


def search_ddg(query, count=5):
    if not DDG_AVAILABLE:
        return [{"error":"duckduckgo-search not installed"}]
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=count))
        return [{"title":x.get("title",""),"url":x.get("href",""),"snippet":x.get("body","")} for x in results]
    except Exception as e:
        return [{"error":f"DDG failed: {e}"}]

def run_tool(name, args):
    query = args.get("query","") if isinstance(args, dict) else ""
    if not query: return [{"error":"No query"}]
    print(f"  Tool: {name}({query!r})", flush=True)
    if name == "search_brave":   results = search_brave(query)
    elif name == "search_ddg":   results = search_ddg(query)
    else: return [{"error":f"Unknown tool: {name}"}]
    # Estimate token count (rough: 1 token = 4 chars)
    total_chars = sum(len(str(r.get("snippet",""))) + len(str(r.get("title",""))) for r in results if isinstance(r, dict))
    approx_tokens = total_chars // 4
    n_results = len([r for r in results if isinstance(r, dict) and "error" not in r])
    print(f"  -> {n_results} results, ~{approx_tokens} tokens ({total_chars} chars)", flush=True)
    return results

def build_tools():
    tools = []
    if BRAVE_API_KEY:
        tools.append({"type":"function","function":{
            "name":"search_brave",
            "description":"Search the web using Brave LLM Context (returns pre-extracted page content optimised for grounding). Use for cybersecurity, technical research, NIS2, ISO 27001, Zero Trust topics. Each result contains substantial extracted text - read it carefully and cite specific facts.",
            "parameters":{"type":"object","properties":{"query":{"type":"string"}},"required":["query"]}}})
    if DDG_AVAILABLE:
        tools.append({"type":"function","function":{
            "name":"search_ddg",
            "description":"Search using DuckDuckGo. Use for general questions, news, current events, sport, weather.",
            "parameters":{"type":"object","properties":{"query":{"type":"string"}},"required":["query"]}}})
    return tools

# Ollama

def ollama_raw(model, messages, tools=None):
    body = {"model":model,"messages":messages,"stream":False}
    if tools: body["tools"] = tools
    payload = json.dumps(body).encode()
    req = urllib.request.Request(f"{OLLAMA_ENDPOINT}/api/chat", data=payload, headers={"Content-Type":"application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=OLLAMA_TIMEOUT) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        if e.code == 400 and tools:
            print(f"  Model rejected tools (HTTP 400), retrying without", flush=True)
            body.pop("tools", None)
            req2 = urllib.request.Request(f"{OLLAMA_ENDPOINT}/api/chat", data=json.dumps(body).encode(), headers={"Content-Type":"application/json"}, method="POST")
            with urllib.request.urlopen(req2, timeout=OLLAMA_TIMEOUT) as r:
                return json.loads(r.read())
        raise

def call_ollama(model, messages, system_prompt, use_tools=True):
    tools = build_tools() if use_tools else []
    searches = []
    msgs = [{"role":"system","content":system_prompt}] + messages if system_prompt.strip() else list(messages)
    try:
        for round_idx in range(MAX_TOOL_ROUNDS + 1):
            active = tools if (tools and round_idx < MAX_TOOL_ROUNDS) else None
            print(f"  Ollama round {round_idx} tools={'yes' if active else 'no'}", flush=True)
            data = ollama_raw(model, msgs, active)
            msg = data.get("message", {})
            tcalls = msg.get("tool_calls") or []
            if not tcalls:
                content = msg.get("content") or data.get("response","")
                if content:
                    return {"ok":True,"content":content,"source":"local","searches":searches}
                return {"ok":False,"reason":"error","detail":f"Empty: {json.dumps(data)[:200]}","searches":searches}
            msgs.append({"role":"assistant","content":msg.get("content") or "","tool_calls":tcalls})
            for tc in tcalls:
                fn = tc.get("function",{})
                name = fn.get("name","")
                args = fn.get("arguments",{})
                if isinstance(args, str):
                    try: args = json.loads(args)
                    except: args = {}
                results = run_tool(name, args)
                searches.append({"engine":name,"query":args.get("query","") if isinstance(args,dict) else ""})
                msgs.append({"role":"tool","content":json.dumps(results,ensure_ascii=False)})
        return {"ok":False,"reason":"error","detail":"Max tool rounds exceeded","searches":searches}
    except urllib.error.URLError as e:
        reason = "timeout" if "timed out" in str(e).lower() else "network"
        print(f"  Ollama {reason}: {e}", flush=True)
        return {"ok":False,"reason":reason,"searches":searches}
    except Exception as e:
        print(f"  Ollama exception: {traceback.format_exc()}", flush=True)
        return {"ok":False,"reason":"error","detail":str(e),"searches":searches}

# Claude

def call_claude(messages, system_prompt):
    if not ANTHROPIC_API_KEY:
        return {"ok":False,"reason":"no_api_key","content":"No ANTHROPIC_API_KEY set."}
    try:
        body = {"model":CLAUDE_MODEL,"max_tokens":2048,"messages":messages}
        if system_prompt.strip():
            body["system"] = system_prompt
        payload = json.dumps(body).encode()
        req = urllib.request.Request("https://api.anthropic.com/v1/messages", data=payload,
            headers={"Content-Type":"application/json","x-api-key":ANTHROPIC_API_KEY,"anthropic-version":"2023-06-01"}, method="POST")
        with urllib.request.urlopen(req, timeout=30) as r:
            data = json.loads(r.read())
        text = "".join(b["text"] for b in data.get("content",[]) if b.get("type")=="text")
        return {"ok":True,"content":text,"source":"claude","searches":[]}
    except Exception as e:
        print(f"  Claude exception: {traceback.format_exc()}", flush=True)
        return {"ok":False,"reason":"error","detail":str(e),"searches":[]}

def get_ollama_models():
    try:
        with urllib.request.urlopen(f"{OLLAMA_ENDPOINT}/api/tags", timeout=4) as r:
            return [m["name"] for m in json.loads(r.read()).get("models",[])]
    except: return None

# HTML

HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Hybrid LLM Chat</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{background:#0d1117;color:#e6edf3;font-family:'Segoe UI',system-ui,sans-serif;height:100dvh;display:flex;overflow:hidden}

/* Sidebar */
#sidebar{width:260px;background:#0a0e14;border-right:1px solid #30363d;display:flex;flex-direction:column;flex-shrink:0;transition:margin-left .2s}
#sidebar.collapsed{margin-left:-260px}
#sidebar-header{padding:12px;border-bottom:1px solid #30363d;display:flex;gap:8px}
#new-chat-btn{flex:1;background:#1f6feb;color:white;border:none;padding:8px 12px;border-radius:6px;cursor:pointer;font-size:13px;font-weight:600}
#new-chat-btn:hover{background:#388bfd}
.icon-btn{background:#21262d;border:1px solid #444;color:#ccc;padding:8px 10px;border-radius:6px;cursor:pointer;font-size:13px}
.icon-btn:hover{background:#30363d;color:#fff}
#chat-list{flex:1;overflow-y:auto;padding:8px}
.chat-item{display:flex;align-items:center;gap:6px;padding:8px 10px;border-radius:6px;cursor:pointer;font-size:13px;color:#c9d1d9;margin-bottom:2px;border:1px solid transparent}
.chat-item:hover{background:#161b22;border-color:#30363d}
.chat-item.active{background:#1c2128;border-color:#444}
.chat-item-title{flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.chat-item-delete{opacity:0;background:none;border:none;color:#f85149;cursor:pointer;padding:2px 6px;border-radius:4px;font-size:14px;line-height:1}
.chat-item:hover .chat-item-delete{opacity:1}
.chat-item-delete:hover{background:#f8514920}
.chat-item-date{font-size:10px;color:#6e7681;margin-top:2px}
.no-chats{text-align:center;padding:20px;color:#6e7681;font-size:12px;font-style:italic}

/* Main */
#main{flex:1;display:flex;flex-direction:column;min-width:0}
#header{display:flex;align-items:center;gap:10px;padding:10px 16px;border-bottom:1px solid #30363d;flex-wrap:wrap;min-height:48px}
.dot{width:9px;height:9px;border-radius:50%;flex-shrink:0;display:inline-block}
.online{background:#3fb950;box-shadow:0 0 6px #3fb950}.offline{background:#f85149}.checking{background:#d29922}
#status-text{font-size:13px;color:#8b949e}
#model-select{background:#1c2128;border:1px solid #555;color:#e6edf3;font-size:12px;padding:4px 8px;border-radius:6px}
.spacer{flex:1}
.hbtn{background:#1c2128;border:1px solid #555;color:#ccc;padding:5px 12px;border-radius:6px;cursor:pointer;font-size:12px}
.hbtn:hover{background:#21262d;color:#fff}
.toggle{display:flex;align-items:center;gap:6px;font-size:12px;color:#ccc;cursor:pointer;user-select:none}

#settings{display:none;padding:12px 16px;border-bottom:1px solid #30363d;background:#161b22;flex-direction:column;gap:10px;flex-shrink:0}
#settings.open{display:flex}
.srow{display:flex;align-items:flex-start;gap:8px}
.slabel{font-size:12px;color:#8b949e;min-width:130px;padding-top:6px}
.srow input,.srow textarea{flex:1;background:#0d1117;border:1px solid #444;color:#e6edf3;padding:5px 10px;border-radius:6px;font-size:12px;font-family:monospace;resize:none}
.sbtn{background:#21262d;border:1px solid #555;color:#e6edf3;padding:4px 14px;border-radius:6px;cursor:pointer;font-size:12px}
.caps{display:flex;gap:6px;flex-wrap:wrap;padding-top:4px}
.cap{font-size:11px;padding:2px 10px;border-radius:20px;border:1px solid}
.cap-ok{color:#3fb950;border-color:#3fb95060;background:#3fb95018}
.cap-off{color:#8b949e;border-color:#30363d;background:#1c2128}
.hint{font-size:11px;color:#8b949e;font-family:monospace;line-height:1.8;white-space:pre}

#messages{flex:1;overflow-y:auto;padding:16px;display:flex;flex-direction:column;gap:16px}
.msg{display:flex;flex-direction:column;gap:4px}
.msg.user{align-items:flex-end}.msg.assistant{align-items:flex-start}
.meta{display:flex;align-items:center;gap:6px;flex-wrap:wrap}
.badge{font-size:10px;padding:2px 9px;border-radius:20px;font-weight:600;letter-spacing:.04em}
.b-local{background:#3fb95018;color:#3fb950;border:1px solid #3fb95050}
.b-claude{background:#d2992218;color:#d29922;border:1px solid #d2992250}
.b-system{background:#1c2128;color:#8b949e;border:1px solid #30363d}
.b-error{background:#f8514918;color:#f85149;border:1px solid #f8514950}
.stag{font-size:10px;padding:2px 8px;border-radius:20px;background:#39d3c718;color:#39d3c7;border:1px solid #39d3c740}
.fallback{font-size:10px;color:#f85149;opacity:.8}
.bubble{max-width:82%;padding:10px 14px;border-radius:10px;font-size:14px;line-height:1.7;white-space:pre-wrap;word-break:break-word}
.bubble.user{background:#1c2128;border:1px solid #30363d}
.bubble.local{background:#0d1117;border:1px solid #3fb95030}
.bubble.claude{background:#0d1117;border:1px solid #d2992230}
.bubble.system{background:#161b22;border:1px solid #30363d;color:#8b949e;font-size:13px}
.bubble.error{background:#0d1117;border:1px solid #f8514940;color:#f85149;font-size:13px}
.ts{font-size:11px;color:#8b949e;opacity:.7}
.typing{color:#8b949e;font-size:13px;padding:6px 0;display:flex;align-items:center;gap:8px}
.spinner{width:14px;height:14px;border:2px solid #30363d;border-top-color:#58a6ff;border-radius:50%;animation:spin .6s linear infinite}
@keyframes spin{to{transform:rotate(360deg)}}

#footer{display:flex;gap:10px;padding:12px 16px;border-top:1px solid #30363d;align-items:flex-end;flex-shrink:0}
#input{flex:1;background:#161b22;border:1px solid #30363d;color:#e6edf3;padding:10px 14px;border-radius:10px;font-size:14px;font-family:'Segoe UI',system-ui,sans-serif;resize:none;line-height:1.5}
#input:focus{outline:none;border-color:#58a6ff}
#send{background:#58a6ff;color:#000;border:none;padding:10px 18px;border-radius:10px;cursor:pointer;font-size:14px;font-weight:600}
#send:hover{opacity:.88}#send:disabled{opacity:.3;cursor:not-allowed}
</style>
</head>
<body>

<div id="sidebar">
  <div id="sidebar-header">
    <button id="new-chat-btn">+ New chat</button>
    <button class="icon-btn" id="toggle-sidebar" title="Collapse sidebar">&#8249;</button>
  </div>
  <div id="chat-list"></div>
</div>

<div id="main">
  <div id="header">
    <button class="icon-btn" id="show-sidebar" style="display:none" title="Show sidebar">&#9776;</button>
    <div class="dot checking" id="dot"></div>
    <span id="status-text">Checking...</span>
    <select id="model-select"><option value="">Loading...</option></select>
    <div class="spacer"></div>
    <label class="toggle"><input type="checkbox" id="web-cb" checked>&nbsp;Web search</label>
    &nbsp;
    <label class="toggle"><input type="checkbox" id="cloud-cb">&nbsp;Force Claude</label>
    &nbsp;
    <a href="http://localhost:3001" target="_blank" class="hbtn" id="docs-btn" style="text-decoration:none;display:inline-block">&#128194; Documents</a>
    <button class="hbtn" id="settings-btn">&#9881; Settings</button>
    <button class="hbtn" id="refresh-btn">&#8635;</button>
  </div>

  <div id="settings">
    <div class="srow">
      <span class="slabel">Ollama endpoint</span>
      <input id="ep" value="http://localhost:11434">
    </div>
    <div class="srow">
      <span class="slabel">System prompt</span>
      <textarea id="sp" rows="3">When you need current information, use the available search tools. Use Brave for cybersecurity and technical topics, DuckDuckGo for sport, news, and general queries. Cite sources for factual claims.</textarea>
    </div>
    <div class="srow">
      <span class="slabel">Capabilities</span>
      <div class="caps" id="caps"></div>
    </div>
    <div style="display:flex;gap:8px;justify-content:flex-end">
      <button class="sbtn" id="cancel-btn">Cancel</button>
      <button class="sbtn" id="apply-btn">Apply</button>
    </div>
    <div class="hint" id="hint"></div>
  </div>

  <div id="messages"></div>

  <div id="footer">
    <textarea id="input" rows="1" placeholder="Message... (Enter to send, Shift+Enter for newline)"></textarea>
    <button id="send" disabled>Send</button>
  </div>
</div>

<script>
var busy = false;
var chatHistory = [];
var currentChatId = null;
var systemPrompt = document.getElementById('sp').value;

var msgEl    = document.getElementById('messages');
var inputEl  = document.getElementById('input');
var sendBtn  = document.getElementById('send');
var dotEl    = document.getElementById('dot');
var stEl     = document.getElementById('status-text');
var modelSel = document.getElementById('model-select');
var webCb    = document.getElementById('web-cb');
var cloudCb  = document.getElementById('cloud-cb');
var settingsEl = document.getElementById('settings');
var sidebarEl = document.getElementById('sidebar');
var chatListEl = document.getElementById('chat-list');

function ts() {
  return new Date().toLocaleTimeString([], {hour:'2-digit', minute:'2-digit'});
}

function fmtDate(unix) {
  if (!unix) return '';
  var d = new Date(unix * 1000);
  var now = new Date();
  var diffH = (now - d) / 36e5;
  if (diffH < 24) return d.toLocaleTimeString([], {hour:'2-digit',minute:'2-digit'});
  if (diffH < 168) return d.toLocaleDateString([], {weekday:'short'});
  return d.toLocaleDateString([], {month:'short',day:'numeric'});
}

function addMsg(role, content, source, fallback, searches) {
  var w = document.createElement('div');
  w.className = 'msg ' + role;

  if (role === 'assistant') {
    var meta = document.createElement('div');
    meta.className = 'meta';
    var b = document.createElement('span');
    var model = modelSel.value || 'local';
    if (source === 'local')   { b.className = 'badge b-local';  b.textContent = 'LOCAL \u00b7 ' + model; }
    else if (source === 'claude') { b.className = 'badge b-claude'; b.textContent = 'CLAUDE \u00b7 sonnet-4'; }
    else if (source === 'system') { b.className = 'badge b-system'; b.textContent = 'SYSTEM'; }
    else                          { b.className = 'badge b-error';  b.textContent = 'ERROR'; }
    meta.appendChild(b);

    if (searches && searches.length) {
      searches.forEach(function(s) {
        var t = document.createElement('span');
        t.className = 'stag';
        t.textContent = (s.engine === 'search_brave' ? 'Brave' : 'DDG') + ': ' + s.query;
        meta.appendChild(t);
      });
    }
    if (fallback) {
      var n = document.createElement('span');
      n.className = 'fallback';
      var labels = {timeout:'timed out', network:'unreachable', error:'local error', offline:'offline', override:'cloud override'};
      n.textContent = labels[fallback] || fallback;
      meta.appendChild(n);
    }
    w.appendChild(meta);
  }

  var bub = document.createElement('div');
  bub.className = 'bubble ' + (role === 'user' ? 'user' : (source || 'system'));
  bub.textContent = content;
  w.appendChild(bub);

  var t = document.createElement('span');
  t.className = 'ts';
  t.textContent = (role === 'user' ? 'You \u00b7 ' : '') + ts();
  w.appendChild(t);

  msgEl.appendChild(w);
  msgEl.scrollTop = msgEl.scrollHeight;
}

var typingEl = null;
function showTyping(label) {
  removeTyping();
  typingEl = document.createElement('div');
  typingEl.className = 'typing';
  typingEl.innerHTML = '<div class="spinner"></div><span>' + label + '</span>';
  msgEl.appendChild(typingEl);
  msgEl.scrollTop = msgEl.scrollHeight;
}
function removeTyping() { if (typingEl) { typingEl.remove(); typingEl = null; } }

function checkStatus() {
  dotEl.className = 'dot checking';
  stEl.textContent = 'Checking...';
  fetch('/api/status').then(function(r){return r.json();}).then(function(d) {
    if (d.ollama_online) {
      dotEl.className = 'dot online';
      stEl.textContent = 'Ollama online';
      if (d.models && d.models.length) {
        var preferred = 'richard-fast:latest';
        var current = modelSel.value;
        d.models.sort(function(a,b){ return a===preferred?-1:b===preferred?1:0; });
        modelSel.innerHTML = d.models.map(function(m){return '<option value="'+m+'">'+m+'</option>';}).join('');
        if (current && d.models.indexOf(current) >= 0) modelSel.value = current;
      }
    } else {
      dotEl.className = 'dot offline';
      stEl.textContent = 'Ollama offline' + (d.claude ? ' \u2014 Claude active' : ' \u2014 no fallback');
      modelSel.innerHTML = '<option value="">No local models</option>';
    }
    document.getElementById('caps').innerHTML = [
      {l:'Ollama',ok:d.ollama_online},{l:'Brave',ok:d.brave},{l:'DDG',ok:d.ddg},{l:'Claude',ok:d.claude}
    ].map(function(c){return '<span class="cap cap-'+(c.ok?'ok':'off')+'">'+(c.ok?'\u2713':'\u2717')+' '+c.l+'</span>';}).join('');
    var lines = [];
    if (!d.brave) lines.push('export BRAVE_API_KEY=BSA...');
    if (!d.ddg) lines.push('pip install duckduckgo-search --break-system-packages');
    if (!d.claude) lines.push('export ANTHROPIC_API_KEY=sk-ant-...');
    document.getElementById('hint').textContent = lines.join('\\n') || 'All capabilities active';
  }).catch(function(){ dotEl.className = 'dot offline'; stEl.textContent = 'Server not responding'; });
}

function loadChatList() {
  fetch('/api/chats').then(function(r){return r.json();}).then(function(d) {
    if (!d.chats || d.chats.length === 0) {
      chatListEl.innerHTML = '<div class="no-chats">No saved chats yet</div>';
      return;
    }
    chatListEl.innerHTML = d.chats.map(function(c) {
      var active = c.id === currentChatId ? ' active' : '';
      return '<div class="chat-item'+active+'" data-id="'+c.id+'">' +
        '<div style="flex:1;min-width:0">' +
          '<div class="chat-item-title">'+escapeHtml(c.title)+'</div>' +
          '<div class="chat-item-date">'+fmtDate(c.updated)+'</div>' +
        '</div>' +
        '<button class="chat-item-delete" data-del="'+c.id+'" title="Delete">&times;</button>' +
      '</div>';
    }).join('');
  });
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, function(c){return {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c];});
}

function loadChat(chatId) {
  fetch('/api/chat/' + chatId).then(function(r){return r.json();}).then(function(d) {
    if (d.error) return;
    currentChatId = d.id;
    chatHistory = d.messages || [];
    msgEl.innerHTML = '';
    chatHistory.forEach(function(m) {
      if (m.role === 'user') addMsg('user', m.content);
      else if (m.role === 'assistant') addMsg('assistant', m.content, 'local');
    });
    loadChatList();
  });
}

function newChat() {
  currentChatId = null;
  chatHistory = [];
  msgEl.innerHTML = '';
  addMsg('assistant', 'New chat started. Ollama is queried first, Claude API is the fallback. Brave for technical/security topics, DuckDuckGo for sport and general queries.', 'system');
  loadChatList();
  inputEl.focus();
}

function deleteChatItem(chatId) {
  if (!confirm('Delete this chat?')) return;
  fetch('/api/chat/' + chatId, {method:'DELETE'}).then(function(r){return r.json();}).then(function() {
    if (chatId === currentChatId) newChat();
    loadChatList();
  });
}

function send() {
  var text = inputEl.value.trim();
  if (!text || busy) return;
  busy = true; sendBtn.disabled = true;
  inputEl.value = ''; inputEl.style.height = 'auto';
  var model = modelSel.value;
  var forceCloud = cloudCb.checked;
  var webSearch = webCb.checked;
  chatHistory.push({role:'user', content:text});
  addMsg('user', text);
  showTyping(forceCloud ? 'Querying Claude API' : 'Querying ' + (model || 'local model'));

  fetch('/api/chat', {
    method:'POST',
    headers:{'Content-Type':'application/json'},
    body:JSON.stringify({messages:chatHistory, model:model, system:systemPrompt, force_cloud:forceCloud, web_search:webSearch, chat_id:currentChatId})
  })
  .then(function(r){return r.json();})
  .then(function(d) {
    removeTyping();
    if (d.chat_id) currentChatId = d.chat_id;
    chatHistory.push({role:'assistant', content:d.content});
    addMsg('assistant', d.content, d.source, d.fallback, d.searches);
    loadChatList();
    busy = false; sendBtn.disabled = false; inputEl.focus();
  })
  .catch(function(e) {
    removeTyping();
    addMsg('assistant', 'Server error: ' + e.message, 'error');
    busy = false; sendBtn.disabled = false;
  });
}

// Event listeners
document.getElementById('new-chat-btn').addEventListener('click', newChat);
document.getElementById('toggle-sidebar').addEventListener('click', function() {
  sidebarEl.classList.add('collapsed');
  document.getElementById('show-sidebar').style.display = '';
});
document.getElementById('show-sidebar').addEventListener('click', function() {
  sidebarEl.classList.remove('collapsed');
  document.getElementById('show-sidebar').style.display = 'none';
});

chatListEl.addEventListener('click', function(e) {
  var del = e.target.closest('[data-del]');
  if (del) { e.stopPropagation(); deleteChatItem(del.dataset.del); return; }
  var item = e.target.closest('.chat-item');
  if (item) loadChat(item.dataset.id);
});

document.getElementById('settings-btn').addEventListener('click', function(){ settingsEl.classList.toggle('open'); });
document.getElementById('cancel-btn').addEventListener('click', function(){ settingsEl.classList.remove('open'); });
document.getElementById('apply-btn').addEventListener('click', function() {
  systemPrompt = document.getElementById('sp').value.trim();
  settingsEl.classList.remove('open');
  checkStatus();
});
document.getElementById('refresh-btn').addEventListener('click', checkStatus);
sendBtn.addEventListener('click', send);

inputEl.addEventListener('keydown', function(e) {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send(); }
});
inputEl.addEventListener('input', function() {
  sendBtn.disabled = !inputEl.value.trim() || busy;
  inputEl.style.height = 'auto';
  inputEl.style.height = Math.min(inputEl.scrollHeight, 120) + 'px';
});

// Init
newChat();
checkStatus();
loadChatList();
setInterval(checkStatus, 30000);
</script>
</body>
</html>"""

class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        print(f"  {args[0]} {args[1]}", flush=True)

    def send_json(self, code, data):
        body = json.dumps(data, ensure_ascii=False).encode('utf-8', errors='ignore')
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", len(body))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            body = HTML.encode('utf-8', errors='ignore')
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", len(body))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/api/status":
            models = get_ollama_models()
            self.send_json(200, {"ollama_online": models is not None, "models": models or [], "brave": bool(BRAVE_API_KEY), "ddg": DDG_AVAILABLE, "claude": bool(ANTHROPIC_API_KEY)})
        elif self.path == "/api/chats":
            self.send_json(200, {"chats": list_chats()})
        elif self.path.startswith("/api/chat/"):
            cid = self.path.split("/")[-1]
            chat = load_chat(cid)
            if chat: self.send_json(200, chat)
            else: self.send_json(404, {"error":"Not found"})
        else:
            self.send_response(404); self.end_headers()

    def do_DELETE(self):
        if self.path.startswith("/api/chat/"):
            cid = self.path.split("/")[-1]
            self.send_json(200, {"deleted": delete_chat(cid)})
        else:
            self.send_response(404); self.end_headers()

    def do_POST(self):
        if self.path != "/api/chat":
            self.send_response(404); self.end_headers(); return
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length))
        messages    = body.get("messages", [])
        model       = body.get("model", DEFAULT_MODEL)
        system      = body.get("system", "")
        force_cloud = body.get("force_cloud", False)
        web_search  = body.get("web_search",  True)
        chat_id     = body.get("chat_id") or uuid.uuid4().hex[:12]

        result, fallback = None, None
        if not force_cloud:
            models = get_ollama_models()
            if models:
                if model not in models: model = models[0]
                print(f"  Ollama ({model}) web_search={web_search}", flush=True)
                result = call_ollama(model, messages, system, use_tools=web_search)
                if not result["ok"]:
                    fallback = result.get("reason","error")
                    print(f"  Claude fallback (reason: {fallback} | {result.get('detail','')})", flush=True)
                    result = call_claude(messages, system)
            else:
                fallback = "offline"
                result = call_claude(messages, system)
        else:
            fallback = "override"
            result = call_claude(messages, system)

        if not result or not result.get("ok"):
            print(f"  Both failed: {result}", flush=True)
            self.send_json(200, {"chat_id": chat_id, "content":"Both Ollama and Claude API failed.\\nCheck connections and API keys.","source":"error","fallback":fallback,"searches":result.get("searches",[]) if result else []})
        else:
            full = messages + [{"role":"assistant","content":result["content"]}]
            try:
                save_chat(chat_id, full)
                print(f"  Saved chat: {chat_id}", flush=True)
            except Exception as e:
                print(f"  Save failed: {e}", flush=True)
            self.send_json(200, {"chat_id": chat_id, "content":result["content"],"source":result.get("source","unknown"),"fallback":fallback,"searches":result.get("searches",[])})

if __name__ == "__main__":
    print(f"\\n  Hybrid LLM Chat v2")
    print(f"  -----------------------------------------")
    print(f"  Ollama    : {OLLAMA_ENDPOINT} (timeout {OLLAMA_TIMEOUT}s)")
    print(f"  Default   : {DEFAULT_MODEL}")
    print(f"  Brave     : {'YES' if BRAVE_API_KEY else 'NOT SET'}")
    print(f"  DDG       : {'YES' if DDG_AVAILABLE else 'NOT SET'}")
    print(f"  Claude    : {'YES' if ANTHROPIC_API_KEY else 'NOT SET'}")
    print(f"  Chats dir : {CHAT_DIR}")
    print(f"  -----------------------------------------")
    print(f"  http://localhost:{PORT}\\n")
    server = HTTPServer(("0.0.0.0", PORT), Handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\\n  Stopped.")
