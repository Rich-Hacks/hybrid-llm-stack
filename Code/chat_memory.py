"""Saved memories + search of past chats for the HybridAI chat server.

- Memories: short facts the user explicitly asked to keep. Stored in
  memories.json next to server.py; added into the system prompt of LOCAL
  (Ollama) requests only, never sent to the Claude fallback.
- Past chats: keyword search over the saved chats in CHAT_DIR.
None of these tools is in server.py's CLOUD_TOOLS, so they are local-only.
"""
import json, os, re, threading, time, uuid, html as _html

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
CHAT_DIR    = os.environ.get("CHAT_DIR", os.path.join(BASE_DIR, "chats"))
MEMORY_FILE = os.environ.get("MEMORY_FILE", os.path.join(BASE_DIR, "memories.json"))
MAX_MEMORIES, MAX_MEMORY_CHARS, MAX_BLOCK_CHARS = 100, 300, 4000

_lock = threading.Lock()
CURRENT = threading.local()          # .chat_id = chat being answered (excluded from search)

# ── memories ──────────────────────────────────────────────────────────────
def list_memories():
    try:
        with open(MEMORY_FILE) as f:
            d = json.load(f)
        return d if isinstance(d, list) else []
    except FileNotFoundError:
        return []
    except Exception:
        return []

def _write(mems):
    tmp = MEMORY_FILE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(mems, f, ensure_ascii=False, indent=2)
    os.chmod(tmp, 0o600)              # household data: readable by the chat service only
    os.replace(tmp, MEMORY_FILE)

def add_memory(text, origin="chat"):
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    if not text:
        return {"error": "Nothing to remember"}
    if len(text) > MAX_MEMORY_CHARS:
        return {"error": "Too long: keep a memory under %d characters" % MAX_MEMORY_CHARS}
    with _lock:
        mems = list_memories()
        for m in mems:
            if m.get("text", "").lower() == text.lower():
                return {"saved": False, "note": "Already remembered", "memory": m}
        if len(mems) >= MAX_MEMORIES:
            return {"error": "Memory is full (%d). Ask the user to delete some in Settings." % MAX_MEMORIES}
        m = {"id": uuid.uuid4().hex[:8], "text": text, "added": int(time.time()), "origin": origin}
        mems.append(m)
        _write(mems)
    return {"saved": True, "memory": m}

def delete_memory(mid):
    with _lock:
        mems = list_memories()
        keep = [m for m in mems if m.get("id") != mid]
        if len(keep) == len(mems):
            return False
        _write(keep)
    return True

def forget(what):
    what = str(what or "").strip()
    if not what:
        return {"error": "Say what to forget"}
    mems = list_memories()
    hits = [m for m in mems if m.get("id") == what] or \
           [m for m in mems if what.lower() in m.get("text", "").lower()]
    if not hits:
        words = [w for w in re.findall(r"\w+", what.lower()) if len(w) > 2]
        hits = [m for m in mems if words and all(w in m.get("text", "").lower() for w in words)]
    if not hits:
        return {"error": "No saved memory matches %r" % what, "memories": mems}
    if len(hits) > 1:
        return {"error": "Several memories match; ask the user which one, then call forget with its id",
                "matches": hits}
    delete_memory(hits[0]["id"])
    return {"forgotten": hits[0]}

def with_memories(system_prompt):
    """System prompt for LOCAL models, with the saved memories added."""
    mems = list_memories()
    if not mems:
        return system_prompt or ""
    lines, total = [], 0
    for m in mems:
        line = "- " + m.get("text", "")
        total += len(line)
        if total > MAX_BLOCK_CHARS:
            break
        lines.append(line)
    block = ("Saved memories (facts this family asked you to remember; use them when relevant, "
             "don't list them unless asked):\n" + "\n".join(lines))
    return (system_prompt.strip() + "\n\n" + block) if (system_prompt or "").strip() else block

# ── past chats ────────────────────────────────────────────────────────────
_STOP = set("the and for with that this what when where which who whom how did does was were are is "
            "have has had our your you about from into last week chat chats talk talked said say "
            "tell told can could would should will any some there their them they then than".split())

def _plain(s):
    s = re.sub(r'<div class="imm-grid">.*?</div>', " [photos shown] ", s or "", flags=re.S)
    s = re.sub(r"<[^>]+>", " ", s)
    return re.sub(r"\s+", " ", _html.unescape(s)).strip()

def _load_all():
    out = []
    try:
        names = os.listdir(CHAT_DIR)
    except Exception:
        return out
    for f in names:
        if not f.endswith(".json"):
            continue
        try:
            with open(os.path.join(CHAT_DIR, f)) as fh:
                out.append(json.load(fh))
        except Exception:
            pass
    return out

def _snip(text, words, width=170):
    low = text.lower()
    pos = min([p for p in (low.find(w) for w in words) if p >= 0] or [0])
    a = max(0, pos - width // 2)
    s = text[a:a + width]
    return ("..." if a else "") + s + ("..." if a + width < len(text) else "")

def search_chats(query, max_chats=6):
    words = [w for w in re.findall(r"\w+", str(query or "").lower()) if len(w) > 2 and w not in _STOP]
    if not words:
        return {"error": "Give a few keywords to search past chats for"}
    current = getattr(CURRENT, "chat_id", None)
    scored = []
    for c in _load_all():
        if c.get("id") == current:
            continue
        title = c.get("title") or ""
        msgs = [(m.get("role"), _plain(m.get("content"))) for m in c.get("messages", []) if isinstance(m, dict)]
        blob = (title + " " + " ".join(t for _, t in msgs)).lower()
        found = [w for w in words if w in blob]
        if len(found) < max(1, (len(words) + 1) // 2):
            continue
        score = len(found) * 10 + sum(blob.count(w) for w in found) + sum(5 for w in found if w in title.lower())
        hits = sorted(((sum(1 for w in words if w in t.lower()), r, t) for r, t in msgs if t),
                      key=lambda x: -x[0])
        snippets = [{"who": "user" if r == "user" else "assistant", "text": _snip(t, words)}
                    for n, r, t in hits[:3] if n]
        scored.append((score, {"id": c.get("id"), "title": title,
                               "date": time.strftime("%Y-%m-%d", time.localtime(c.get("updated", 0))),
                               "messages": len(msgs), "snippets": snippets}))
    scored.sort(key=lambda x: -x[0])
    res = [r for _, r in scored[:max(1, min(int(max_chats or 6), 10))]]
    return {"query": query, "chats": res} if res else {"error": "No past chats mention %r" % query}

def get_chat(chat_id, max_chars=8000):
    if not re.fullmatch(r"[A-Za-z0-9_-]{4,64}", str(chat_id or "")):
        return {"error": "Use a chat id from search_chats"}
    path = os.path.join(CHAT_DIR, chat_id + ".json")
    try:
        with open(path) as f:
            c = json.load(f)
    except Exception:
        return {"error": "Chat %s not found" % chat_id}
    msgs = [{"who": m.get("role"), "text": _plain(m.get("content"))[:1200]}
            for m in c.get("messages", []) if isinstance(m, dict)]
    while msgs and sum(len(m["text"]) for m in msgs) > max_chars and len(msgs) > 4:
        msgs.pop(len(msgs) // 2)          # keep the start and the end of long chats
    return {"id": chat_id, "title": c.get("title"),
            "date": time.strftime("%Y-%m-%d", time.localtime(c.get("updated", 0))), "messages": msgs}

# ── tool registry ─────────────────────────────────────────────────────────
def _fn(name, desc, props, required):
    return {"type": "function", "function": {"name": name, "description": desc,
            "parameters": {"type": "object", "properties": props, "required": required}}}

def tools():
    return [
        _fn("search_chats",
            "Search the family's earlier HybridAI conversations by keyword, e.g. when the user asks 'what did we decide about the boiler?', 'you told me before...', 'last time we talked about X'. Returns matching chats with dates and snippets; use get_chat for the full conversation.",
            {"query": {"type": "string", "description": "Keywords from the earlier conversation"}}, ["query"]),
        _fn("get_chat",
            "The text of one earlier conversation, by id from search_chats.",
            {"id": {"type": "string"}}, ["id"]),
        _fn("remember",
            "Save a short fact to long-term memory so it is available in every future chat. ONLY call this when the user explicitly asks you to remember something (e.g. 'remember that...', 'don't forget...'). Store one clear, self-contained fact in the third person, e.g. 'The family dog is called Rex'.",
            {"fact": {"type": "string"}}, ["fact"]),
        _fn("forget",
            "Delete a saved memory when the user asks you to forget it or says it is wrong. Pass words from the memory, or its id.",
            {"what": {"type": "string"}}, ["what"]),
    ]

NAMES = {"search_chats", "get_chat", "remember", "forget"}
STATUS = {"search_chats": "Searching past chats", "get_chat": "Reading a past chat",
          "remember": "Saving to memory", "forget": "Removing a memory"}

def run(name, args):
    a = args if isinstance(args, dict) else {}
    if name == "search_chats": return search_chats(a.get("query", ""))
    if name == "get_chat":     return get_chat(a.get("id", ""))
    if name == "remember":     return add_memory(a.get("fact") or a.get("text", ""), "chat")
    if name == "forget":       return forget(a.get("what") or a.get("id", ""))
    return {"error": "Unknown tool: %s" % name}

def query_label(name, args):
    a = args if isinstance(args, dict) else {}
    return str(a.get("query") or a.get("fact") or a.get("what") or a.get("id") or "")[:80]
