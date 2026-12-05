#!/usr/bin/env python3
"""
Hybrid LLM Chat Server v2
- Local Ollama first, Claude API fallback
- Brave + DuckDuckGo web search tools
- Persistent chat history with sidebar
"""
import os, json, urllib.request, urllib.error, urllib.parse, traceback, uuid, time
import html
import local_services
import chat_memory
from http.server import HTTPServer, ThreadingHTTPServer, BaseHTTPRequestHandler

OLLAMA_ENDPOINT   = os.environ.get("OLLAMA_ENDPOINT",   "http://localhost:11434")
FALLBACK_MODEL    = os.environ.get("FALLBACK_MODEL", "")
TAVILY_API_KEY    = os.environ.get("TAVILY_API_KEY", "")
OPENWEATHER_API_KEY = os.environ.get("OPENWEATHER_API_KEY", "")
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
BRAVE_API_KEY     = os.environ.get("BRAVE_API_KEY",     "")
EXA_API_KEY       = os.environ.get("EXA_API_KEY",       "")
CLAUDE_MODEL      = "claude-sonnet-4-6"
OLLAMA_TIMEOUT    = int(os.environ.get("OLLAMA_TIMEOUT", "600"))
PORT              = int(os.environ.get("PORT", "8765"))
MAX_TOOL_ROUNDS   = 4
DEFAULT_MODEL     = os.environ.get("DEFAULT_MODEL", "qwen3.8:27b")
DOCS_URL          = os.environ.get("DOCS_URL", "")         # optional sidebar link, e.g. an AnythingLLM instance
GPU_HOST_LABEL    = os.environ.get("GPU_HOST_LABEL", "the GPU PC")   # how the help text names the Ollama machine

CHAT_DIR = os.environ.get("CHAT_DIR", os.path.expanduser("~/hybrid-llm/chats"))
os.makedirs(CHAT_DIR, exist_ok=True)

try:
    from ddgs import DDGS
    DDG_AVAILABLE = True
except ImportError:
    DDG_AVAILABLE = False

# Chat persistence

def model_msgs(messages):
    """History as sent to a model: role + content only (Claude rejects extra keys;
    the saved per-reply meta is for the page, not the model)."""
    return [{"role": m.get("role"), "content": m.get("content", "")}
            for m in messages if isinstance(m, dict) and m.get("role") in ("user", "assistant")]

def reply_meta(source, model=None, fallback=None, searches=None):
    return {"source": source, "model": model, "fallback": fallback,
            "searches": searches or [], "time": int(time.time())}

def _clean_saved(messages):
    out = []
    for m in messages:
        if not isinstance(m, dict) or m.get("role") not in ("user", "assistant"): continue
        e = {"role": m["role"], "content": m.get("content", "")}
        if m["role"] == "assistant" and isinstance(m.get("meta"), dict):
            e["meta"] = {k: m["meta"].get(k) for k in ("source", "model", "fallback", "searches", "time")}
        out.append(e)
    return out

def save_chat(chat_id, messages, title=None):
    messages = _clean_saved(messages)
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

def rename_chat(chat_id, title):
    if not chat_id or len(chat_id) > 64 or not all(c.isalnum() or c in "-_" for c in chat_id):
        return False
    title = " ".join(str(title or "").split())[:120]
    path = os.path.join(CHAT_DIR, f"{chat_id}.json")
    if not title or not os.path.exists(path):
        return False
    with open(path) as f:
        data = json.load(f)
    data["title"] = title
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)
    return True

def delete_chat(chat_id):
    path = os.path.join(CHAT_DIR, f"{chat_id}.json")
    if os.path.exists(path):
        os.remove(path)
        return True
    return False

# Search


IMMICH_URL     = os.environ.get("IMMICH_URL", "").rstrip("/")
IMMICH_API_KEY = os.environ.get("IMMICH_API_KEY", "")
HA_URL         = os.environ.get("HA_URL", "").rstrip("/")
HA_TOKEN       = os.environ.get("HA_TOKEN", "")
IMMICH_LINK_BASE = os.environ.get("IMMICH_LINK_BASE", IMMICH_URL).rstrip("/")   # public URL for photo links, if different

def search_photos(query, count=8):
    if not IMMICH_URL or not IMMICH_API_KEY:
        return [{"error": "IMMICH_URL / IMMICH_API_KEY not set in environment"}]
    try:
        payload = json.dumps({"query": query, "size": max(1, min(int(count), 25))}).encode()
        req = urllib.request.Request(
            f"{IMMICH_URL}/api/search/smart",
            data=payload,
            headers={"Content-Type": "application/json", "x-api-key": IMMICH_API_KEY},
            method="POST")
        with urllib.request.urlopen(req, timeout=20) as r:
            d = json.loads(r.read())
        items = d.get("assets", {}).get("items", [])
        results = []
        for a in items:
            exif = a.get("exifInfo") or {}
            aid = a.get("id","")
            results.append({
                "filename": a.get("originalFileName", ""),
                "taken": (a.get("fileCreatedAt") or "")[:10],
                "city": exif.get("city") or "",
                "country": exif.get("country") or "",
                "type": a.get("type", ""),
                "link": f"immich://assets/{aid}",
                "thumb": f"/photo-thumb/{aid}"
            })
        if not results:
            return [{"message": "No matching photos found for: " + query}]
        # Prepend a guidance line, then one entry per photo (flat list = consistent shape)
        out = [{"info": f"Found {len(results)} photos. For EACH photo output a markdown image followed by its link on the next line, exactly like: ![filename](THUMB)  then  [Open in Immich](LINK) - replacing THUMB with the photo's thumb value and LINK with its link value."}]
        out.extend(results)
        return out
    except urllib.error.HTTPError as e:
        return [{"error": f"Immich API HTTP {e.code}: {e.reason}"}]
    except Exception as e:
        return [{"error": f"Immich search failed: {e}"}]

PHOTO_NOTE = ("A photo gallery for these results is already shown to the user directly "
              "below your reply. Do NOT list, link, embed, or describe individual photos or "
              "filenames. Reply with one short, friendly sentence only.")

def _immich_asset_id(p):
    """Pull the asset UUID out of a photo dict regardless of how its URLs were built
    (immich://assets/{id}, /photos/{id}, /photo-thumb/{id}, or a raw id field)."""
    if not isinstance(p, dict):
        return ""
    if p.get("id"):
        return str(p["id"])
    for key in ("thumb", "link"):
        v = p.get(key, "")
        if v:
            seg = v.split("?", 1)[0].rstrip("/").split("/")[-1]
            if seg and seg.lower() not in ("photos", "assets", "photo-thumb"):
                return seg
    return ""

def photo_grid_html(query, results):
    """Deterministic, model-proof thumbnail grid. Returns "" if no usable photos.
    URLs are rebuilt from the asset id, so output never inherits a bad scheme."""
    if not isinstance(results, list):
        return ""
    cards = []
    for p in results:
        aid = _immich_asset_id(p)
        if not aid:
            continue
        aid_e = html.escape(aid, quote=True)
        fn    = html.escape((p.get("filename") or "photo") if isinstance(p, dict) else "photo", quote=True)
        thumb = "/photo-thumb/" + aid_e
        link  = IMMICH_LINK_BASE + "/photos/" + aid_e
        cards.append(
            '<a class="imm-card" href="' + link + '" target="_blank" rel="noopener">'
            '<img class="imm-thumb" src="' + thumb + '" alt="' + fn + '">'
            '<span class="imm-name">' + fn + '</span></a>')
    if not cards:
        return ""
    return '<div class="imm-grid">' + "".join(cards) + '</div>'

def search_exa(query, count=8):
    """Exa neural search - returns query-relevant highlights for grounding. Best for research/technical depth."""
    if not EXA_API_KEY:
        return [{"error": "EXA_API_KEY not set"}]
    try:
        payload = json.dumps({
            "query": query,
            "type": "auto",
            "numResults": max(1, min(int(count), 15)),
            "contents": {"highlights": True}
        }).encode()
        req = urllib.request.Request(
            "https://api.exa.ai/search",
            data=payload,
            headers={"Content-Type": "application/json", "x-api-key": EXA_API_KEY},
            method="POST")
        with urllib.request.urlopen(req, timeout=20) as r:
            d = json.loads(r.read())
        results = []
        for item in d.get("results", []):
            hl = item.get("highlights") or []
            snippet = " ... ".join(hl) if isinstance(hl, list) else str(hl)
            results.append({
                "title": item.get("title", ""),
                "url": item.get("url", ""),
                "snippet": snippet[:8000],
                "published": (item.get("publishedDate") or "")[:10],
            })
        return results if results else [{"error": "No relevant content found"}]
    except urllib.error.HTTPError as e:
        try: body = e.read().decode()[:300]
        except: body = ""
        return [{"error": f"Exa HTTP {e.code}: {e.reason} {body}"}]
    except Exception as e:
        return [{"error": f"Exa search failed: {e}"}]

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

# ── Home Assistant (read-only) ────────────────────────────────────────────
_HA_CACHE = {"t": 0.0, "states": []}
_HA_SKIP_ATTRS = {"entity_picture", "icon", "supported_features", "friendly_name", "attribution",
                  "access_token", "token", "stream_source", "options"}

def _ha_get(path, timeout=15):
    # GET only: this integration can never change anything in Home Assistant.
    req = urllib.request.Request(HA_URL + path, method="GET",
        headers={"Authorization": "Bearer " + HA_TOKEN, "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())

def _ha_states():
    if time.time() - _HA_CACHE["t"] > 10:
        _HA_CACHE["states"] = _ha_get("/api/states")
        _HA_CACHE["t"] = time.time()
    return _HA_CACHE["states"]

def _ha_valid_id(eid):
    if not isinstance(eid, str) or eid.count(".") != 1 or len(eid) > 255: return False
    return all(c.islower() or c.isdigit() or c in "._" for c in eid)

def _ha_brief(st):
    a = st.get("attributes", {})
    out = {"entity_id": st["entity_id"], "name": a.get("friendly_name", ""), "state": st.get("state")}
    if a.get("unit_of_measurement"): out["unit"] = a["unit_of_measurement"]
    return out

def ha_search_entities(query="", domain=""):
    if not (HA_URL and HA_TOKEN): return [{"error": "Home Assistant not configured"}]
    try:
        words = [w for w in str(query).lower().replace("_", " ").split() if w]
        domain = str(domain or "").strip().lower().rstrip(".")
        scored = []
        for st in _ha_states():
            eid = st["entity_id"]
            if domain and not eid.startswith(domain + "."): continue
            hay = (eid + " " + st.get("attributes", {}).get("friendly_name", "")).lower().replace("_", " ")
            score = sum(1 for w in words if w in hay) if words else 1
            if score: scored.append((score, eid, st))
        scored.sort(key=lambda x: (-x[0], x[1]))
        out = [_ha_brief(st) for _, _, st in scored[:30]]
        return out or [{"error": "No entities matched %r%s" % (query, (" in domain " + domain) if domain else "")}]
    except Exception as e:
        return [{"error": "Home Assistant search failed: %s" % e}]

def ha_get_state(entity_id):
    if not (HA_URL and HA_TOKEN): return [{"error": "Home Assistant not configured"}]
    if not _ha_valid_id(entity_id): return [{"error": "Invalid entity_id %r - use ha_search_entities first" % entity_id}]
    try:
        st = _ha_get("/api/states/" + entity_id)
        out = _ha_brief(st)
        out["last_changed"] = st.get("last_changed")
        attrs = {}
        for k, v in st.get("attributes", {}).items():
            if k in _HA_SKIP_ATTRS or k == "unit_of_measurement": continue
            sv = json.dumps(v, ensure_ascii=False, default=str)
            attrs[k] = v if len(sv) <= 300 else sv[:300] + "..."
        out["attributes"] = attrs
        return out
    except urllib.error.HTTPError as e:
        return [{"error": "Entity %s not found" % entity_id if e.code == 404 else "Home Assistant error %s" % e.code}]
    except Exception as e:
        return [{"error": "Home Assistant request failed: %s" % e}]

def ha_get_history(entity_id, hours=24):
    if not (HA_URL and HA_TOKEN): return [{"error": "Home Assistant not configured"}]
    if not _ha_valid_id(entity_id): return [{"error": "Invalid entity_id %r - use ha_search_entities first" % entity_id}]
    try:
        hours = max(1, min(int(hours or 24), 168))
        start = time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime(time.time() - hours * 3600))
        q = "?filter_entity_id=%s&minimal_response&no_attributes" % urllib.parse.quote(entity_id)
        data = _ha_get("/api/history/period/" + urllib.parse.quote(start) + q, timeout=30)
        rows = data[0] if data else []
        if not rows: return [{"error": "No history for %s in the last %d hours" % (entity_id, hours)}]
        pts = [(r.get("last_changed") or r.get("last_updated"), r.get("state")) for r in rows]
        nums = []
        for t, v in pts:
            try: nums.append((t, float(v)))
            except (TypeError, ValueError): pass
        out = {"entity_id": entity_id, "hours": hours, "changes": len(pts)}
        if len(nums) >= max(2, len(pts) // 2):
            vals = [v for _, v in nums]
            out.update({"min": min(vals), "max": max(vals), "mean": round(sum(vals) / len(vals), 3),
                        "first": nums[0], "last": nums[-1]})
            step = max(1, len(nums) // 24)
            out["samples"] = nums[::step][:24]
        else:
            out["timeline"] = pts[-40:]
        return out
    except Exception as e:
        return [{"error": "Home Assistant history failed: %s" % e}]

def run_tool(name, args):
    if not isinstance(args, dict): args = {}
    print(f"  Tool: {name}({args!r})", flush=True)
    # Web search tools
    query = args.get("query","")
    if name == "search_brave":
        if not query: return [{"error":"No query"}]
        results = search_brave(query)
    elif name == "search_ddg":
        if not query: return [{"error":"No query"}]
        results = search_ddg(query)
    elif name == "search_exa":
        if not query: return [{"error":"No query"}]
        results = search_exa(query)
    # Filesystem tools
    elif name == "list_files":
        results = fs_list_files(args.get("path","/mnt/storage"))
    elif name == "search_files":
        results = fs_search_files(args.get("pattern",""), args.get("path","/mnt/storage"))
    elif name == "grep_files":
        results = fs_grep_files(args.get("query",""), args.get("path","/mnt/storage"))
    elif name == "read_file":
        results = fs_read_file(args.get("path",""))
    elif name == "search_tavily":
        if not query: return [{"error":"No query"}]
        results = search_tavily(query)
    elif name == "search_pubmed":
        if not query: return [{"error":"No query"}]
        results = search_pubmed(query)
    elif name == "get_weather":
        results = get_weather(args.get("location",""))
    elif name == "search_photos":
        results = search_photos(args.get("query",""), args.get("count", 8))
    elif name == "ha_search_entities":
        results = ha_search_entities(args.get("query",""), args.get("domain",""))
    elif name == "ha_get_state":
        results = ha_get_state(args.get("entity_id",""))
    elif name == "ha_get_history":
        results = ha_get_history(args.get("entity_id",""), args.get("hours", 24))
    elif name in local_services.NAMES:
        results = local_services.run(name, args)
    elif name in chat_memory.NAMES:
        results = chat_memory.run(name, args)
    else:
        return [{"error":f"Unknown tool: {name}"}]
    # Logging: handle both list-returning and dict-returning tools
    try:
        blob = json.dumps(results, ensure_ascii=False)
        approx_tokens = len(blob) // 4
        if isinstance(results, dict):
            n_results = results.get("count", len(results.get("photos", results.get("matches", results.get("entries", [])))))
        else:
            n_results = len([r for r in results if isinstance(r, dict) and "error" not in r])
        print(f"  -> {n_results} results, ~{approx_tokens} tokens ({len(blob)} chars)", flush=True)
    except Exception as e:
        print(f"  -> (logging error: {e})", flush=True)
    return results


def search_tavily(query, count=6):
    if not TAVILY_API_KEY: return [{"error":"No TAVILY_API_KEY set"}]
    try:
        payload = json.dumps({"query":query,"max_results":min(count,10),"include_answer":True}).encode()
        req = urllib.request.Request("https://api.tavily.com/search", data=payload,
            headers={"Content-Type":"application/json","Authorization":"Bearer "+TAVILY_API_KEY}, method="POST")
        with urllib.request.urlopen(req, timeout=20) as r:
            data = json.loads(r.read())
        out = []
        if data.get("answer"): out.append({"summary": data["answer"]})
        for it in data.get("results", [])[:count]:
            out.append({"title":it.get("title",""),"url":it.get("url",""),"content":(it.get("content") or "")[:1500]})
        return out or [{"error":"No results"}]
    except Exception as e:
        return [{"error":"Tavily search failed: %s" % e}]

def get_weather(location):
    if not OPENWEATHER_API_KEY: return [{"error":"No OPENWEATHER_API_KEY set"}]
    try:
        q = urllib.parse.quote(location)
        with urllib.request.urlopen("https://api.openweathermap.org/geo/1.0/direct?q=%s&limit=1&appid=%s" % (q, OPENWEATHER_API_KEY), timeout=15) as r:
            geo = json.loads(r.read())
        if not geo: return [{"error":"Location not found: %s" % location}]
        lat, lon, name = geo[0]["lat"], geo[0]["lon"], geo[0].get("name", location)
        base = "https://api.openweathermap.org/data/2.5"
        with urllib.request.urlopen("%s/weather?lat=%s&lon=%s&units=metric&appid=%s" % (base, lat, lon, OPENWEATHER_API_KEY), timeout=15) as r:
            cur = json.loads(r.read())
        with urllib.request.urlopen("%s/forecast?lat=%s&lon=%s&units=metric&cnt=8&appid=%s" % (base, lat, lon, OPENWEATHER_API_KEY), timeout=15) as r:
            fc = json.loads(r.read())
        return [{"location": name,
            "now": {"desc": cur["weather"][0]["description"], "temp_c": cur["main"]["temp"],
                    "feels_like_c": cur["main"]["feels_like"], "wind_ms": cur.get("wind",{}).get("speed"),
                    "humidity_pct": cur["main"].get("humidity")},
            "next_24h": [{"time": f["dt_txt"], "desc": f["weather"][0]["description"],
                          "temp_c": f["main"]["temp"], "rain_prob": f.get("pop")} for f in fc.get("list", [])]}]
    except Exception as e:
        return [{"error":"Weather lookup failed: %s" % e}]

def search_pubmed(query, count=6):
    try:
        q = urllib.parse.quote(query)
        base = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
        with urllib.request.urlopen("%s/esearch.fcgi?db=pubmed&term=%s&retmode=json&retmax=%d&sort=relevance" % (base, q, min(count,10)), timeout=15) as r:
            ids = json.loads(r.read()).get("esearchresult",{}).get("idlist",[])
        if not ids: return [{"error":"No PubMed results"}]
        with urllib.request.urlopen("%s/esummary.fcgi?db=pubmed&id=%s&retmode=json" % (base, ",".join(ids)), timeout=15) as r:
            summ = json.loads(r.read()).get("result",{})
        out = []
        for pid in ids:
            it = summ.get(pid,{})
            auth = ", ".join(a.get("name","") for a in it.get("authors",[])[:3])
            out.append({"title": it.get("title",""), "journal": it.get("fulljournalname") or it.get("source",""),
                        "date": it.get("pubdate",""), "authors": auth,
                        "url": "https://pubmed.ncbi.nlm.nih.gov/%s/" % pid})
        return out
    except Exception as e:
        return [{"error":"PubMed search failed: %s" % e}]

def build_tools():
    tools = []
    if BRAVE_API_KEY:
        tools.append({"type":"function","function":{
            "name":"search_brave",
            "description":"Search the web using Brave LLM Context (returns pre-extracted page content optimised for grounding). DEFAULT engine for general questions, news, current events, sport scores, and technical topics (Proxmox, infrastructure, cybersecurity, NIS2, Zero Trust, car repair). Each result contains substantial extracted text - read it carefully and cite specific facts.",
            "parameters":{"type":"object","properties":{"query":{"type":"string"}},"required":["query"]}}})
    if DDG_AVAILABLE:
        tools.append({"type":"function","function":{
            "name":"search_ddg",
            "description":"Search using DuckDuckGo. Fallback general-purpose engine when other search tools are unavailable or return nothing.",
            "parameters":{"type":"object","properties":{"query":{"type":"string"}},"required":["query"]}}})
    # Filesystem tools
    tools.append({"type":"function","function":{
        "name":"list_files",
        "description":"List files and directories at a path on the local storage. Default path is /mnt/storage which contains Nextcloud, Photos, and Documents folders.",
        "parameters":{"type":"object","properties":{
            "path":{"type":"string","description":"Absolute path (default /mnt/storage)"}
        },"required":[]}}})
    tools.append({"type":"function","function":{
        "name":"search_files",
        "description":"Find files by name pattern (substring match) under /mnt/storage. Use this when the user asks about specific documents, manuals, photos, or files by name.",
        "parameters":{"type":"object","properties":{
            "pattern":{"type":"string","description":"Name pattern to match"},
            "path":{"type":"string","description":"Path to search under (default /mnt/storage)"}
        },"required":["pattern"]}}})
    tools.append({"type":"function","function":{
        "name":"grep_files",
        "description":"Search file CONTENTS for a query string. Use when looking for documents that MENTION something, e.g. 'find docs about CVE-2024-21413'. Skips images/videos/archives.",
        "parameters":{"type":"object","properties":{
            "query":{"type":"string","description":"Text to search for inside files"},
            "path":{"type":"string","description":"Path to search under (default /mnt/storage)"}
        },"required":["query"]}}})
    tools.append({"type":"function","function":{
        "name":"read_file",
        "description":"Read the full contents of a text file. Use after search_files or grep_files identifies a specific file. Files over 1MB will be refused.",
        "parameters":{"type":"object","properties":{
            "path":{"type":"string","description":"Absolute path to the file"}
        },"required":["path"]}}})

    if IMMICH_URL and IMMICH_API_KEY:
        tools.append({"type":"function","function":{
            "name":"search_photos",
            "description":"Search the Immich photo library with natural language (e.g. red car, birthday cake, beach at sunset). Returns photos with clickable links. Use whenever the user asks to find photos, pictures, or images from their own library.",
            "parameters":{"type":"object","properties":{
                "query":{"type":"string","description":"Natural language description"},
                "count":{"type":"integer","description":"Max results (default 8, max 25)"}
            },"required":["query"]}}})

    if EXA_API_KEY:
        tools.append({"type":"function","function":{
            "name":"search_exa",
            "description":"Neural/semantic web search (Exa) returning relevant excerpts from quality sources. BEST for deep research, technical and academic topics, cybersecurity analysis, and 'find me sources/papers on X' queries. Prefer this over other search tools when the user wants depth, authoritative sources, or research rather than a quick fact.",
            "parameters":{"type":"object","properties":{
                "query":{"type":"string","description":"Search query - can be descriptive/natural language"},
                "count":{"type":"integer","description":"Max results (default 8, max 15)"}
            },"required":["query"]}}})

    if TAVILY_API_KEY:
        tools.append({"type":"function","function":{
            "name":"search_tavily",
            "description":"Aggregated LLM-ready web search (Tavily) that returns a synthesised answer plus ranked sources. BEST for shopping and product comparisons, computer hardware, travel, holidays, dining and sightseeing, and comparing providers or deals (banking, cashback, insurance). Prefer this for any best-X-for-Y or comparison question.",
            "parameters":{"type":"object","properties":{"query":{"type":"string"}},"required":["query"]}}})
    if OPENWEATHER_API_KEY:
        tools.append({"type":"function","function":{
            "name":"get_weather",
            "description":"Current weather and 24-hour forecast for a named place (OpenWeatherMap). ALWAYS use this for any weather question instead of a web search. Temperatures are Celsius.",
            "parameters":{"type":"object","properties":{"location":{"type":"string","description":"Town/city, e.g. Newry or Newry,GB"}},"required":["location"]}}})
    tools.append({"type":"function","function":{
        "name":"search_pubmed",
        "description":"Search PubMed for peer-reviewed biomedical research. BEST for medicine, training and exercise science, supplements, peptides, pharmacology and physiology. Returns titles, journals, dates, authors and PubMed links. Prefer this over web search for anything medical or research-grade.",
        "parameters":{"type":"object","properties":{"query":{"type":"string"}},"required":["query"]}}})
    if HA_URL and HA_TOKEN:
        tools.append({"type":"function","function":{
            "name":"ha_search_entities",
            "description":"Find Home Assistant entities (the user's own smart home: plugs, power and energy sensors, solar, battery, heating, temperatures, doors, cameras, lights). Returns entity_id, name, current state and unit. Use this FIRST for any question about the house or its devices, then ha_get_state or ha_get_history for detail. Read-only.",
            "parameters":{"type":"object","properties":{
                "query":{"type":"string","description":"Words to match in the entity name or id, e.g. 'living room power', 'battery', 'back door'"},
                "domain":{"type":"string","description":"Optional domain filter, e.g. sensor, switch, binary_sensor, climate, camera, light"}
            },"required":["query"]}}})
        tools.append({"type":"function","function":{
            "name":"ha_get_state",
            "description":"Current state and attributes of one Home Assistant entity, by exact entity_id from ha_search_entities. Read-only.",
            "parameters":{"type":"object","properties":{"entity_id":{"type":"string"}},"required":["entity_id"]}}})
        tools.append({"type":"function","function":{
            "name":"ha_get_history",
            "description":"History of one Home Assistant entity over the last N hours (max 168): min/max/mean and samples for numbers, or a timeline of state changes. Use for 'how much / how long / when did' questions. Read-only.",
            "parameters":{"type":"object","properties":{
                "entity_id":{"type":"string"},
                "hours":{"type":"integer","description":"Hours to look back (default 24, max 168)"}
            },"required":["entity_id"]}}})
    tools.extend(local_services.tools())
    tools.extend(chat_memory.tools())
    return tools

# Only these tools may be offered to the Claude fallback: they reach public
# internet services and return no household data. Anything new is local-only by default.
CLOUD_TOOLS = {"search_brave", "search_ddg", "search_exa", "search_tavily", "search_pubmed", "get_weather"}

def build_tools_anthropic():
    """Anthropic-format tools, single-sourced from build_tools() so the Claude
    fallback path always has the same capabilities as the local path."""
    out = []
    for t in build_tools():
        fn = t.get("function", {})
        if fn.get("name", "") not in CLOUD_TOOLS:
            continue  # local data (HA, photos, files, Paperless, media...) never goes to the cloud fallback
        out.append({
            "name": fn.get("name", ""),
            "description": fn.get("description", ""),
            "input_schema": fn.get("parameters", {"type": "object", "properties": {}}),
        })
    return out

# Ollama


# ── Filesystem tools (sandboxed) ──────────────────────────────────────────

# Allowed top-level paths. Override with FS_ALLOWED_PATHS env var (colon-separated).
ALLOWED_PATHS = [os.path.realpath(p) for p in os.environ.get(
    "FS_ALLOWED_PATHS",
    "/mnt/storage"
).split(":") if p.strip()]

# Per-file caps
MAX_FILE_BYTES   = 1_000_000   # 1MB - refuse anything larger
MAX_LIST_ENTRIES = 200         # cap directory listings
MAX_GREP_RESULTS = 30          # cap grep matches
MAX_GREP_BYTES   = 5_000_000   # don't grep files over 5MB

# Skip these binary/junk files entirely
SKIP_EXT = {".jpg",".jpeg",".png",".gif",".webp",".heic",".mp4",".mov",".mkv",
            ".avi",".mp3",".wav",".flac",".zip",".tar",".gz",".7z",".rar",
            ".exe",".dll",".so",".bin",".iso",".dmg",".pkg",".deb",".rpm",
            ".pyc",".pyo",".class",".o",".a"}

def _safe_resolve(path):
    """Resolve a path and verify it sits under an allowed root. Returns abs path or None."""
    if not path:
        return None
    # Tilde expansion + realpath kills any ../ traversal attempts
    abs_path = os.path.realpath(os.path.expanduser(path))
    for allowed in ALLOWED_PATHS:
        if abs_path == allowed or abs_path.startswith(allowed + os.sep):
            return abs_path
    return None

def fs_list_files(path="/mnt/storage"):
    """List files and directories at the given path."""
    safe = _safe_resolve(path)
    if not safe:
        return [{"error": f"Path '{path}' is outside allowed paths: {ALLOWED_PATHS}"}]
    if not os.path.isdir(safe):
        return [{"error": f"Not a directory: {path}"}]
    try:
        entries = sorted(os.listdir(safe))[:MAX_LIST_ENTRIES]
        results = []
        for name in entries:
            full = os.path.join(safe, name)
            try:
                st = os.stat(full)
                is_dir = os.path.isdir(full)
                results.append({
                    "name": name,
                    "type": "directory" if is_dir else "file",
                    "size_bytes": 0 if is_dir else st.st_size,
                    "modified": int(st.st_mtime),
                })
            except (OSError, PermissionError):
                results.append({"name": name, "type": "unknown", "error": "stat failed"})
        return {"path": safe, "count": len(results), "entries": results}
    except (OSError, PermissionError) as e:
        return [{"error": f"List failed: {e}"}]

def fs_search_files(pattern, path="/mnt/storage", max_results=50):
    """Find files by name pattern (substring match, case-insensitive)."""
    safe = _safe_resolve(path)
    if not safe:
        return [{"error": f"Path '{path}' is outside allowed paths: {ALLOWED_PATHS}"}]
    if not pattern:
        return [{"error": "No pattern given"}]
    p_lower = pattern.lower()
    results = []
    try:
        for root, dirs, files in os.walk(safe):
            # Skip hidden directories like .git, .cache
            dirs[:] = [d for d in dirs if not d.startswith(".")]
            for f in files:
                if p_lower in f.lower():
                    full = os.path.join(root, f)
                    try:
                        st = os.stat(full)
                        results.append({
                            "path": full,
                            "name": f,
                            "size_bytes": st.st_size,
                            "modified": int(st.st_mtime),
                        })
                        if len(results) >= max_results:
                            return {"pattern": pattern, "count": len(results), "matches": results, "truncated": True}
                    except (OSError, PermissionError):
                        pass
    except (OSError, PermissionError) as e:
        return [{"error": f"Search failed: {e}"}]
    return {"pattern": pattern, "count": len(results), "matches": results, "truncated": False}

def fs_grep_files(query, path="/mnt/storage", max_results=None):
    """Search file contents for a query string (case-insensitive)."""
    if max_results is None: max_results = MAX_GREP_RESULTS
    safe = _safe_resolve(path)
    if not safe:
        return [{"error": f"Path '{path}' is outside allowed paths: {ALLOWED_PATHS}"}]
    if not query:
        return [{"error": "No query given"}]
    q_lower = query.lower()
    results = []
    try:
        for root, dirs, files in os.walk(safe):
            dirs[:] = [d for d in dirs if not d.startswith(".")]
            for f in files:
                ext = os.path.splitext(f)[1].lower()
                if ext in SKIP_EXT:
                    continue
                full = os.path.join(root, f)
                try:
                    if os.path.getsize(full) > MAX_GREP_BYTES:
                        continue
                    with open(full, "r", encoding="utf-8", errors="ignore") as fh:
                        content = fh.read()
                    if q_lower in content.lower():
                        # Capture first matching line for context
                        for line in content.splitlines():
                            if q_lower in line.lower():
                                results.append({
                                    "path": full,
                                    "name": f,
                                    "preview": line.strip()[:200],
                                })
                                break
                        if len(results) >= max_results:
                            return {"query": query, "count": len(results), "matches": results, "truncated": True}
                except (OSError, PermissionError, UnicodeDecodeError):
                    pass
    except (OSError, PermissionError) as e:
        return [{"error": f"Grep failed: {e}"}]
    return {"query": query, "count": len(results), "matches": results, "truncated": False}

def fs_read_file(path):
    """Read a text file. Sandboxed, size-limited."""
    safe = _safe_resolve(path)
    if not safe:
        return [{"error": f"Path '{path}' is outside allowed paths: {ALLOWED_PATHS}"}]
    if not os.path.isfile(safe):
        return [{"error": f"Not a file: {path}"}]
    ext = os.path.splitext(safe)[1].lower()
    if ext in SKIP_EXT:
        return [{"error": f"Refusing to read binary file type: {ext}"}]
    try:
        size = os.path.getsize(safe)
        if size > MAX_FILE_BYTES:
            return [{"error": f"File too large ({size} bytes, max {MAX_FILE_BYTES}). Use grep_files for excerpts."}]
        with open(safe, "r", encoding="utf-8", errors="ignore") as fh:
            content = fh.read()
        return {"path": safe, "size_bytes": size, "content": content}
    except Exception as e:
        return [{"error": f"Read failed: {e}"}]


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
    photo_html = None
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
                    if photo_html:
                        content = content.rstrip() + "\n\n" + photo_html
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
                q = args.get("query","") if isinstance(args,dict) else ""
                if name.startswith("ha_") and isinstance(args,dict):
                    q = q or args.get("entity_id","")
                if name in local_services.NAMES:
                    q = local_services.query_label(name, args)
                if name in chat_memory.NAMES:
                    q = chat_memory.query_label(name, args)
                searches.append({"engine":name,"query":q})
                if name == "search_photos":
                    gh = photo_grid_html(q, results)
                    if gh:
                        photo_html = gh
                        msgs.append({"role":"tool","content":json.dumps({"shown_to_user":True,"count":gh.count("imm-card"),"query":q,"note":PHOTO_NOTE},ensure_ascii=False)})
                        continue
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

def ollama_stream(model, messages):
    body = {"model": model, "messages": messages, "stream": True}
    req = urllib.request.Request(f"{OLLAMA_ENDPOINT}/api/chat",
        data=json.dumps(body).encode(), headers={"Content-Type":"application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=OLLAMA_TIMEOUT) as r:
        for line in r:
            line = line.strip()
            if not line: continue
            try: chunk = json.loads(line)
            except Exception: continue
            piece = chunk.get("message", {}).get("content", "")
            if piece: yield piece
            if chunk.get("done"): break

def call_ollama_stream(model, messages, system_prompt, use_tools=True):
    tools = build_tools() if use_tools else None
    searches = []
    msgs = [{"role":"system","content":system_prompt}] + messages if system_prompt.strip() else list(messages)
    photo_html = None
    for round_idx in range(MAX_TOOL_ROUNDS + 1):
        active = tools if (tools and round_idx < MAX_TOOL_ROUNDS) else None
        print(f"  [stream] round {round_idx} tools={'yes' if active else 'no'}", flush=True)
        if active:
            data = ollama_raw(model, msgs, active)
            msg = data.get("message", {})
            tcalls = msg.get("tool_calls") or []
            if tcalls:
                msgs.append({"role":"assistant","content":msg.get("content") or "","tool_calls":tcalls})
                for tc in tcalls:
                    fn = tc.get("function",{}); name = fn.get("name",""); args = fn.get("arguments",{})
                    if isinstance(args, str):
                        try: args = json.loads(args)
                        except: args = {}
                    label = {"search_brave":"Searching the web (Brave)","search_ddg":"Searching the web (DuckDuckGo)","search_tavily":"Searching the web (Tavily)",
                             "search_pubmed":"Searching PubMed","get_weather":"Checking the weather","search_exa":"Searching the web (Exa)",
                             "search_photos":"Searching Immich","list_files":"Browsing files",
                             "search_files":"Searching files","grep_files":"Searching file contents",
                             "read_file":"Reading a file"}.get(name, local_services.STATUS.get(name, chat_memory.STATUS.get(name, "Working")))
                    q = args.get("query","") if isinstance(args,dict) else ""
                    if name.startswith("ha_") and isinstance(args,dict):
                        q = q or args.get("entity_id","")
                        label = "Checking Home Assistant"
                    if name in local_services.NAMES:
                        q = local_services.query_label(name, args)
                    if name in chat_memory.NAMES:
                        q = chat_memory.query_label(name, args)
                    yield ("status", label + (f": {q}" if q else "") + "...")
                    results = run_tool(name, args)
                    searches.append({"engine":name,"query":q})
                    if name == "search_photos":
                        gh = photo_grid_html(q, results)
                        if gh:
                            photo_html = gh
                            msgs.append({"role":"tool","content":json.dumps({"shown_to_user":True,"count":gh.count("imm-card"),"query":q,"note":PHOTO_NOTE},ensure_ascii=False)})
                            continue
                    msgs.append({"role":"tool","content":json.dumps(results,ensure_ascii=False)})
                continue
            content = msg.get("content") or data.get("response","")
            if content:
                yield ("status", None); yield ("token", content)
                if photo_html:
                    g = "\n\n" + photo_html; yield ("token", g); content += g
                yield ("done", content, searches); return
        yield ("status", None)
        full = ""
        try:
            for piece in ollama_stream(model, msgs):
                full += piece; yield ("token", piece)
        except Exception as e:
            yield ("done", full or f"[stream error: {e}]", searches); return
        if photo_html:
            g = "\n\n" + photo_html; yield ("token", g); full += g
        yield ("done", full, searches); return

def call_claude(messages, system_prompt, use_tools=True):
    if not ANTHROPIC_API_KEY:
        return {"ok":False,"reason":"no_api_key","content":"No ANTHROPIC_API_KEY set."}
    tools = build_tools_anthropic() if use_tools else None
    msgs = list(messages)                       # copy; we append tool turns
    searches = []
    headers = {"Content-Type":"application/json","x-api-key":ANTHROPIC_API_KEY,
               "anthropic-version":"2023-06-01"}
    try:
        for round_idx in range(MAX_TOOL_ROUNDS + 1):
            body = {"model":CLAUDE_MODEL,"max_tokens":2048,"messages":msgs}
            if system_prompt.strip():
                body["system"] = system_prompt
            if tools and round_idx < MAX_TOOL_ROUNDS:    # offer tools until final round
                body["tools"] = tools
            req = urllib.request.Request("https://api.anthropic.com/v1/messages",
                data=json.dumps(body).encode(), headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=60) as r:
                data = json.loads(r.read())
            blocks = data.get("content", [])
            if data.get("stop_reason") == "tool_use":
                msgs.append({"role":"assistant","content":blocks})    # verbatim
                tool_results = []
                for b in blocks:
                    if b.get("type") != "tool_use":
                        continue
                    name = b.get("name",""); args = b.get("input") or {}
                    print(f"  [claude] tool_use: {name}({args!r})", flush=True)
                    results = run_tool(name, args) if name in CLOUD_TOOLS else [{"error": "Tool not available"}]
                    searches.append({"engine":name,
                        "query":args.get("query","") if isinstance(args,dict) else ""})
                    tool_results.append({"type":"tool_result",
                        "tool_use_id":b.get("id",""),
                        "content":json.dumps(results, ensure_ascii=False)})
                msgs.append({"role":"user","content":tool_results})
                continue
            text = "".join(b.get("text","") for b in blocks if b.get("type")=="text")
            return {"ok":True,"content":text,"source":"claude","searches":searches}
        return {"ok":False,"reason":"error","detail":"Max tool rounds exceeded","searches":searches}
    except Exception as e:
        print(f"  Claude exception: {traceback.format_exc()}", flush=True)
        return {"ok":False,"reason":"error","detail":str(e),"searches":searches}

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
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<title>Hybrid LLM Chat</title>
<link rel="manifest" href="/manifest.json">
<meta name="theme-color" content="#151517" id="theme-color">
<link rel="icon" type="image/svg+xml" href="/favicon.svg">
<link rel="icon" type="image/png" sizes="32x32" href="/favicon-32.png">
<link rel="apple-touch-icon" href="/apple-touch-icon.png">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
<script>
(function(){
  var t = localStorage.getItem('hl-theme');
  if (t === 'light' || t === 'dark') document.documentElement.setAttribute('data-theme', t);
})();
</script>
<script src="https://cdn.jsdelivr.net/npm/marked@12.0.0/marked.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/dompurify@3.0.9/dist/purify.min.js"></script>
<script>
window.IMMICH_PURIFY = {
  ADD_ATTR: ['target','rel'],
  ALLOWED_URI_REGEXP: /^(?:(?:https?|mailto|tel|ftp|immich):|[^a-z]|[a-z+.-]+(?:[^a-z+.:-]|$))/i
};
</script>
<style>
:root{
  --bg:#ffffff;--sidebar:#f7f7f8;--surface:#ffffff;--muted:#f2f2f3;--hover:#ececee;--active:#e4e4e7;
  --border:#e4e4e7;--border-strong:#d4d4d8;--text:#18181b;--text-2:#52525b;--text-3:#a1a1aa;
  --primary:#18181b;--primary-fg:#ffffff;--accent:#2563eb;--accent-soft:#2563eb14;
  --ok:#16a34a;--warn:#d97706;--err:#dc2626;
  --shadow:0 1px 2px rgba(0,0,0,.04),0 4px 16px rgba(0,0,0,.06);
  color-scheme:light;
}
@media (prefers-color-scheme: dark){
  :root:not([data-theme="light"]){
    --bg:#151517;--sidebar:#0f0f11;--surface:#1c1c1f;--muted:#232327;--hover:#26262a;--active:#2e2e33;
    --border:#2a2a2f;--border-strong:#3a3a40;--text:#ececef;--text-2:#a1a1aa;--text-3:#71717a;
    --primary:#f4f4f5;--primary-fg:#18181b;--accent:#60a5fa;--accent-soft:#60a5fa1f;
    --ok:#4ade80;--warn:#fbbf24;--err:#f87171;
    --shadow:0 1px 2px rgba(0,0,0,.3),0 8px 24px rgba(0,0,0,.35);
    color-scheme:dark;
  }
}
:root[data-theme="dark"]{
  --bg:#151517;--sidebar:#0f0f11;--surface:#1c1c1f;--muted:#232327;--hover:#26262a;--active:#2e2e33;
  --border:#2a2a2f;--border-strong:#3a3a40;--text:#ececef;--text-2:#a1a1aa;--text-3:#71717a;
  --primary:#f4f4f5;--primary-fg:#18181b;--accent:#60a5fa;--accent-soft:#60a5fa1f;
  --ok:#4ade80;--warn:#fbbf24;--err:#f87171;
  --shadow:0 1px 2px rgba(0,0,0,.3),0 8px 24px rgba(0,0,0,.35);
  color-scheme:dark;
}

*{box-sizing:border-box;margin:0;padding:0}
html,body{height:100%}
body{background:var(--bg);color:var(--text);font-family:Inter,ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;font-size:15px;height:100dvh;display:flex;overflow:hidden;-webkit-font-smoothing:antialiased}
button,select,textarea,input{font:inherit;color:inherit}
svg.i{width:18px;height:18px;fill:none;stroke:currentColor;stroke-width:1.8;stroke-linecap:round;stroke-linejoin:round;flex-shrink:0}
.ibtn{display:inline-flex;align-items:center;justify-content:center;width:34px;height:34px;border:none;background:none;border-radius:8px;color:var(--text-2);cursor:pointer}
.ibtn:hover{background:var(--hover);color:var(--text)}

/* Sidebar */
#sidebar{width:264px;background:var(--sidebar);border-right:1px solid var(--border);display:flex;flex-direction:column;flex-shrink:0;transition:margin-left .2s ease,transform .2s ease;padding-top:env(safe-area-inset-top)}
#sidebar.collapsed{margin-left:-264px}
#sb-top{display:flex;align-items:center;gap:8px;padding:12px 10px 8px 14px}
.brand{display:flex;align-items:center;gap:9px;font-weight:650;font-size:15px;letter-spacing:-.01em;flex:1;min-width:0}
.logo{width:26px;height:26px;border-radius:7px;flex-shrink:0;display:block}
#new-chat-btn{display:flex;align-items:center;gap:10px;margin:4px 8px 6px;padding:9px 10px;border:none;background:none;border-radius:8px;cursor:pointer;font-size:14px;font-weight:500;color:var(--text);text-align:left}
#new-chat-btn:hover{background:var(--hover)}
#chat-list{flex:1;overflow-y:auto;padding:4px 8px 12px}
.grp{font-size:11px;font-weight:600;letter-spacing:.06em;text-transform:uppercase;color:var(--text-3);padding:14px 10px 6px}
.chat-item{display:flex;align-items:center;gap:6px;padding:7px 6px 7px 10px;border-radius:8px;cursor:pointer;font-size:14px;color:var(--text-2);margin-bottom:1px}
.chat-item:hover{background:var(--hover);color:var(--text)}
.chat-item.active{background:var(--active);color:var(--text);font-weight:500}
.chat-item-title{flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.chat-item-delete{opacity:0;display:inline-flex;align-items:center;justify-content:center;width:26px;height:26px;background:none;border:none;color:var(--text-3);cursor:pointer;border-radius:6px}
.chat-item-delete svg.i{width:15px;height:15px}
.chat-item:hover .chat-item-delete,.chat-item.active .chat-item-delete{opacity:1}
.chat-item-delete:hover{color:var(--err);background:var(--muted)}
.chat-item-delete.ren:hover{color:var(--text)}
.rename-input{flex:1;min-width:0;font-size:14px;padding:3px 8px;margin:-3px 0;border:1px solid var(--accent);border-radius:6px;background:var(--surface);color:var(--text);outline:none}
#chat-title.editable{cursor:pointer;border-radius:6px;padding:3px 6px;margin-left:-6px}
#chat-title.editable:hover{background:var(--hover);color:var(--text)}
#chat-title .rename-input{font-size:14px;width:min(420px,60vw)}
.no-chats{padding:18px 10px;color:var(--text-3);font-size:13px}
#sb-bottom{border-top:1px solid var(--border);padding:8px;display:flex;flex-direction:column;gap:2px;padding-bottom:calc(8px + env(safe-area-inset-bottom))}
.sb-link{display:flex;align-items:center;gap:10px;padding:8px 10px;border-radius:8px;font-size:14px;color:var(--text-2);text-decoration:none;background:none;border:none;cursor:pointer;width:100%;text-align:left}
.sb-link:hover{background:var(--hover);color:var(--text)}
#backdrop{display:none}

/* Main */
#main{flex:1;display:flex;flex-direction:column;min-width:0;position:relative}
#header{display:flex;align-items:center;gap:6px;padding:8px 12px;padding-top:calc(8px + env(safe-area-inset-top));min-height:52px;flex-shrink:0}
#chat-title{font-size:14px;font-weight:500;color:var(--text-2);overflow:hidden;text-overflow:ellipsis;white-space:nowrap;min-width:0}
.spacer{flex:1}
#status{display:flex;align-items:center;gap:7px;font-size:12.5px;color:var(--text-3);padding:5px 10px;border-radius:999px;border:1px solid var(--border)}
.dot{width:7px;height:7px;border-radius:50%;flex-shrink:0;display:inline-block}
.online{background:var(--ok)}.offline{background:var(--err)}.checking{background:var(--warn)}

#scroll{flex:1;overflow-y:auto;scroll-behavior:auto}
#messages{max-width:780px;margin:0 auto;padding:8px 20px 24px;display:flex;flex-direction:column;gap:26px}
.msg{display:flex;gap:12px}
.msg.user{justify-content:flex-end}
.msg.user .bubble{max-width:78%;background:var(--muted);padding:10px 16px;border-radius:20px;white-space:pre-wrap}
.avatar{width:28px;height:28px;border-radius:8px;flex-shrink:0;margin-top:1px}
.mbody{flex:1;min-width:0;display:flex;flex-direction:column;gap:6px}
.meta{display:flex;align-items:center;gap:6px;flex-wrap:wrap;font-size:12.5px;min-height:28px}
.who{font-weight:600;color:var(--text);font-size:14px;margin-right:2px}
.badge{font-size:11.5px;padding:2px 8px;border-radius:999px;font-weight:500;display:inline-flex;align-items:center;gap:5px;color:var(--text-2);background:var(--muted)}
.badge::before{content:"";width:6px;height:6px;border-radius:50%;background:currentColor}
.b-local{color:var(--ok)}.b-claude{color:var(--warn)}.b-system{color:var(--text-3)}.b-error{color:var(--err)}
.stag{font-size:11.5px;padding:2px 9px;border-radius:999px;background:var(--accent-soft);color:var(--accent)}
.stag-ha{background:rgba(3,169,244,.14);color:#039be5;cursor:help}
.stag-ha::before{content:"⌂ "}
.stag-immich{background:rgba(250,41,33,.12);color:#e5534b;cursor:help}
.stag-immich::before{content:"▣ "}
.stag-svc{cursor:help}
.stag-files{background:rgba(120,120,120,.16);color:#8a8a8a}.stag-files::before{content:"▤ "}
.stag-paperless{background:rgba(23,84,31,.14);color:#2e9d48}.stag-paperless::before{content:"▧ "}
.stag-mealie{background:rgba(229,131,37,.14);color:#e58325}.stag-mealie::before{content:"◒ "}
.stag-kuma{background:rgba(92,221,139,.16);color:#2fb36a}.stag-kuma::before{content:"● "}
.stag-arr{background:rgba(53,197,244,.14);color:#2aa6d1}.stag-arr::before{content:"▶ "}
.stag-seerr{background:rgba(124,58,237,.14);color:#8b5cf6}.stag-seerr::before{content:"✚ "}
.stag-plex{background:rgba(229,160,13,.16);color:#c98b00}.stag-plex::before{content:"▶ "}
.stag-abs{background:rgba(141,110,99,.18);color:#a1887f}.stag-abs::before{content:"♫ "}
.stag-chats{background:rgba(96,125,139,.16);color:#78909c}.stag-chats::before{content:"↺ "}
.stag-memory{background:rgba(236,64,122,.13);color:#e0457b}.stag-memory::before{content:"✱ "}
.hint-p{font-size:12px;color:var(--text-3);line-height:1.5}
#mem-list{display:flex;flex-direction:column;gap:4px;max-height:220px;overflow-y:auto}
.mem-item{display:flex;align-items:center;gap:8px;padding:6px 6px 6px 10px;border:1px solid var(--border);border-radius:10px;font-size:13.5px}
.mem-text{flex:1;min-width:0;overflow-wrap:anywhere}
.mem-empty{font-size:12.5px;color:var(--text-3)}
.mem-add{display:flex;gap:8px}.mem-add input{flex:1;min-width:0}
.fallback{font-size:11.5px;color:var(--err)}
.bubble{font-size:15px;line-height:1.7;word-break:break-word;overflow-wrap:anywhere}
.msg.assistant .bubble{white-space:normal}
.bubble.error{color:var(--err)}
.bubble.system{color:var(--text-2);font-size:14px}
.actions{display:flex;align-items:center;gap:2px;opacity:0;transition:opacity .15s}
.msg:hover .actions,.msg.last .actions{opacity:1}
.actions .ibtn{width:30px;height:30px}
.actions svg.i{width:16px;height:16px}
.ts{font-size:12px;color:var(--text-3);margin-left:4px}
.typing{color:var(--text-3);font-size:14px;display:flex;align-items:center;gap:10px;max-width:780px;margin:0 auto;padding:0 20px 0 60px;width:100%}
.spinner{width:14px;height:14px;border:2px solid var(--border-strong);border-top-color:var(--text-2);border-radius:50%;animation:spin .7s linear infinite}
@keyframes spin{to{transform:rotate(360deg)}}

/* Markdown */
.bubble a{color:var(--accent);text-decoration:none}
.bubble a:hover{text-decoration:underline}
.bubble code{background:var(--muted);padding:2px 6px;border-radius:5px;font-family:ui-monospace,"JetBrains Mono",Menlo,Consolas,monospace;font-size:.86em}
.bubble pre{background:var(--muted);border:1px solid var(--border);padding:12px 14px;border-radius:10px;overflow-x:auto;margin:10px 0}
.bubble pre code{background:none;padding:0}
.bubble ul,.bubble ol{margin:8px 0;padding-left:24px}
.bubble li{margin:4px 0}
.bubble p{margin:0 0 10px}
.bubble p:last-child{margin-bottom:0}
.bubble h1,.bubble h2,.bubble h3{margin:16px 0 8px;line-height:1.35;letter-spacing:-.01em}
.bubble h1{font-size:1.35em}.bubble h2{font-size:1.2em}.bubble h3{font-size:1.05em}
.bubble blockquote{border-left:3px solid var(--border-strong);padding-left:12px;color:var(--text-2);margin:8px 0}
.bubble table{border-collapse:collapse;margin:10px 0;font-size:14px;display:block;overflow-x:auto}
.bubble th,.bubble td{border:1px solid var(--border);padding:6px 10px;text-align:left}
.bubble th{background:var(--muted);font-weight:600}
.bubble hr{border:none;border-top:1px solid var(--border);margin:14px 0}
.bubble img{max-width:220px;max-height:220px;border-radius:10px;margin:6px 8px 2px 0;border:1px solid var(--border);vertical-align:top}
.bubble .imm-grid{display:flex;flex-wrap:wrap;gap:10px;margin:8px 0}
.bubble a.imm-card{display:flex;flex-direction:column;align-items:flex-start;width:118px;text-decoration:none;color:var(--text-2);font-size:11px}
.bubble a.imm-card:hover .imm-thumb{outline:2px solid var(--accent);outline-offset:1px}
.bubble .imm-thumb{width:118px;height:118px;object-fit:cover;border-radius:10px;background:var(--muted);display:block;border:1px solid var(--border);margin:0}
.bubble .imm-name{margin-top:5px;line-height:1.3;word-break:break-word;color:var(--text-3)}

/* Composer */
#composer-wrap{flex-shrink:0;padding:0 20px calc(14px + env(safe-area-inset-bottom));display:flex;flex-direction:column;align-items:center}
#welcome{display:none;text-align:center;margin-bottom:26px}
#welcome .logo{width:44px;height:44px;border-radius:12px;margin:0 auto 16px}
#welcome h1{font-size:28px;font-weight:600;letter-spacing:-.02em}
#welcome p{color:var(--text-3);margin-top:8px;font-size:14px}
#composer{width:100%;max-width:780px;background:var(--surface);border:1px solid var(--border-strong);border-radius:22px;box-shadow:var(--shadow);padding:12px 12px 10px 16px;transition:border-color .15s}
#composer:focus-within{border-color:var(--text-3)}
#input{width:100%;background:none;border:none;outline:none;resize:none;font-size:15.5px;line-height:1.55;max-height:200px;padding:4px 4px 8px 0;display:block}
#input::placeholder{color:var(--text-3)}
.crow{display:flex;align-items:center;gap:6px}
.chip{display:inline-flex;align-items:center;gap:6px;height:32px;padding:0 11px;border-radius:999px;border:1px solid var(--border);font-size:13px;color:var(--text-2);cursor:pointer;user-select:none;background:none;white-space:nowrap}
.chip:hover{background:var(--hover);color:var(--text)}
.chip svg.i{width:15px;height:15px}
.chip input{display:none}
.chip:has(input:checked){background:var(--accent-soft);color:var(--accent);border-color:transparent}
.chip.claude:has(input:checked){background:#d9770618;color:var(--warn)}
.model-chip{position:relative;padding-right:28px;max-width:220px}
.model-chip::after{content:"";position:absolute;right:12px;top:12px;width:6px;height:6px;border-right:1.6px solid currentColor;border-bottom:1.6px solid currentColor;transform:rotate(45deg);opacity:.6;pointer-events:none}
#model-select{appearance:none;-webkit-appearance:none;background:none;border:none;outline:none;font-size:13px;color:inherit;cursor:pointer;max-width:170px;text-overflow:ellipsis}
#model-select option{color:#18181b;background:#fff}
#send{width:36px;height:36px;border-radius:50%;border:none;background:var(--primary);color:var(--primary-fg);display:inline-flex;align-items:center;justify-content:center;cursor:pointer;flex-shrink:0}
#send svg.i{stroke-width:2.2}
#send:disabled{opacity:.25;cursor:not-allowed}
.note{font-size:11.5px;color:var(--text-3);margin-top:8px;text-align:center}

/* Empty state: greeting + centred composer */
#main.empty #scroll{flex:0 0 auto;display:none}
#main.empty #composer-wrap{flex:1;justify-content:center;padding-bottom:calc(12vh + env(safe-area-inset-bottom))}
#main.empty #welcome{display:block}

/* Settings modal */
#settings{display:none;position:fixed;inset:0;z-index:200;background:rgba(0,0,0,.45);align-items:center;justify-content:center;padding:16px}
#settings.open{display:flex}
#help{display:none;position:fixed;inset:0;z-index:200;background:rgba(0,0,0,.45);align-items:center;justify-content:center;padding:16px}
#help.open{display:flex}
.help-intro{font-size:14px;color:var(--text-2);line-height:1.5}
#help-body{display:flex;flex-direction:column;gap:16px}
.help-sec h3{font-size:14.5px;font-weight:600;margin-bottom:4px;display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.help-sec p{font-size:13.5px;color:var(--text-2);line-height:1.5;margin-bottom:8px}
.help-tag{font-size:11px;font-weight:500;padding:1px 8px;border-radius:999px;background:var(--muted);color:var(--text-3)}
.help-ex{display:flex;flex-wrap:wrap;gap:6px}
.hx{font-size:13px;padding:6px 12px;border-radius:999px;border:1px solid var(--border);background:none;color:var(--text);cursor:pointer;text-align:left;line-height:1.35}
.hx:hover{background:var(--hover)}
.help-notes{font-size:13.5px;color:var(--text-2);line-height:1.55;padding-left:18px;display:flex;flex-direction:column;gap:6px}
.hn-local{color:var(--ok);font-weight:500}.hn-cloud{color:var(--warn);font-weight:500}
#welcome p a{color:var(--accent);text-decoration:none}#welcome p a:hover{text-decoration:underline}
.modal{background:var(--surface);border:1px solid var(--border);border-radius:16px;box-shadow:var(--shadow);width:100%;max-width:640px;max-height:90dvh;overflow-y:auto;padding:20px;display:flex;flex-direction:column;gap:16px}
.modal h2{font-size:17px;font-weight:600;display:flex;align-items:center}
.srow{display:flex;flex-direction:column;gap:6px}
.slabel{font-size:12.5px;font-weight:600;color:var(--text-2)}
.srow input,.srow textarea{width:100%;background:var(--bg);border:1px solid var(--border-strong);color:var(--text);padding:8px 12px;border-radius:10px;font-size:13px;font-family:ui-monospace,Menlo,Consolas,monospace;resize:vertical;outline:none}
.srow input:focus,.srow textarea:focus{border-color:var(--text-3)}
.mfoot{display:flex;gap:8px;justify-content:flex-end}
.sbtn{background:none;border:1px solid var(--border-strong);padding:8px 16px;border-radius:10px;cursor:pointer;font-size:13.5px;font-weight:500}
.sbtn:hover{background:var(--hover)}
.sbtn.primary{background:var(--primary);color:var(--primary-fg);border-color:var(--primary)}
.sbtn.primary:hover{opacity:.9}
.caps{display:flex;gap:6px;flex-wrap:wrap}
.cap{font-size:12px;padding:3px 10px;border-radius:999px}
.cap-ok{color:var(--ok);background:var(--muted)}
.cap-off{color:var(--text-3);background:var(--muted);text-decoration:line-through}
.hint{font-size:11.5px;color:var(--text-3);font-family:ui-monospace,Menlo,monospace;line-height:1.8;white-space:pre-wrap}

/* Mobile */
@media (max-width: 768px){
  #sidebar{position:fixed;left:0;top:0;bottom:0;z-index:150;margin-left:0;transform:translateX(-100%);width:84vw;max-width:300px;box-shadow:none}
  #sidebar.collapsed{margin-left:0}
  #sidebar.mobile-open{transform:none;box-shadow:var(--shadow)}
  #sidebar.mobile-open ~ #backdrop{display:block;position:fixed;inset:0;background:rgba(0,0,0,.4);z-index:140}
  #show-sidebar{display:inline-flex !important}
  #toggle-sidebar svg.panel{display:none}
  #messages{padding:4px 14px 20px;gap:22px}
  .msg.user .bubble{max-width:88%}
  .avatar{display:none}
  .typing{padding:0 14px}
  #composer-wrap{padding:0 10px calc(10px + env(safe-area-inset-bottom))}
  #composer{border-radius:20px;padding:10px 10px 8px 14px}
  #input{font-size:16px}
  .chip .lbl{display:none}
  .chip{padding:0 10px}
  .model-chip{max-width:150px;padding-right:26px}
  #model-select{max-width:92px}
  #status .st-text{display:none}
  #status{border:none;padding:5px}
  #welcome h1{font-size:23px}
  .actions{opacity:1}
  .note{display:none}
}
@media (min-width: 769px){ #toggle-sidebar svg.close{display:none} }
</style>
</head>
<body>

<div id="sidebar">
  <div id="sb-top">
    <div class="brand"><img class="logo" src="/favicon.svg" alt=""><span>HybridAI</span></div>
    <button class="ibtn" id="toggle-sidebar" title="Close sidebar">
      <svg class="i panel" viewBox="0 0 24 24"><rect x="3" y="3" width="18" height="18" rx="3"/><path d="M9 3v18"/></svg>
      <svg class="i close" viewBox="0 0 24 24"><path d="M18 6 6 18M6 6l12 12"/></svg>
    </button>
  </div>
  <button id="new-chat-btn">
    <svg class="i" viewBox="0 0 24 24"><path d="M12 3H5a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2v-7"/><path d="M18.4 2.6a2 2 0 0 1 2.9 2.9L12 14.8l-4 1 1-4z"/></svg>
    New chat
  </button>
  <div id="chat-list"></div>
  <div id="sb-bottom">
    <a class="sb-link" href="__DOCS_URL__" target="_blank" rel="noopener" id="docs-btn"__DOCS_HIDE__>
      <svg class="i" viewBox="0 0 24 24"><path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/></svg>Documents
    </a>
    <button class="sb-link" id="help-btn">
      <svg class="i" viewBox="0 0 24 24"><circle cx="12" cy="12" r="10"/><path d="M9.1 9a3 3 0 0 1 5.8 1c0 2-3 3-3 3M12 17h.01"/></svg>Help
    </button>
    <button class="sb-link" id="settings-btn">
      <svg class="i" viewBox="0 0 24 24"><path d="M4 21v-7M4 10V3M12 21v-9M12 8V3M20 21v-5M20 12V3M1 14h6M9 8h6M17 16h6"/></svg>Settings
    </button>
    <button class="sb-link" id="theme-btn"><span id="theme-icon"></span><span id="theme-label">Theme</span></button>
  </div>
</div>
<div id="backdrop"></div>

<div id="main" class="empty">
  <div id="header">
    <button class="ibtn" id="show-sidebar" style="display:none" title="Show sidebar">
      <svg class="i" viewBox="0 0 24 24"><path d="M4 6h16M4 12h16M4 18h16"/></svg>
    </button>
    <span id="chat-title">New chat</span>
    <div class="spacer"></div>
    <div id="status" title="Ollama status"><div class="dot checking" id="dot"></div><span class="st-text" id="status-text">Checking...</span></div>
    <button class="ibtn" id="refresh-btn" title="Re-check status">
      <svg class="i" viewBox="0 0 24 24"><path d="M21 12a9 9 0 1 1-2.6-6.4L21 8"/><path d="M21 3v5h-5"/></svg>
    </button>
  </div>

  <div id="scroll"><div id="messages"></div></div>

  <div id="composer-wrap">
    <div id="welcome">
      <img class="logo" src="/favicon.svg" alt="">
      <h1 id="greeting">How can I help?</h1>
      <p>Local models first &middot; Claude as fallback &middot; <a href="#" id="help-link">What can I do?</a></p>
    </div>
    <div id="composer">
      <textarea id="input" rows="1" placeholder="Ask anything..."></textarea>
      <div class="crow">
        <label class="chip model-chip" title="Model">
          <svg class="i" viewBox="0 0 24 24"><rect x="4" y="4" width="16" height="16" rx="3"/><path d="M9 9h6v6H9zM9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 14h3M1 9h3M1 14h3"/></svg>
          <select id="model-select"><option value="">Loading...</option></select>
        </label>
        <label class="chip" title="Tools: web search, home, photos, documents, media, memories. Off = the model answers from its own knowledge only">
          <input type="checkbox" id="web-cb" checked>
          <svg class="i" viewBox="0 0 24 24"><circle cx="12" cy="12" r="10"/><path d="M2 12h20M12 2a15 15 0 0 1 0 20M12 2a15 15 0 0 0 0 20"/></svg><span class="lbl">Tools</span>
        </label>
        <label class="chip claude" title="Force Claude">
          <input type="checkbox" id="cloud-cb">
          <svg class="i" viewBox="0 0 24 24"><path d="M17.5 19a4.5 4.5 0 0 0 .5-9h-1.3A7 7 0 1 0 4 16.3 4 4 0 0 0 7 19z"/></svg><span class="lbl">Claude</span>
        </label>
        <div class="spacer"></div>
        <button id="send" disabled title="Send">
          <svg class="i" viewBox="0 0 24 24"><path d="M12 19V5M5 12l7-7 7 7"/></svg>
        </button>
      </div>
    </div>
    <div class="note">Enter to send &middot; Shift+Enter for a new line</div>
  </div>
</div>

<div id="help">
  <div class="modal">
    <h2>What HybridAI can do<span class="spacer"></span><button class="ibtn" id="close-help" title="Close"><svg class="i" viewBox="0 0 24 24"><path d="M18 6 6 18M6 6l12 12"/></svg></button></h2>
    <p class="help-intro">Ask in plain English. HybridAI picks the right source itself, and each answer shows a tag for where the data came from. Tap an example to try it.</p>
    <div id="help-body"></div>
    <div class="help-sec">
      <h3>Good to know</h3>
      <ul class="help-notes">
        <li><b>Where answers come from:</b> the badge on each reply shows the model. <span class="hn-local">qwen3.8:27b &middot; local</span> means it ran on our own computer (__GPU_HOST__). <span class="hn-cloud">Claude &middot; cloud</span> means __GPU_HOST__ was off or busy and Claude answered over the internet.</li>
        <li><b>Privacy:</b> home data (Home Assistant, photos, files, documents, recipes, media, memories, past chats) is only used by the local model. Claude only ever gets web search, PubMed and weather.</li>
        <li><b>Tools switch:</b> the <b>Tools</b> chip under the message box turns all of the above on or off. Turn it off for a quick answer from the model's own knowledge.</li>
        <li><b>Look, don't touch:</b> HybridAI can read Home Assistant, Plex, Sonarr and the rest, but it can't switch, change, download or delete anything.</li>
        <li><b>Chats</b> are saved in the sidebar. Use the pencil to rename one or the bin to delete it. Memories are in <b>Settings</b>.</li>
        <li><b>When __GPU_HOST__ is off</b>, home data isn't available and answers come from Claude.</li>
      </ul>
    </div>
  </div>
</div>

<div id="settings">
  <div class="modal">
    <h2>Settings<span class="spacer"></span><button class="ibtn" id="close-settings" title="Close"><svg class="i" viewBox="0 0 24 24"><path d="M18 6 6 18M6 6l12 12"/></svg></button></h2>
    <div class="srow">
      <span class="slabel">Ollama endpoint</span>
      <input id="ep" value="__OLLAMA_ENDPOINT__" readonly>
    </div>
    <div class="srow">
      <span class="slabel">System prompt</span>
      <textarea id="sp" rows="9">You have several tools available:
- get_weather: current conditions and 24-hour forecast for any town/city. ALWAYS use this for weather questions, never web search.
- search_pubmed: peer-reviewed medical/research papers. Use for medicine, training and exercise science, supplements, peptides, physiology.
- search_tavily: aggregated, up-to-date web answers with sources. Use for shopping, product/hardware comparisons, travel, dining, and comparing deals or providers.
- search_brave: default general web search (news, current events, sport, Proxmox/infrastructure, cybersecurity, car repair). Returns rich extracted text - cite specific facts.
- search_exa: neural/semantic search for deep research and authoritative sources.
- ha_search_entities, ha_get_state, ha_get_history: READ-ONLY access to this home's Home Assistant (power, energy, solar, battery, heating, temperatures, plugs, doors, cameras). Use for any question about the house or its devices; search first to get the entity_id. You cannot switch or change anything.
- search_photos: search the family's own photo library by description (e.g. grey car, beach at sunset).
- list_files, search_files, grep_files, read_file: read local files at /mnt/storage (Nextcloud, Photos, Documents).
Prefer the most specific tool for the job. Use filesystem/photo tools for the family's own data; use web tools for current external information. For "right now" or "latest" questions, rely on the tool result, not prior knowledge - do not assume the current date or year. Cite sources.
Do not use LaTeX or $...$ / $$...$$ math delimiters. Write maths in plain text (e.g. 3x + 7 = 22, x = 5, 15 / 3 = 5).</textarea>
    </div>
    <div class="srow">
      <span class="slabel">Memories</span>
      <div class="hint-p">Facts HybridAI keeps for every chat. Say "remember that..." in a chat, or add one here. Never sent to Claude.</div>
      <div id="mem-list"></div>
      <div class="mem-add"><input id="mem-input" maxlength="300" placeholder="e.g. The dog is called Rex"><button class="sbtn" id="mem-add-btn">Add</button></div>
    </div>
    <div class="srow">
      <span class="slabel">Capabilities</span>
      <div class="caps" id="caps"></div>
      <div class="hint" id="hint"></div>
    </div>
    <div class="mfoot">
      <button class="sbtn" id="cancel-btn">Cancel</button>
      <button class="sbtn primary" id="apply-btn">Apply</button>
    </div>
  </div>
</div>

<script>
var busy = false;
var chatHistory = [];
var currentChatId = null;
var systemPrompt = document.getElementById('sp').value;

var mainEl   = document.getElementById('main');
var scrollEl = document.getElementById('scroll');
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
var titleEl  = document.getElementById('chat-title');

var ICON = {
  copy: '<svg class="i" viewBox="0 0 24 24"><rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>',
  check: '<svg class="i" viewBox="0 0 24 24"><path d="M20 6 9 17l-5-5"/></svg>',
  pencil: '<svg class="i" viewBox="0 0 24 24"><path d="M18.4 2.6a2 2 0 0 1 2.9 2.9L8 18.8l-4 1 1-4z"/><path d="M15 6l3 3"/></svg>',
  trash: '<svg class="i" viewBox="0 0 24 24"><path d="M3 6h18M8 6V4h8v2M6 6l1 14h10l1-14"/></svg>',
  sun: '<svg class="i" viewBox="0 0 24 24"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></svg>',
  moon: '<svg class="i" viewBox="0 0 24 24"><path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z"/></svg>',
  system: '<svg class="i" viewBox="0 0 24 24"><rect x="2" y="3" width="20" height="14" rx="2"/><path d="M8 21h8M12 17v4"/></svg>'
};

/* Theme: system -> light -> dark */
function applyTheme() {
  var t = localStorage.getItem('hl-theme') || 'system';
  if (t === 'system') document.documentElement.removeAttribute('data-theme');
  else document.documentElement.setAttribute('data-theme', t);
  document.getElementById('theme-icon').innerHTML = ICON[{system:'system', light:'sun', dark:'moon'}[t]];
  document.getElementById('theme-label').textContent = 'Theme: ' + t.charAt(0).toUpperCase() + t.slice(1);
  var bg = getComputedStyle(document.documentElement).getPropertyValue('--bg').trim();
  document.getElementById('theme-color').setAttribute('content', bg || '#151517');
}
document.getElementById('theme-btn').addEventListener('click', function() {
  var order = ['system','light','dark'];
  var t = localStorage.getItem('hl-theme') || 'system';
  localStorage.setItem('hl-theme', order[(order.indexOf(t) + 1) % 3]);
  applyTheme();
});
if (window.matchMedia) window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', applyTheme);
applyTheme();

function ts() {
  return new Date().toLocaleTimeString([], {hour:'2-digit', minute:'2-digit'});
}
function scrollDown() { scrollEl.scrollTop = scrollEl.scrollHeight; }
function setEmpty(on) { mainEl.classList.toggle('empty', !!on); }

function greet() {
  var h = new Date().getHours();
  document.getElementById('greeting').textContent =
    h < 5 ? 'Up late? How can I help?' : h < 12 ? 'Good morning' : h < 18 ? 'Good afternoon' : 'Good evening';
}

function groupLabel(unix) {
  if (!unix) return 'Older';
  var now = new Date();
  var start = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime() / 1000;
  if (unix >= start) return 'Today';
  if (unix >= start - 86400) return 'Yesterday';
  if (unix >= start - 6 * 86400) return 'Previous 7 days';
  if (unix >= start - 29 * 86400) return 'Previous 30 days';
  return 'Older';
}

function copyText(text, btn) {
  function done() { btn.innerHTML = ICON.check; setTimeout(function(){ btn.innerHTML = ICON.copy; }, 1500); }
  if (navigator.clipboard && window.isSecureContext) {
    navigator.clipboard.writeText(text).then(done);
  } else {
    var ta = document.createElement('textarea');
    ta.value = text; ta.style.position = 'fixed'; ta.style.opacity = '0';
    document.body.appendChild(ta); ta.focus(); ta.select();
    try { document.execCommand('copy'); done(); } catch (e) {}
    ta.remove();
  }
}

function markLast() {
  var all = msgEl.querySelectorAll('.msg.assistant');
  all.forEach(function(m){ m.classList.remove('last'); });
  if (all.length) all[all.length - 1].classList.add('last');
}

function addTags(el, searches) {
  if (!searches || !searches.length) return;
  var names = {search_brave:'Brave', search_ddg:'DDG', search_exa:'Exa', search_tavily:'Tavily', search_pubmed:'PubMed'};
  // local services: [label, css class]; matched by exact tool name, then by prefix
  var svc = {search_photos:['Immich','immich'], list_files:['Files','files'], search_files:['Files','files'],
             grep_files:['Files','files'], read_file:['Files','files'],
             media_upcoming:['Sonarr · Radarr','arr'], media_search:['Media library','arr'],
             media_requests:['Seerr','seerr'], plex_activity:['Plex','plex'], audiobooks:['Audiobookshelf','abs'],
             uptime_status:['Uptime Kuma','kuma'],
             search_chats:['Past chats','chats'], get_chat:['Past chats','chats'],
             remember:['Memory','memory'], forget:['Memory','memory']};
  var pre = [['ha_','Home Assistant','ha'], ['paperless_','Paperless','paperless'], ['mealie_','Mealie','mealie']];
  var groups = {}, order = [];
  searches.forEach(function(s) {
    if (!s.engine) return;
    var g = svc[s.engine];
    if (!g) pre.forEach(function(p) { if (!g && s.engine.indexOf(p[0]) === 0) g = [p[1], p[2]]; });
    if (g) {
      if (!groups[g[0]]) { groups[g[0]] = {cls: g[1], items: []}; order.push(g[0]); }
      groups[g[0]].items.push(s.query || s.engine);
      return;
    }
    if (s.engine.indexOf('search') === 0 && s.query) {
      var t = document.createElement('span'); t.className = 'stag';
      t.textContent = (names[s.engine] || s.engine) + ': ' + s.query; el.appendChild(t);
    }
  });
  order.forEach(function(label) {
    var g = groups[label], t = document.createElement('span');
    t.className = 'stag stag-svc stag-' + g.cls;
    t.textContent = label;
    t.title = label + ': ' + g.items.filter(function(v, i) { return g.items.indexOf(v) === i; }).join(', ');
    el.appendChild(t);
  });
}

function srcBadge(b, source, info) {
  var model = (info && info.model) || '';
  var fbl = {timeout:'local timed out', network:'local unreachable', error:'local error', local_error:'local error',
             offline:'PC off', override:'sent to Claude by you'};
  if (source === 'local') {
    b.className = 'badge b-local';
    b.textContent = (model || modelSel.value || 'local') + ' \u00b7 local';
    b.title = 'Generated on this network by Ollama' + (model ? ' (' + model + ')' : '');
  } else if (source === 'claude') {
    b.className = 'badge b-claude';
    b.textContent = 'Claude \u00b7 cloud';
    b.title = 'Generated by Claude over the internet' + (info && info.fallback ? ' (' + (fbl[info.fallback] || info.fallback) + ')' : '') +
              '. Home data tools are never sent to Claude.';
  } else if (source === 'system') { b.className = 'badge b-system'; b.textContent = 'System'; b.title = ''; }
  else if (source === 'unknown') {
    b.className = 'badge b-system'; b.textContent = 'not recorded';
    b.title = 'This reply was saved before HybridAI recorded which model answered';
  } else { b.className = 'badge b-error'; b.textContent = 'Error'; b.title = ''; }
}
function fmtTime(t) {
  if (!t) return ts();
  var d = new Date(t * 1000), now = new Date();
  var hm = d.toLocaleTimeString([], {hour:'2-digit', minute:'2-digit'});
  return d.toDateString() === now.toDateString() ? hm : d.toLocaleDateString([], {day:'numeric', month:'short'}) + ', ' + hm;
}

function addMsg(role, content, source, fallback, searches, info) {
  setEmpty(false);
  var w = document.createElement('div');
  w.className = 'msg ' + role;
  w._raw = content;

  if (role === 'user') {
    var ub = document.createElement('div');
    ub.className = 'bubble user';
    ub.textContent = content;
    w.appendChild(ub);
    msgEl.appendChild(w);
    scrollDown();
    return w;
  }

  var av = document.createElement('img');
  av.className = 'avatar'; av.src = '/favicon.svg'; av.alt = '';
  w.appendChild(av);
  var body = document.createElement('div');
  body.className = 'mbody';

  var meta = document.createElement('div');
  meta.className = 'meta';
  var who = document.createElement('span');
  who.className = 'who'; who.textContent = 'HybridAI';
  meta.appendChild(who);
  var b = document.createElement('span');
  srcBadge(b, source, info);
  meta.appendChild(b);
  addTags(meta, searches);
  if (fallback) {
    var n = document.createElement('span');
    n.className = 'fallback';
    var labels = {timeout:'local timed out', network:'local unreachable', error:'local error', offline:'local offline', override:'cloud override'};
    n.textContent = labels[fallback] || fallback;
    meta.appendChild(n);
  }
  body.appendChild(meta);

  var bub = document.createElement('div');
  bub.className = 'bubble ' + (source || 'system');
  renderInto(bub, content);
  body.appendChild(bub);

  var act = document.createElement('div');
  act.className = 'actions';
  var cb = document.createElement('button');
  cb.className = 'ibtn'; cb.title = 'Copy'; cb.innerHTML = ICON.copy;
  cb.addEventListener('click', function(){ copyText(w._raw || bub.innerText, cb); });
  act.appendChild(cb);
  var t2 = document.createElement('span');
  t2.className = 'ts'; t2.textContent = fmtTime(info && info.time);
  act.appendChild(t2);
  body.appendChild(act);

  w.appendChild(body);
  msgEl.appendChild(w);
  markLast();
  scrollDown();
  return w;
}

var typingEl = null;
function showTyping(label) {
  removeTyping();
  setEmpty(false);
  typingEl = document.createElement('div');
  typingEl.className = 'typing';
  typingEl.innerHTML = '<div class="spinner"></div><span></span>';
  typingEl.querySelector('span').textContent = label;
  msgEl.appendChild(typingEl);
  scrollDown();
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
        var preferred = d.default || '';
        var current = modelSel.value;
        d.models.sort(function(a,b){ return a===preferred?-1:b===preferred?1:0; });
        modelSel.innerHTML = d.models.map(function(m){return '<option value="'+escapeHtml(m)+'">'+escapeHtml(m)+'</option>';}).join('');
        if (current && d.models.indexOf(current) >= 0) modelSel.value = current;
      }
    } else {
      dotEl.className = 'dot offline';
      stEl.textContent = 'Ollama offline' + (d.claude ? ' - Claude active' : ' - no fallback');
      modelSel.innerHTML = '<option value="">No local models</option>';
    }
    document.getElementById('caps').innerHTML = [
      {l:'Ollama',ok:d.ollama_online},{l:'Brave',ok:d.brave},{l:'Exa',ok:d.exa},{l:'DDG',ok:d.ddg},{l:'Claude',ok:d.claude}
    ].filter(function(c){ return c.ok !== undefined; })
     .map(function(c){return '<span class="cap cap-'+(c.ok?'ok':'off')+'">'+c.l+'</span>';}).join('');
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
    var html = '', last = null;
    d.chats.forEach(function(c) {
      var g = groupLabel(c.updated);
      if (g !== last) { html += '<div class="grp">' + g + '</div>'; last = g; }
      var active = c.id === currentChatId ? ' active' : '';
      if (active && !titleEl.querySelector('input')) titleEl.textContent = c.title || 'Chat';
      html += '<div class="chat-item'+active+'" data-id="'+escapeHtml(c.id)+'" title="'+escapeHtml(c.title)+'">' +
        '<span class="chat-item-title">'+escapeHtml(c.title)+'</span>' +
        '<button class="chat-item-delete ren" data-ren="'+escapeHtml(c.id)+'" title="Rename">'+ICON.pencil+'</button>' +
        '<button class="chat-item-delete" data-del="'+escapeHtml(c.id)+'" title="Delete">'+ICON.trash+'</button>' +
      '</div>';
    });
    chatListEl.innerHTML = html;
    setTitleEditable();
  });
}

function escapeHtml(s) {
  return String(s == null ? '' : s).replace(/[&<>"']/g, function(c){return {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c];});
}

function loadChat(chatId) {
  fetch('/api/chat/' + chatId).then(function(r){return r.json();}).then(function(d) {
    if (d.error) return;
    currentChatId = d.id;
    chatHistory = d.messages || [];
    msgEl.innerHTML = '';
    titleEl.textContent = d.title || 'Chat';
    setEmpty(chatHistory.length === 0);
    var prevUser = '';
    chatHistory.forEach(function(m) {
      if (m.role === 'user') addMsg('user', m.content);
      else if (m.role === 'assistant') {
        if (m.meta) addMsg('assistant', m.content, m.meta.source, m.meta.fallback, m.meta.searches, m.meta);
        else {
          var inf = [];
          if ((m.content || '').indexOf('imm-grid') >= 0) inf.push({engine:'search_photos', query:(prevUser || 'photos').slice(0, 60)});
          addMsg('assistant', m.content, 'unknown', null, inf, null);
        }
      }
      if (m.role === 'user') prevUser = m.content;
    });
    loadChatList();
  });
}

function newChat() {
  currentChatId = null;
  chatHistory = [];
  msgEl.innerHTML = '';
  titleEl.textContent = 'New chat';
  setTitleEditable();
  greet();
  setEmpty(true);
  loadChatList();
  if (!isMobile()) inputEl.focus();
}

function renameChat(id, title) {
  return fetch('/api/chat/' + id, {method:'PATCH', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({title: title})}).then(function(r){ return r.json(); });
}
function inlineEdit(span, id) {
  var old = span.textContent;
  var inp = document.createElement('input');
  inp.className = 'rename-input'; inp.value = old; inp.maxLength = 120;
  span.textContent = ''; span.appendChild(inp);
  inp.focus(); inp.select();
  var done = false;
  function finish(save) {
    if (done) return; done = true;
    var v = inp.value.trim();
    if (save && v && v !== old) {
      renameChat(id, v).then(function(d) {
        if (d.renamed && id === currentChatId) titleEl.textContent = v;
        if (!d.renamed) titleEl.textContent = old;
        loadChatList();
      });
      span.textContent = v;
    } else { span.textContent = old; }
  }
  inp.addEventListener('click', function(e){ e.stopPropagation(); });
  inp.addEventListener('keydown', function(e) {
    if (e.key === 'Enter') { e.preventDefault(); finish(true); }
    else if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); finish(false); }
  });
  inp.addEventListener('blur', function(){ finish(true); });
}
titleEl.addEventListener('click', function() {
  if (currentChatId && !titleEl.querySelector('input')) inlineEdit(titleEl, currentChatId);
});
function setTitleEditable() { titleEl.classList.toggle('editable', !!currentChatId); titleEl.title = currentChatId ? 'Rename chat' : ''; }

function deleteChatItem(chatId) {
  if (!confirm('Delete this chat?')) return;
  fetch('/api/chat/' + chatId, {method:'DELETE'}).then(function(r){return r.json();}).then(function() {
    if (chatId === currentChatId) newChat();
    loadChatList();
  });
}

function renderInto(bub, raw) {
  if (window.marked && window.DOMPurify) {
    bub.innerHTML = DOMPurify.sanitize(marked.parse(raw || '', {breaks:true}), window.IMMICH_PURIFY);
    bub.querySelectorAll('a').forEach(function(a){ a.target='_blank'; a.rel='noopener'; });
  } else { bub.textContent = raw; }
}
function nearBottom() { return scrollEl.scrollHeight - scrollEl.scrollTop - scrollEl.clientHeight < 120; }
function updateBubble(wrap, raw) {
  var bub = wrap.querySelector('.bubble');
  wrap._raw = raw;
  if (bub) { var stick = nearBottom(); renderInto(bub, raw); if (stick) scrollDown(); }
}
function finalizeBubble(wrap, raw, meta) {
  var bub = wrap.querySelector('.bubble');
  wrap._raw = raw;
  if (bub) renderInto(bub, raw);
  var m = wrap.querySelector('.meta');
  if (m && meta) {
    var badge = m.querySelector('.badge');
    if (badge && meta.source) srcBadge(badge, meta.source, meta);
    if (meta.fallback) {
      var n = document.createElement('span'); n.className = 'fallback';
      var labels = {timeout:'local timed out', network:'local unreachable', error:'local error', offline:'local offline', override:'cloud override'};
      n.textContent = labels[meta.fallback] || meta.fallback; m.appendChild(n);
    }
    addTags(m, meta.searches);
  }
  scrollDown();
}

function doneSending() {
  loadChatList(); busy = false;
  sendBtn.disabled = !inputEl.value.trim();
  if (!isMobile()) inputEl.focus();
}

function send() {
  var text = inputEl.value.trim();
  if (!text || busy) return;
  busy = true; sendBtn.disabled = true;
  inputEl.value = ''; inputEl.style.height = 'auto';
  if (isMobile()) inputEl.blur();
  var model = modelSel.value;
  var forceCloud = cloudCb.checked;
  var webSearch = webCb.checked;
  chatHistory.push({role:'user', content:text});
  addMsg('user', text);
  if (!currentChatId) titleEl.textContent = text.length > 60 ? text.slice(0, 60) + '...' : text;
  showTyping(forceCloud ? 'Asking Claude...' : 'Thinking with ' + (model || 'local model') + '...');

  if (forceCloud) {
    fetch('/api/chat', {method:'POST', headers:{'Content-Type':'application/json'},
      body:JSON.stringify({messages:chatHistory, model:model, system:systemPrompt, force_cloud:true, web_search:webSearch, chat_id:currentChatId})})
    .then(function(r){return r.json();}).then(function(d){
      removeTyping();
      if (d.chat_id) currentChatId = d.chat_id;
      chatHistory.push({role:'assistant', content:d.content, meta:d.meta || null});
      addMsg('assistant', d.content, d.source, d.fallback, d.searches, d.meta);
      doneSending();
    }).catch(function(e){ removeTyping(); addMsg('assistant','Server error: '+e.message,'error'); busy=false; sendBtn.disabled=!inputEl.value.trim(); });
    return;
  }
  fetch('/api/chat/stream', {method:'POST', headers:{'Content-Type':'application/json'},
    body:JSON.stringify({messages:chatHistory, model:model, system:systemPrompt, web_search:webSearch, chat_id:currentChatId})})
  .then(function(response){
    var reader = response.body.getReader();
    var decoder = new TextDecoder();
    var buffer = '', wrap = null, raw = '';
    var meta = {source:'local', fallback:null, searches:[]};
    function pump() {
      return reader.read().then(function(res){
        if (res.done) { finish(); return; }
        buffer += decoder.decode(res.value, {stream:true});
        var parts = buffer.split('\\n\\n'); buffer = parts.pop();
        parts.forEach(function(block){
          var ev='', dat='';
          block.split('\\n').forEach(function(l){
            if (l.indexOf('event: ')===0) ev=l.slice(7);
            else if (l.indexOf('data: ')===0) dat=l.slice(6);
          });
          if (!ev) return;
          var parsed; try{parsed=JSON.parse(dat);}catch(e){parsed=dat;}
          if (ev==='status') { if (parsed) showTyping(parsed); else removeTyping(); }
          else if (ev==='token') {
            removeTyping();
            if (!wrap) wrap = addMsg('assistant','','local',null,[]);
            raw += parsed; updateBubble(wrap, raw);
          }
          else if (ev==='meta') { meta = parsed; }
          else if (ev==='end') { if (parsed && parsed.chat_id) currentChatId = parsed.chat_id; }
        });
        return pump();
      });
    }
    function finish() {
      removeTyping();
      if (raw) chatHistory.push({role:'assistant', content:raw, meta:(meta && meta.source) ? meta : null});
      if (wrap) finalizeBubble(wrap, raw, meta);
      else addMsg('assistant','(no response)','error');
      doneSending();
    }
    return pump();
  })
  .catch(function(e){ removeTyping(); addMsg('assistant','Stream error: '+e.message,'error'); busy=false; sendBtn.disabled=!inputEl.value.trim(); });
}

// Sidebar
function isMobile(){ return window.innerWidth <= 768; }
function closeMobileSidebar(){ sidebarEl.classList.remove('mobile-open'); }
document.getElementById('new-chat-btn').addEventListener('click', function(){ newChat(); closeMobileSidebar(); });
document.getElementById('toggle-sidebar').addEventListener('click', function() {
  if (isMobile()) { closeMobileSidebar(); }
  else { sidebarEl.classList.add('collapsed'); document.getElementById('show-sidebar').style.display = ''; }
});
document.getElementById('show-sidebar').addEventListener('click', function() {
  if (isMobile()) { sidebarEl.classList.add('mobile-open'); }
  else { sidebarEl.classList.remove('collapsed'); document.getElementById('show-sidebar').style.display = 'none'; }
});
document.getElementById('backdrop').addEventListener('click', closeMobileSidebar);

chatListEl.addEventListener('click', function(e) {
  if (e.target.closest('.rename-input')) return;
  var ren = e.target.closest('[data-ren]');
  if (ren) { e.stopPropagation(); inlineEdit(ren.closest('.chat-item').querySelector('.chat-item-title'), ren.dataset.ren); return; }
  var del = e.target.closest('[data-del]');
  if (del) { e.stopPropagation(); deleteChatItem(del.dataset.del); return; }
  var item = e.target.closest('.chat-item');
  if (item) { loadChat(item.dataset.id); closeMobileSidebar(); }
});

// Help
var HELP = [
  {t:'Ask anything', d:'General questions, explanations, writing, maths, ideas.', needs:[],
   ex:['Explain how a heat pump works in simple terms', 'Write a short birthday message for Granny']},
  {t:'Web, news and weather', d:'Up-to-date answers from the web, the weather forecast, and medical or fitness research from PubMed.',
   needs:['search_brave','search_tavily','search_exa','get_weather','search_pubmed'],
   ex:["What's the weather this weekend?", "What's in the news today?", 'What does the research say about creatine?']},
  {t:'Our home', d:'Read-only Home Assistant: power use, solar, battery, heating, temperatures, plugs and doors.',
   needs:['ha_search_entities'], tag:'Home Assistant',
   ex:['How much power is the house using right now?', 'Is the back door closed?', 'How warm is the living room?']},
  {t:'Photos', d:'Search the family photo library by describing what is in the picture. Results show thumbnails you can tap.',
   needs:['search_photos'], tag:'Immich',
   ex:['Show me pictures of our dog', 'Find photos from the beach']},
  {t:'Documents', d:'Search scanned letters, bills, warranties and insurance papers, and read what they say.',
   needs:['paperless_search'], tag:'Paperless',
   ex:['Find the boiler warranty', 'When does the car insurance renew?']},
  {t:'Files', d:'Find and read files on the home storage (Nextcloud, Documents).',
   needs:['search_files'], tag:'Files',
   ex:['Find any spreadsheets about the budget']},
  {t:'Recipes and meal plan', d:'Search our Mealie recipes, get ingredients and steps, and see the meal plan.',
   needs:['mealie_search_recipes'], tag:'Mealie',
   ex:['Find me a chicken recipe', "What's on the meal plan this week?"]},
  {t:'TV, films and audiobooks', d:"What's coming out, whether something is in our library, what's been requested, what's playing on Plex, and audiobooks.",
   needs:['media_upcoming','media_search','plex_activity','media_requests','audiobooks'], tag:'Sonarr, Radarr, Plex, Seerr, Audiobookshelf',
   ex:['What TV episodes are coming out this week?', 'Have we got Project Hail Mary?', "What's playing on Plex right now?", "What's been requested recently?"]},
  {t:'Is everything working?', d:'Checks every monitored homelab service in Uptime Kuma.',
   needs:['uptime_status'], tag:'Uptime Kuma',
   ex:['Is anything down?']},
  {t:'Memory', d:'Tell it to remember something and every future chat will know it. Ask it to forget, or manage the list in Settings.',
   needs:['remember'], tag:'Memory',
   ex:['Remember that the dog is called Rex', 'What do you remember about us?']},
  {t:'Past chats', d:'Ask about something from an earlier conversation and it will look it up.',
   needs:['search_chats'], tag:'Past chats',
   ex:['What did we talk about last time about the boiler?']}
];
var helpEl = document.getElementById('help');
var availableTools = null;
function renderHelp() {
  var html = '';
  HELP.forEach(function(sec) {
    var on = !sec.needs.length || !availableTools || sec.needs.some(function(n){ return availableTools.indexOf(n) >= 0; });
    if (!on) return;
    html += '<div class="help-sec"><h3>' + escapeHtml(sec.t) + (sec.tag ? ' <span class="help-tag">' + escapeHtml(sec.tag) + '</span>' : '') + '</h3>' +
            '<p>' + escapeHtml(sec.d) + '</p><div class="help-ex">' +
            sec.ex.map(function(e){ return '<button class="hx">' + escapeHtml(e) + '</button>'; }).join('') + '</div></div>';
  });
  document.getElementById('help-body').innerHTML = html;
}
function openHelp() {
  renderHelp(); helpEl.classList.add('open'); closeMobileSidebar();
  fetch('/api/status').then(function(r){return r.json();}).then(function(d){
    if (d.tools && d.tools.length) { availableTools = d.tools; renderHelp(); }
  }).catch(function(){});
}
function closeHelp(){ helpEl.classList.remove('open'); }
document.getElementById('help-btn').addEventListener('click', openHelp);
document.getElementById('help-link').addEventListener('click', function(e){ e.preventDefault(); openHelp(); });
document.getElementById('close-help').addEventListener('click', closeHelp);
helpEl.addEventListener('click', function(e) {
  if (e.target === helpEl) { closeHelp(); return; }
  var b = e.target.closest('.hx'); if (!b) return;
  inputEl.value = b.textContent;
  inputEl.dispatchEvent(new Event('input'));
  closeHelp();
  inputEl.focus();
});
document.addEventListener('keydown', function(e){ if (e.key === 'Escape') closeHelp(); });

// Settings
function openSettings(){ settingsEl.classList.add('open'); closeMobileSidebar(); loadMemories(); }
function loadMemories() {
  var el = document.getElementById('mem-list');
  fetch('/api/memories').then(function(r){return r.json();}).then(function(d) {
    var ms = d.memories || [];
    if (!ms.length) { el.innerHTML = '<div class="mem-empty">No memories yet</div>'; return; }
    el.innerHTML = ms.map(function(m) {
      return '<div class="mem-item"><span class="mem-text">' + escapeHtml(m.text) + '</span>' +
             '<button class="ibtn mem-del" data-mid="' + escapeHtml(m.id) + '" title="Delete">' + ICON.trash + '</button></div>';
    }).join('');
  }).catch(function(){ el.innerHTML = '<div class="mem-empty">Could not load memories</div>'; });
}
document.getElementById('mem-list').addEventListener('click', function(e) {
  var b = e.target.closest('.mem-del'); if (!b) return;
  fetch('/api/memories/' + encodeURIComponent(b.dataset.mid), {method:'DELETE'}).then(loadMemories);
});
function addMemory() {
  var inp = document.getElementById('mem-input'), t = inp.value.trim();
  if (!t) return;
  fetch('/api/memories', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({text:t})})
    .then(function(r){return r.json();}).then(function(d){ if (d.error) alert(d.error); else inp.value = ''; loadMemories(); });
}
document.getElementById('mem-add-btn').addEventListener('click', addMemory);
document.getElementById('mem-input').addEventListener('keydown', function(e){ if (e.key === 'Enter') { e.preventDefault(); addMemory(); } });
function closeSettings(){ settingsEl.classList.remove('open'); }
document.getElementById('settings-btn').addEventListener('click', openSettings);
document.getElementById('cancel-btn').addEventListener('click', function(){ document.getElementById('sp').value = systemPrompt; closeSettings(); });
document.getElementById('close-settings').addEventListener('click', closeSettings);
settingsEl.addEventListener('click', function(e){ if (e.target === settingsEl) closeSettings(); });
document.addEventListener('keydown', function(e){ if (e.key === 'Escape') { closeSettings(); closeMobileSidebar(); } });
document.getElementById('apply-btn').addEventListener('click', function() {
  systemPrompt = document.getElementById('sp').value.trim();
  closeSettings();
  checkStatus();
});
document.getElementById('refresh-btn').addEventListener('click', checkStatus);
sendBtn.addEventListener('click', send);

// Composer
inputEl.addEventListener('keydown', function(e) {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing && !isMobile()) { e.preventDefault(); send(); }
});
inputEl.addEventListener('input', function() {
  sendBtn.disabled = !inputEl.value.trim() || busy;
  inputEl.style.height = 'auto';
  inputEl.style.height = Math.min(inputEl.scrollHeight, 200) + 'px';
});

// Init
if ('serviceWorker' in navigator) { navigator.serviceWorker.register('/sw.js').catch(function(){}); }
if (isMobile()) document.getElementById('show-sidebar').style.display = '';
newChat();
checkStatus();
setInterval(checkStatus, 30000);
</script>
</body>
</html>"""


MANIFEST = json.dumps({
    "name": "Hybrid LLM Chat",
    "short_name": "HybridAI",
    "description": "Local-first AI assistant with web search and Claude fallback",
    "start_url": "/",
    "display": "standalone",
    "background_color": "#0d1117",
    "theme_color": "#0d1117",
    "icons": [
        {"src": "/icon-192.png", "sizes": "192x192", "type": "image/png"},
        {"src": "/icon-512.png", "sizes": "512x512", "type": "image/png"}
    ]
})

SERVICE_WORKER = """
self.addEventListener('install', function(e) { self.skipWaiting(); });
self.addEventListener('activate', function(e) { e.waitUntil(clients.claim()); });
self.addEventListener('fetch', function(e) {
  // Network-first for everything (chat needs live data)
  e.respondWith(fetch(e.request).catch(function() {
    return new Response('Offline - hybrid chat needs a connection to the server.',
      {headers: {'Content-Type': 'text/plain'}});
  }));
});
"""

def make_icon_png(size):
    """Generate a simple PNG icon at runtime using raw bytes - a dark rounded square with 'AI' text.
    To avoid PIL dependency, we serve a pre-baked minimal PNG."""
    # Minimal approach: serve an SVG-rendered-as-png isn't possible without PIL.
    # Instead serve SVG with png mime won't work on all launchers.
    # Practical fallback: generate with PIL if available, else a solid colour PNG.
    try:
        from PIL import Image, ImageDraw, ImageFont
        img = Image.new("RGB", (size, size), "#0d1117")
        d = ImageDraw.Draw(img)
        # Rounded-ish border accent
        d.rectangle([4, 4, size-5, size-5], outline="#58a6ff", width=max(2, size//48))
        # Text
        text = "AI"
        try:
            font = ImageFont.truetype("/usr/share/fonts/google-noto/NotoSans-Bold.ttf", size//2)
        except Exception:
            font = ImageFont.load_default()
        bbox = d.textbbox((0, 0), text, font=font)
        tw, th = bbox[2]-bbox[0], bbox[3]-bbox[1]
        d.text(((size-tw)/2 - bbox[0], (size-th)/2 - bbox[1]), text, fill="#58a6ff", font=font)
        import io
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()
    except ImportError:
        # 1x1 dark pixel PNG as ultimate fallback (still valid for install)
        import base64
        return base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==")

STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")

def load_static(name, fallback=None):
    try:
        with open(os.path.join(STATIC_DIR, name), "rb") as f:
            return f.read()
    except OSError:
        return fallback() if fallback else None

ICON_192 = load_static("icon-192.png", lambda: make_icon_png(192))
ICON_512 = load_static("icon-512.png", lambda: make_icon_png(512))
ICON_SVG = load_static("favicon.svg")
ICON_32 = load_static("icon-32.png", lambda: ICON_192)
ICON_APPLE = load_static("apple-touch-icon.png", lambda: ICON_192)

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
            body = (HTML.replace('__DOCS_URL__', DOCS_URL or '#')
                        .replace('__DOCS_HIDE__', '' if DOCS_URL else ' hidden')
                        .replace('__OLLAMA_ENDPOINT__', OLLAMA_ENDPOINT)
                        .replace('__GPU_HOST__', GPU_HOST_LABEL)).encode('utf-8', errors='ignore')
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", len(body))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/manifest.json":
            body = MANIFEST.encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/manifest+json")
            self.send_header("Content-Length", len(body))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/sw.js":
            body = SERVICE_WORKER.encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/javascript")
            self.send_header("Content-Length", len(body))
            self.end_headers()
            self.wfile.write(body)
        elif self.path in ("/favicon.svg", "/favicon-32.png", "/favicon.ico", "/apple-touch-icon.png") and (ICON_SVG or self.path != "/favicon.svg"):
            if self.path == "/favicon.svg":
                body, ctype = ICON_SVG, "image/svg+xml"
            elif self.path == "/apple-touch-icon.png":
                body, ctype = ICON_APPLE, "image/png"
            else:
                body, ctype = ICON_32, "image/png"
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", len(body))
            self.send_header("Cache-Control", "public, max-age=86400")
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/icon-192.png":
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", len(ICON_192))
            self.end_headers()
            self.wfile.write(ICON_192)
        elif self.path == "/icon-512.png":
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", len(ICON_512))
            self.end_headers()
            self.wfile.write(ICON_512)
        elif self.path.startswith("/photo-thumb/"):
            asset_id = self.path.split("/photo-thumb/", 1)[1].split("?")[0]
            if not IMMICH_URL or not IMMICH_API_KEY:
                self.send_response(503); self.end_headers(); return
            try:
                size = "thumbnail"
                if "size=" in self.path:
                    size = self.path.split("size=", 1)[1].split("&")[0] or "thumbnail"
                if size not in ("thumbnail", "preview"):
                    size = "thumbnail"
                turl = f"{IMMICH_URL}/api/assets/{asset_id}/thumbnail?size={size}"
                treq = urllib.request.Request(turl, headers={"x-api-key": IMMICH_API_KEY})
                with urllib.request.urlopen(treq, timeout=15) as tr:
                    img   = tr.read()
                    ctype = tr.headers.get("Content-Type", "")
                if not ctype.startswith("image/"):
                    snippet = img[:200].decode("utf-8", "replace")
                    print(f"  thumb non-image {asset_id}: ctype={ctype!r} body={snippet!r}", flush=True)
                    self.send_response(502); self.end_headers(); return
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(img)))
                self.send_header("Cache-Control", "max-age=3600")
                self.end_headers()
                self.wfile.write(img)
            except urllib.error.HTTPError as e:
                print(f"  thumb HTTP {e.code} {asset_id}: {e.reason}", flush=True)
                self.send_response(502); self.end_headers()
            except Exception as e:
                print(f"  thumb error {asset_id}: {e}", flush=True)
                self.send_response(502); self.end_headers()
            return
        elif self.path == "/api/status":
            models = get_ollama_models()
            self.send_json(200, {"ollama_online": models is not None, "models": models or [], "default": DEFAULT_MODEL, "tools": [t["function"]["name"] for t in build_tools()], "brave": bool(BRAVE_API_KEY), "exa": bool(EXA_API_KEY), "ddg": DDG_AVAILABLE, "claude": bool(ANTHROPIC_API_KEY)})
        elif self.path == "/api/chats":
            self.send_json(200, {"chats": list_chats()})
        elif self.path == "/api/memories":
            self.send_json(200, {"memories": chat_memory.list_memories()})
        elif self.path.startswith("/api/chat/"):
            cid = self.path.split("/")[-1]
            chat = load_chat(cid)
            if chat: self.send_json(200, chat)
            else: self.send_json(404, {"error":"Not found"})
        else:
            self.send_response(404); self.end_headers()

    def do_DELETE(self):
        if self.path.startswith("/api/memories/"):
            self.send_json(200, {"deleted": chat_memory.delete_memory(self.path.split("/")[-1])})
        elif self.path.startswith("/api/chat/"):
            cid = self.path.split("/")[-1]
            self.send_json(200, {"deleted": delete_chat(cid)})
        else:
            self.send_response(404); self.end_headers()

    def do_PATCH(self):
        if self.path.startswith("/api/chat/"):
            cid = self.path.split("/")[-1]
            try:
                length = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(length) or b"{}")
            except Exception:
                self.send_json(400, {"error": "Bad request"}); return
            ok = rename_chat(cid, body.get("title", ""))
            self.send_json(200 if ok else 404, {"renamed": ok})
        else:
            self.send_response(404); self.end_headers()

    def handle_stream(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length))
        saved_msgs = body.get("messages", [])
        messages   = model_msgs(saved_msgs)
        model      = body.get("model", DEFAULT_MODEL)
        system     = body.get("system", "")
        web_search = body.get("web_search", True)
        chat_id    = body.get("chat_id") or uuid.uuid4().hex[:12]
        meta       = None
        chat_memory.CURRENT.chat_id = chat_id
        system_local = chat_memory.with_memories(system)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        NL = chr(10)
        def emit(event, payload):
            self.wfile.write(("event: " + event + NL + "data: " + json.dumps(payload) + NL + NL).encode())
            self.wfile.flush()
        full_content, searches = "", []
        try:
            models = get_ollama_models()
            if not models:
                emit("status", "Querying Claude API...")
                result = call_claude(messages, system)
                full_content = result.get("content","")
                emit("token", full_content)
                meta = reply_meta("claude", CLAUDE_MODEL, "offline", result.get("searches"))
                emit("meta", meta)
            else:
                if model not in models: model = DEFAULT_MODEL if DEFAULT_MODEL in models else models[0]
                attempts = [model]
                if FALLBACK_MODEL and FALLBACK_MODEL != model and FALLBACK_MODEL in models:
                    attempts.append(FALLBACK_MODEL)
                finished = False
                for m in attempts:
                    print("  [stream] Ollama (" + m + ") web_search=" + str(web_search), flush=True)
                    try:
                        for ev in call_ollama_stream(m, messages, system_local, use_tools=web_search):
                            if ev[0] == "status": emit("status", ev[1])
                            elif ev[0] == "token":
                                full_content += ev[1]; emit("token", ev[1])
                            elif ev[0] == "done":
                                if not full_content and str(ev[1]).startswith("[stream error:"):
                                    raise RuntimeError(str(ev[1]))
                                full_content = ev[1]
                                searches = ev[2] if len(ev) > 2 else []
                                meta = reply_meta("local", m, None, searches)
                                emit("meta", meta)
                                finished = True
                        if finished: break
                    except (BrokenPipeError, ConnectionResetError):
                        raise
                    except Exception as e:
                        if full_content: raise
                        print("  [stream] model " + m + " failed: " + str(e) + " - trying next", flush=True)
                if not finished and not full_content:
                    emit("status", "Querying Claude API...")
                    result = call_claude(messages, system)
                    full_content = result.get("content","")
                    emit("token", full_content)
                    meta = reply_meta("claude", CLAUDE_MODEL, "local_error", result.get("searches"))
                    emit("meta", meta)
        except (BrokenPipeError, ConnectionResetError):
            print("  [stream] client disconnected", flush=True); return
        except Exception as e:
            print("  [stream] error: " + str(e), flush=True)
            try: emit("token", " [Error: " + str(e) + "]")
            except: pass
        try:
            save_chat(chat_id, saved_msgs + [{"role":"assistant","content":full_content,"meta":meta}])
            print("  [stream] Saved chat: " + chat_id, flush=True)
        except Exception as e:
            print("  [stream] Save failed: " + str(e), flush=True)
        try: emit("end", {"chat_id": chat_id})
        except: pass

    def do_POST(self):
        if self.path == "/api/chat/stream":
            return self.handle_stream()
        if self.path == "/api/memories":
            try:
                length = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(length) or b"{}")
            except Exception:
                self.send_json(400, {"error": "Bad request"}); return
            r = chat_memory.add_memory(body.get("text", ""), "settings")
            self.send_json(400 if "error" in r else 200, r); return
        if self.path != "/api/chat":
            self.send_response(404); self.end_headers(); return
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length))
        saved_msgs  = body.get("messages", [])
        messages    = model_msgs(saved_msgs)
        model       = body.get("model", DEFAULT_MODEL)
        system      = body.get("system", "")
        force_cloud = body.get("force_cloud", False)
        web_search  = body.get("web_search",  True)
        chat_id     = body.get("chat_id") or uuid.uuid4().hex[:12]
        chat_memory.CURRENT.chat_id = chat_id
        system_local = chat_memory.with_memories(system)

        result, fallback = None, None
        if not force_cloud:
            models = get_ollama_models()
            if models:
                if model not in models: model = DEFAULT_MODEL if DEFAULT_MODEL in models else models[0]
                print(f"  Ollama ({model}) web_search={web_search}", flush=True)
                result = call_ollama(model, messages, system_local, use_tools=web_search)
                if not result["ok"] and FALLBACK_MODEL and FALLBACK_MODEL != model and FALLBACK_MODEL in models:
                    print(f"  Fallback model retry: {FALLBACK_MODEL} (reason: {result.get('reason','error')})", flush=True)
                    result = call_ollama(FALLBACK_MODEL, messages, system_local, use_tools=web_search)
                    if result["ok"]: model = FALLBACK_MODEL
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
            src = result.get("source","unknown")
            meta = reply_meta(src, CLAUDE_MODEL if src == "claude" else model, fallback, result.get("searches",[]))
            full = saved_msgs + [{"role":"assistant","content":result["content"],"meta":meta}]
            try:
                save_chat(chat_id, full)
                print(f"  Saved chat: {chat_id}", flush=True)
            except Exception as e:
                print(f"  Save failed: {e}", flush=True)
            self.send_json(200, {"chat_id": chat_id, "content":result["content"],"source":src,"fallback":fallback,"searches":result.get("searches",[]),"meta":meta})

if __name__ == "__main__":
    print(f"\\n  Hybrid LLM Chat v2")
    print(f"  -----------------------------------------")
    print(f"  Ollama    : {OLLAMA_ENDPOINT} (timeout {OLLAMA_TIMEOUT}s)")
    print(f"  Default   : {DEFAULT_MODEL}")
    print(f"  Brave     : {'YES' if BRAVE_API_KEY else 'NOT SET'}")
    print(f"  Exa       : {'YES' if EXA_API_KEY else 'NOT SET'}")
    print(f"  DDG       : {'YES' if DDG_AVAILABLE else 'NOT SET'}")
    print(f"  Claude    : {'YES' if ANTHROPIC_API_KEY else 'NOT SET'}")
    print(f"  Chats dir : {CHAT_DIR}")
    print(f"  -----------------------------------------")
    print(f"  http://localhost:{PORT}\\n")
    server = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\\n  Stopped.")
