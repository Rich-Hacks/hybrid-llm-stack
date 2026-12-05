"""Read-only tools for local homelab services (Paperless, Mealie, Uptime Kuma,
Sonarr, Radarr, Seerr, Plex, Audiobookshelf).

Rules:
- GET requests only: nothing here can change anything in any service.
- Each service's tools are offered only when its URL and key are set (see .env.example).
- None of these tools is ever offered to the Claude fallback (see server.py
  CLOUD_TOOLS), so this data stays on the LAN.
"""
import json, os, re, time, urllib.request, urllib.parse, urllib.error

def _env(k, d=""): return os.environ.get(k, d).strip().rstrip("/")

PAPERLESS_URL   = _env("PAPERLESS_URL")
PAPERLESS_TOKEN = _env("PAPERLESS_TOKEN")
PAPERLESS_LINK  = _env("PAPERLESS_LINK_BASE", PAPERLESS_URL)
MEALIE_URL      = _env("MEALIE_URL")
MEALIE_TOKEN    = _env("MEALIE_TOKEN")
MEALIE_LINK     = _env("MEALIE_LINK_BASE", MEALIE_URL)
KUMA_URL        = _env("UPTIME_KUMA_URL")
KUMA_KEY        = _env("UPTIME_KUMA_KEY")
SONARR_URL      = _env("SONARR_URL")
SONARR_KEY      = _env("SONARR_KEY")
RADARR_URL      = _env("RADARR_URL")
RADARR_KEY      = _env("RADARR_KEY")
SEERR_URL       = _env("SEERR_URL")
SEERR_KEY       = _env("SEERR_KEY")
PLEX_URL        = _env("PLEX_URL")
PLEX_TOKEN      = _env("PLEX_TOKEN")
ABS_URL         = _env("ABS_URL")
ABS_TOKEN       = _env("ABS_TOKEN")

# A service is only switched on when both its URL and its key are set.
if not PAPERLESS_URL: PAPERLESS_TOKEN = ""
if not MEALIE_URL:    MEALIE_TOKEN = ""
if not KUMA_URL:      KUMA_KEY = ""
if not SONARR_URL:    SONARR_KEY = ""
if not RADARR_URL:    RADARR_KEY = ""
if not SEERR_URL:     SEERR_KEY = ""
if not PLEX_URL:      PLEX_TOKEN = ""
if not ABS_URL:       ABS_TOKEN = ""

MAX_TEXT = 6000   # cap on document text returned to the model

def _get(url, headers=None, timeout=15, raw=False):
    h = {"Accept": "application/json"}
    h.update(headers or {})
    req = urllib.request.Request(url, headers=h, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = r.read()
    return body.decode("utf-8", "replace") if raw else json.loads(body)

def _err(svc, e):
    if isinstance(e, urllib.error.HTTPError):
        if e.code in (401, 403):
            return [{"error": "%s rejected the API key (HTTP %s)" % (svc, e.code)}]
        return [{"error": "%s error HTTP %s" % (svc, e.code)}]
    return [{"error": "%s unreachable: %s" % (svc, e)}]

def _clip(s, n):
    s = re.sub(r"\s+", " ", str(s or "")).strip()
    return s if len(s) <= n else s[:n] + "..."

def _q(s): return urllib.parse.quote(str(s))

# ── Paperless-ngx ─────────────────────────────────────────────────────────
_PL_NAMES = {"t": 0.0}

def _pl(path, **kw):
    return _get(PAPERLESS_URL + path, {"Authorization": "Token " + PAPERLESS_TOKEN}, **kw)

def _pl_names():
    if time.time() - _PL_NAMES["t"] > 600:
        for kind in ("correspondents", "document_types", "tags"):
            d = _pl("/api/%s/?page_size=1000" % kind)
            _PL_NAMES[kind] = {x["id"]: x["name"] for x in d.get("results", [])}
        _PL_NAMES["t"] = time.time()
    return _PL_NAMES

def _pl_brief(d, names):
    out = {"id": d["id"], "title": d.get("title"), "created": (d.get("created") or "")[:10],
           "correspondent": names["correspondents"].get(d.get("correspondent")),
           "type": names["document_types"].get(d.get("document_type")),
           "tags": [names["tags"].get(t) for t in d.get("tags", []) if t in names["tags"]],
           "link": "%s/documents/%s/details" % (PAPERLESS_LINK, d["id"])}
    hit = d.get("__search_hit__") or {}
    if hit.get("highlights"):
        out["match"] = _clip(re.sub(r"<[^>]+>", "", hit["highlights"]), 300)
    return out

def paperless_search(query, count=10):
    try:
        names = _pl_names()
        count = max(1, min(int(count or 10), 25))
        d = _pl("/api/documents/?query=%s&page_size=%d" % (_q(query), count))
        res = [_pl_brief(x, names) for x in d.get("results", [])]
        return {"total": d.get("count", len(res)), "documents": res} if res else \
               [{"error": "No Paperless documents matched %r" % query}]
    except Exception as e:
        return _err("Paperless", e)

def paperless_get_document(doc_id):
    try:
        doc_id = int(doc_id)
        names = _pl_names()
        d = _pl("/api/documents/%d/" % doc_id)
        out = _pl_brief(d, names)
        text = d.get("content") or ""
        out["content"] = text[:MAX_TEXT] + ("... [truncated]" if len(text) > MAX_TEXT else "")
        return out
    except (TypeError, ValueError):
        return [{"error": "Document id must be a number from paperless_search"}]
    except Exception as e:
        return _err("Paperless", e)

# ── Mealie ────────────────────────────────────────────────────────────────
_ML = {"group": None}

def _ml(path, **kw):
    return _get(MEALIE_URL + path, {"Authorization": "Bearer " + MEALIE_TOKEN}, **kw)

def _ml_link(slug):
    if _ML["group"] is None:
        try: _ML["group"] = _ml("/api/users/self").get("groupSlug") or ""
        except Exception: _ML["group"] = ""
    g = _ML["group"]
    return "%s/g/%s/r/%s" % (MEALIE_LINK, g, slug) if g else "%s/recipe/%s" % (MEALIE_LINK, slug)

def mealie_search_recipes(query="", count=10):
    try:
        count = max(1, min(int(count or 10), 30))
        d = _ml("/api/recipes?search=%s&perPage=%d&page=1&orderBy=name&orderDirection=asc" % (_q(query), count))
        res = [{"name": r.get("name"), "slug": r.get("slug"),
                "description": _clip(r.get("description"), 160),
                "total_time": r.get("totalTime"), "link": _ml_link(r.get("slug"))}
               for r in d.get("items", [])]
        return {"total": d.get("total", len(res)), "recipes": res} if res else \
               [{"error": "No Mealie recipes matched %r" % query}]
    except Exception as e:
        return _err("Mealie", e)

def mealie_get_recipe(slug):
    if not re.fullmatch(r"[a-z0-9-]{1,200}", str(slug or "")):
        return [{"error": "Use the slug from mealie_search_recipes"}]
    try:
        r = _ml("/api/recipes/" + slug)
        return {"name": r.get("name"), "servings": r.get("recipeYield") or r.get("recipeServings"),
                "prep_time": r.get("prepTime"), "cook_time": r.get("performTime"),
                "total_time": r.get("totalTime"),
                "ingredients": [i.get("display") or i.get("note") or i.get("originalText")
                                for i in r.get("recipeIngredient", [])],
                "steps": [_clip(s.get("text"), 600) for s in r.get("recipeInstructions", [])],
                "link": _ml_link(slug)}
    except Exception as e:
        return _err("Mealie", e)

def mealie_meal_plan(days=7):
    try:
        days = max(1, min(int(days or 7), 31))
        start = time.strftime("%Y-%m-%d")
        end = time.strftime("%Y-%m-%d", time.localtime(time.time() + (days - 1) * 86400))
        d = _ml("/api/households/mealplans?start_date=%s&end_date=%s&perPage=100" % (start, end))
        res = [{"date": m.get("date"), "meal": m.get("entryType"),
                "recipe": (m.get("recipe") or {}).get("name") or m.get("title"),
                "note": _clip(m.get("text"), 120) or None} for m in d.get("items", [])]
        res.sort(key=lambda x: (x["date"] or "", x["meal"] or ""))
        return {"from": start, "to": end, "entries": res} if res else \
               [{"error": "Nothing on the Mealie meal plan from %s to %s" % (start, end)}]
    except Exception as e:
        return _err("Mealie", e)

# ── Uptime Kuma (/metrics with an API key: read-only by design) ───────────
_KUMA_STATUS = {"0": "DOWN", "1": "up", "2": "pending", "3": "maintenance"}

def uptime_status(only_problems=False):
    import base64
    try:
        auth = base64.b64encode((":" + KUMA_KEY).encode()).decode()
        txt = _get(KUMA_URL + "/metrics", {"Authorization": "Basic " + auth, "Accept": "text/plain"}, raw=True)
        mons = {}
        for line in txt.splitlines():
            m = re.match(r'(monitor_status|monitor_response_time|monitor_cert_days_remaining)\{([^}]*)\}\s+(\S+)', line)
            if not m: continue
            labels = dict(re.findall(r'(\w+)="([^"]*)"', m.group(2)))
            name = labels.get("monitor_name", "?")
            e = mons.setdefault(name, {"name": name})
            if m.group(1) == "monitor_status":
                e["status"] = _KUMA_STATUS.get(m.group(3), m.group(3))
            elif m.group(1) == "monitor_response_time":
                try: e["response_ms"] = round(float(m.group(3)))
                except ValueError: pass
            else:
                try:
                    days = int(float(m.group(3)))
                    if days < 30: e["cert_days_left"] = days
                except ValueError: pass
        rows = sorted(mons.values(), key=lambda e: (e.get("status") == "up", e["name"].lower()))
        bad = [e for e in rows if e.get("status") != "up"]
        out = {"monitors": len(rows), "up": len(rows) - len(bad), "not_up": bad}
        if not only_problems: out["all"] = rows
        return out
    except Exception as e:
        return _err("Uptime Kuma", e)

# ── Sonarr / Radarr / Plex / Seerr ────────────────────────────────────────
def _arr(url, key, path):
    return _get(url + path, {"X-Api-Key": key})

def media_upcoming(days=7):
    days = max(1, min(int(days or 7), 60))
    start = time.strftime("%Y-%m-%dT00:00:00Z", time.gmtime())
    end = time.strftime("%Y-%m-%dT23:59:59Z", time.gmtime(time.time() + days * 86400))
    out = {"days": days}
    if SONARR_KEY:
        try:
            eps = _arr(SONARR_URL, SONARR_KEY, "/api/v3/calendar?start=%s&end=%s&includeSeries=true" % (start, end))
            out["tv_episodes"] = [{"series": (e.get("series") or {}).get("title"),
                                   "episode": "S%02dE%02d" % (e.get("seasonNumber", 0), e.get("episodeNumber", 0)),
                                   "title": e.get("title"), "airs": e.get("airDateUtc"),
                                   "downloaded": e.get("hasFile", False)} for e in eps][:60]
        except Exception as e:
            out["tv_error"] = _err("Sonarr", e)[0]["error"]
    if RADARR_KEY:
        try:
            mv = _arr(RADARR_URL, RADARR_KEY, "/api/v3/calendar?start=%s&end=%s" % (start, end))
            out["movies"] = [{"title": m.get("title"), "year": m.get("year"),
                              "digital_release": m.get("digitalRelease"), "in_cinemas": m.get("inCinemas"),
                              "downloaded": m.get("hasFile", False)} for m in mv][:40]
        except Exception as e:
            out["movie_error"] = _err("Radarr", e)[0]["error"]
    return out

_ARR_CACHE = {}

def _arr_list(svc, url, key, path):
    c = _ARR_CACHE.get(svc)
    if not c or time.time() - c[0] > 300:
        c = (time.time(), _arr(url, key, path)); _ARR_CACHE[svc] = c
    return c[1]

def media_search(query):
    words = [w for w in re.findall(r"\w+", str(query).lower()) if w]
    if not words: return [{"error": "No title given"}]
    match = lambda t: all(w in (t or "").lower() for w in words)
    out = {"query": query}
    if SONARR_KEY:
        try:
            out["tv_in_sonarr"] = [{"title": s.get("title"), "year": s.get("year"), "status": s.get("status"),
                                    "monitored": s.get("monitored"),
                                    "episodes_downloaded": (s.get("statistics") or {}).get("episodeFileCount"),
                                    "episodes_total": (s.get("statistics") or {}).get("totalEpisodeCount"),
                                    "next_airing": s.get("nextAiring")}
                                   for s in _arr_list("sonarr", SONARR_URL, SONARR_KEY, "/api/v3/series") if match(s.get("title"))][:10]
        except Exception as e:
            out["tv_error"] = _err("Sonarr", e)[0]["error"]
    if RADARR_KEY:
        try:
            out["movies_in_radarr"] = [{"title": m.get("title"), "year": m.get("year"),
                                        "downloaded": m.get("hasFile", False), "monitored": m.get("monitored"),
                                        "status": m.get("status")}
                                       for m in _arr_list("radarr", RADARR_URL, RADARR_KEY, "/api/v3/movie") if match(m.get("title"))][:10]
        except Exception as e:
            out["movie_error"] = _err("Radarr", e)[0]["error"]
    if PLEX_TOKEN:
        try:
            d = _get(PLEX_URL + "/hubs/search?query=%s&limit=8" % _q(query), {"X-Plex-Token": PLEX_TOKEN})
            hits = []
            for hub in d.get("MediaContainer", {}).get("Hub", []):
                if hub.get("type") not in ("movie", "show", "episode", "artist", "album"): continue
                for m in hub.get("Metadata", [])[:8]:
                    hits.append({"type": m.get("type"), "title": m.get("title"),
                                 "show": m.get("grandparentTitle"), "year": m.get("year"),
                                 "library": m.get("librarySectionTitle")})
            out["on_plex"] = hits[:15]
        except Exception as e:
            out["plex_error"] = _err("Plex", e)[0]["error"]
    return out

def plex_activity():
    try:
        h = {"X-Plex-Token": PLEX_TOKEN}
        s = _get(PLEX_URL + "/status/sessions", h).get("MediaContainer", {})
        playing = [{"title": m.get("title"), "show": m.get("grandparentTitle"),
                    "user": (m.get("User") or {}).get("title"),
                    "player": (m.get("Player") or {}).get("title"),
                    "state": (m.get("Player") or {}).get("state"),
                    "progress_pct": round(100 * m.get("viewOffset", 0) / m["duration"]) if m.get("duration") else None}
                   for m in s.get("Metadata", [])]
        r = _get(PLEX_URL + "/library/recentlyAdded?X-Plex-Container-Start=0&X-Plex-Container-Size=15", h).get("MediaContainer", {})
        recent = [{"type": m.get("type"),
                   "title": m.get("title") if m.get("type") != "season" else "%s %s" % (m.get("parentTitle"), m.get("title")),
                   "show": m.get("grandparentTitle"), "year": m.get("year"),
                   "added": time.strftime("%Y-%m-%d", time.localtime(m.get("addedAt", 0)))}
                  for m in r.get("Metadata", [])]
        return {"now_playing": playing, "recently_added": recent}
    except Exception as e:
        return _err("Plex", e)

def media_requests(count=15):
    try:
        count = max(1, min(int(count or 15), 40))
        h = {"X-Api-Key": SEERR_KEY}
        d = _get(SEERR_URL + "/api/v1/request?take=%d&skip=0&sort=added" % count, h)
        st = {1: "pending approval", 2: "approved", 3: "declined", 4: "failed", 5: "completed"}
        ms = {1: "unknown", 2: "pending", 3: "processing", 4: "partly available", 5: "available", 6: "blocklisted", 7: "deleted"}
        out = []
        for rq in d.get("results", []):
            m = rq.get("media") or {}
            kind = rq.get("type") or m.get("mediaType")
            title = None
            try:
                det = _get(SEERR_URL + "/api/v1/%s/%s" % ("tv" if kind == "tv" else "movie", m.get("tmdbId")), h, timeout=10)
                title = det.get("title") or det.get("name")
            except Exception:
                pass
            out.append({"title": title or "tmdb:%s" % m.get("tmdbId"), "type": kind,
                        "requested_by": (rq.get("requestedBy") or {}).get("displayName"),
                        "requested": (rq.get("createdAt") or "")[:10],
                        "request_status": st.get(rq.get("status"), rq.get("status")),
                        "availability": ms.get(m.get("status"), m.get("status"))})
        return {"total": (d.get("pageInfo") or {}).get("results", len(out)), "requests": out}
    except Exception as e:
        return _err("Seerr", e)

# ── Audiobookshelf ────────────────────────────────────────────────────────
def _abs(path):
    return _get(ABS_URL + path, {"Authorization": "Bearer " + ABS_TOKEN})

def _abs_author(md):
    # books: authorName (expanded) or authors[]; podcasts: author
    if md.get("authorName"): return md["authorName"]
    if md.get("authors"): return ", ".join(a.get("name", "") for a in md["authors"] if isinstance(a, dict)) or None
    return md.get("author") or None

def audiobooks(query=""):
    try:
        if not str(query or "").strip():
            d = _abs("/api/me/items-in-progress")
            items = d.get("libraryItems", [])
            prog = {}
            for p in (_abs("/api/me").get("mediaProgress") or []):
                prog[(p.get("libraryItemId"), p.get("episodeId"))] = p
            res, seen = [], set()
            for it in items:
                ep = it.get("recentEpisode") or {}
                key = (it.get("id"), ep.get("id"))
                if key in seen: continue
                seen.add(key)
                md = (it.get("media") or {}).get("metadata") or {}
                p = prog.get(key) or {}
                row = {"title": md.get("title"), "kind": it.get("mediaType"), "author": _abs_author(md),
                       "progress_pct": round(100 * p.get("progress", 0)) if p else None}
                if ep: row["episode"] = ep.get("title")
                res.append(row)
                if len(res) >= 15: break
            return {"in_progress": res} if res else [{"error": "Nothing in progress in Audiobookshelf"}]
        libs = [l for l in _abs("/api/libraries").get("libraries", [])]
        res = []
        for lib in libs:
            d = _abs("/api/libraries/%s/search?q=%s&limit=10" % (lib["id"], _q(query)))
            for b in d.get("book", []) + d.get("podcast", []):
                it = b.get("libraryItem") or {}
                md = (it.get("media") or {}).get("metadata") or {}
                res.append({"library": lib.get("name"), "title": md.get("title"),
                            "author": _abs_author(md), "narrator": md.get("narratorName"),
                            "series": md.get("seriesName"),
                            "duration_h": round((it.get("media") or {}).get("duration", 0) / 3600, 1) or None})
            for a in d.get("authors", [])[:3]:
                try:
                    items = _abs("/api/authors/%s?include=items" % a["id"]).get("libraryItems", [])
                except Exception:
                    items = []
                for it in items[:15]:
                    md = (it.get("media") or {}).get("metadata") or {}
                    res.append({"library": lib.get("name"), "title": md.get("title"),
                                "author": _abs_author(md) or a.get("name"), "series": md.get("seriesName"),
                                "duration_h": round((it.get("media") or {}).get("duration", 0) / 3600, 1) or None})
                if not items:
                    res.append({"library": lib.get("name"), "author_match": a.get("name")})
        return {"results": res[:20]} if res else [{"error": "No audiobooks matched %r" % query}]
    except Exception as e:
        return _err("Audiobookshelf", e)

# ── Tool registry ─────────────────────────────────────────────────────────
def _fn(name, desc, props=None, required=None):
    return {"type": "function", "function": {"name": name, "description": desc,
            "parameters": {"type": "object", "properties": props or {}, "required": required or []}}}

def tools():
    t = []
    if PAPERLESS_TOKEN:
        t.append(_fn("paperless_search",
            "Full-text search of the family's scanned documents in Paperless (bills, letters, warranties, insurance, receipts, manuals, statements). Returns title, date, correspondent, tags, a matching snippet and a link. Use for any question about the user's own paperwork. Read-only.",
            {"query": {"type": "string", "description": "Words to search for, e.g. 'boiler warranty', 'car insurance renewal'"},
             "count": {"type": "integer", "description": "Max results (default 10, max 25)"}}, ["query"]))
        t.append(_fn("paperless_get_document",
            "Full text (OCR) of one Paperless document by id from paperless_search. Use to answer detailed questions about a document's contents. Read-only.",
            {"id": {"type": "integer"}}, ["id"]))
    if MEALIE_TOKEN:
        t.append(_fn("mealie_search_recipes",
            "Search the family's Mealie recipe collection by name, ingredient or keyword. Returns recipe names, slugs and links. Read-only.",
            {"query": {"type": "string", "description": "e.g. 'lasagne', 'chicken leek', 'soup'"}}, ["query"]))
        t.append(_fn("mealie_get_recipe",
            "Ingredients, steps and times for one Mealie recipe, by slug from mealie_search_recipes. Read-only.",
            {"slug": {"type": "string"}}, ["slug"]))
        t.append(_fn("mealie_meal_plan",
            "What's on the Mealie meal plan from today for the next N days. Read-only.",
            {"days": {"type": "integer", "description": "Days ahead including today (default 7)"}}))
    if KUMA_KEY:
        t.append(_fn("uptime_status",
            "Status of every homelab service monitored by Uptime Kuma: which are up or down, response times, certificates expiring soon. Use for 'is anything down?' or 'is X working?'. Read-only.",
            {"only_problems": {"type": "boolean", "description": "true to list only monitors that are not up"}}))
    if SONARR_KEY or RADARR_KEY:
        t.append(_fn("media_upcoming",
            "Upcoming TV episodes (Sonarr) and movie releases (Radarr) for the family's media server over the next N days, and whether each is downloaded. Read-only.",
            {"days": {"type": "integer", "description": "Days ahead (default 7, max 60)"}}))
    if SONARR_KEY or RADARR_KEY or PLEX_TOKEN:
        t.append(_fn("media_search",
            "Check whether a TV show or movie is in the family's media library: Sonarr/Radarr status (monitored, episodes downloaded, next airing) and whether it's on Plex. Read-only.",
            {"query": {"type": "string", "description": "Show or movie title"}}, ["query"]))
    if PLEX_TOKEN:
        t.append(_fn("plex_activity",
            "What's playing on Plex right now (who, what, which device) and what was recently added. Read-only."))
    if SEERR_KEY:
        t.append(_fn("media_requests",
            "Recent TV/movie requests made in Seerr: title, who asked, request status and availability. Read-only.",
            {"count": {"type": "integer", "description": "How many recent requests (default 15)"}}))
    if ABS_TOKEN:
        t.append(_fn("audiobooks",
            "Audiobookshelf: search audiobooks and podcasts by title, author or series, or (with no query) list books currently in progress with % listened. Read-only.",
            {"query": {"type": "string", "description": "Title, author or series; leave empty for in-progress books"}}))
    return t

NAMES = {"paperless_search", "paperless_get_document", "mealie_search_recipes", "mealie_get_recipe",
         "mealie_meal_plan", "uptime_status", "media_upcoming", "media_search", "plex_activity",
         "media_requests", "audiobooks"}

STATUS = {"paperless_search": "Searching Paperless", "paperless_get_document": "Reading a Paperless document",
          "mealie_search_recipes": "Searching Mealie", "mealie_get_recipe": "Opening a Mealie recipe",
          "mealie_meal_plan": "Checking the Mealie meal plan", "uptime_status": "Checking Uptime Kuma",
          "media_upcoming": "Checking Sonarr and Radarr", "media_search": "Searching the media library",
          "plex_activity": "Checking Plex", "media_requests": "Checking Seerr", "audiobooks": "Searching Audiobookshelf"}

def run(name, args):
    a = args if isinstance(args, dict) else {}
    if name == "paperless_search":       return paperless_search(a.get("query", ""), a.get("count", 10))
    if name == "paperless_get_document": return paperless_get_document(a.get("id"))
    if name == "mealie_search_recipes":  return mealie_search_recipes(a.get("query", ""))
    if name == "mealie_get_recipe":      return mealie_get_recipe(a.get("slug", ""))
    if name == "mealie_meal_plan":       return mealie_meal_plan(a.get("days", 7))
    if name == "uptime_status":          return uptime_status(bool(a.get("only_problems")))
    if name == "media_upcoming":         return media_upcoming(a.get("days", 7))
    if name == "media_search":           return media_search(a.get("query", ""))
    if name == "plex_activity":          return plex_activity()
    if name == "media_requests":         return media_requests(a.get("count", 15))
    if name == "audiobooks":             return audiobooks(a.get("query", ""))
    return [{"error": "Unknown tool: %s" % name}]

def query_label(name, args):
    """Short text for the chat's tag tooltip / status line."""
    a = args if isinstance(args, dict) else {}
    v = a.get("query") or a.get("slug") or a.get("id") or ""
    if not v and name in ("media_upcoming", "mealie_meal_plan"): v = "next %s days" % (a.get("days") or 7)
    return str(v)
