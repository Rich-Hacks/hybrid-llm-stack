# Hybrid LLM Stack — Runbook & Documentation (v4)

> **🌐 PUBLIC / SANITISED VERSION**
> Hostnames, IP addressing and identifying details have been replaced with placeholders (RFC 1918 / documentation addresses, generic hostnames). No secrets appear in this document. Substitute your own values throughout.

**Owner:** `<MAINTAINER>`
**Topology:** Split across cluster `<CLUSTER-NAME>` (pve3: CT123/124/125) and the Fedora workstation (Ollama / RX 7900 XTX only)
**Built:** May 2026 · **Migrated to pve3:** 11 July 2026 · **Last updated:** 4 December 2026 (live-verified: Ollama, chat server, AnythingLLM, Home Assistant, Immich)
**Purpose:** Local-first AI assistant with web search, document RAG, photo ML, and cloud fallback. Designed for data sovereignty, GPU utilisation, and resilience.

> **v4 supersedes v3** (4 Dec 2026): Ollama moved from `.150` to `workstation` **.45** and upgraded to 0.40.19; model line-up replaced by **`qwen3.8:27b`**; chat server redesigned and given read-only Home Assistant tools; Home Assistant Assist now runs on this Ollama. Architecture, boot chain and Immich ML are unchanged from v3.
>
> **v3 superseded v2.** The front-ends and Immich ML no longer run on the Fedora workstation — they live in three LXCs on pve3 and survive Fedora's nightly shutdown. Only Ollama (LLM inference) remains on Fedora. Full migration detail, rationale and rollback: `llm-migration-pve3-INTERNAL.md`. v2 is retained for the Fedora-era from-scratch build (ROCm, Ollama install), which is unchanged.

---

## 0. Quick Start

### Start everything

Nothing to start. The entire stack is boot-automatic:

```
pve3 boots        → CT123/124/125 start (onboot: 1, startup order 4/5/6)
CT123 bearnagh    → hybrid-llm.service (systemd, enabled)
CT124 lamagan     → Docker → anythingllm (--restart unless-stopped)
CT125 chimneyrock → Docker → immich-ml  (--restart unless-stopped)
Fedora boots      → ollama.service (systemd, enabled; binds 10.0.0.45:11434 after network-online)
```

The only manual action in normal life is **powering on the Fedora workstation** when you want *local* LLM inference. With Fedora off: chat falls back to Claude API automatically (Home Assistant questions excepted — HA data is never sent to Claude); AnythingLLM RAG pauses; **Home Assistant Assist stops answering** (its preferred pipeline uses this Ollama); Immich ML is unaffected.

### Use it

| What | Where |
|---|---|
| Chat UI | http://10.0.0.13:8765 (PWA "Home AI"; also via Tailscale subnet route; also the **Chat** view on HA `dashboard-home`) |
| Documents / RAG | http://10.0.0.14:3001 |
| Immich ML endpoint | http://10.0.0.15:3003 (consumed by CT112, not browsed directly) |
| Immich (photos) | http://<TAILSCALE-IP>:2283 / photos.<DOMAIN> |
| Home Assistant Assist | http://10.0.0.52:8123 (preferred pipeline "Ollama") |
| Family guide | `hybrid-llm-family-guide.md` |

### Health check (from anywhere on the LAN)

```bash
curl -s http://10.0.0.45:11434/api/tags  >/dev/null && echo "Ollama      : UP" || echo "Ollama      : DOWN (Fedora off = expected)"
curl -s http://10.0.0.15:3003/ping        >/dev/null && echo "Immich ML   : UP" || echo "Immich ML   : DOWN"
curl -s http://10.0.0.14:3001             >/dev/null && echo "AnythingLLM : UP" || echo "AnythingLLM : DOWN"
curl -s http://10.0.0.13:8765/api/status  >/dev/null && echo "Chat server : UP" || echo "Chat server : DOWN"
```

Run the Ollama probe from an allowed host (.13, .14, .50, .52) — workstation's firewalld drops 11434 from anywhere else, which looks like "DOWN". `llm-status.sh` on Fedora carries the same probes. Note there is **no `:3004`** any more — OpenVINO serves CLIP *and* faces on the one endpoint.

### Shut down / restart individual services

```bash
# chat server (CT123)
pct exec 123 -- systemctl restart hybrid-llm.service
pct exec 123 -- journalctl -u hybrid-llm.service -n 30 --no-pager

# AnythingLLM (CT124)
pct exec 124 -- docker restart anythingllm
pct exec 124 -- docker logs --tail 30 anythingllm

# Immich ML (CT125)
pct exec 125 -- docker restart immich-ml
pct exec 125 -- docker logs --tail 30 immich-ml

# Ollama (Fedora) — note OLLAMA_HOST: the CLI defaults to localhost, which Ollama does not listen on
sudo systemctl restart ollama
OLLAMA_HOST=10.0.0.45:11434 ollama ps
```

---

## 1. Overview

This stack provides a private, locally-hosted AI assistant that:

- Runs large language models on the workstation GPU (Ollama, RX 7900 XTX)
- Searches the web for current information (Brave LLM Context, Exa, Tavily, DuckDuckGo) and PubMed; weather via OpenWeather
- Reads, lists, and searches files on CIFS storage (sandboxed, read-only)
- Searches the family photo library semantically (Immich smart search)
- Falls back to Claude (Anthropic API) when the local model is unavailable
- Answers questions about the house from Home Assistant (read-only: search entities, current state, history)
- Powers Home Assistant's Assist voice/text agent (same Ollama, same loaded model)
- Stores all conversations to disk with a sidebar chat history
- Provides document-based Q&A via AnythingLLM (RAG, qwen3-embedding:0.6b embedder)
- Accelerates Immich photo ML (smart search **and** face detection) on the Arc A310 — always-on, GPU-accelerated for the first time
- Is installable as a PWA on phones and accessible anywhere via Tailscale

### Components

| Component | Purpose | Port | Where | Boot |
|---|---|---|---|---|
| Ollama 0.40.19 | LLM runtime | 11434 | Fedora `workstation` 10.0.0.45 (systemd; firewalld allow-list) | automatic (when powered) |
| Hybrid chat server | Custom web UI + routing + tools | 8765 | CT123 `bearnagh` 10.0.0.13 (systemd, user `hybridllm`) | automatic |
| AnythingLLM | Document RAG | 3001 | CT124 `lamagan` 10.0.0.14 (Docker-in-LXC) | automatic |
| Immich ML | Photo ML (CLIP + faces, OpenVINO) | 3003 | CT125 `chimneyrock` 10.0.0.15 (Docker-in-LXC, Arc A310) | automatic |
| Immich server 3.4.2 | Photo management | 2283 | CT112 `immich` <TAILSCALE-IP> (pve2; static since 18 Oct 2026, was .108) | automatic |
| Home Assistant | Smart home; Assist uses Ollama; read by the chat server | 8123 | VM113 `breifne` 10.0.0.52 (pve2) | automatic |

### Availability model

| Fedora state | Chat | RAG | HA Assist | Photo search (new assets) | Photo ML jobs |
|---|---|---|---|---|---|
| On | Local models + tools | Full | Local (qwen3.8) | Full | Full |
| Off (nightly) | **Claude API fallback** (automatic; HA tools not offered to Claude) | Paused (LLM + embedder live on Fedora) | **Unavailable** (switch pipeline to GoogleAI if needed) | Existing embeddings searchable | **Full — runs on pve3/A310** |

---

## 2. Architecture

```
┌────────────────────────────────────────────────────────────────┐
│            Browser / PWA (any device, LAN or Tailscale)        │
└────────────────────────────────────────────────────────────────┘
                              │
                              ▼ :8765
┌────────────────────────────────────────────────────────────────┐
│  CT123 bearnagh (pve3, 10.0.0.13) — Hybrid Chat Server       │
│  /opt/hybrid-llm/server.py · systemd · user hybridllm          │
│  ┌──────────────┐ ┌──────────────┐ ┌─────────────────────────┐ │
│  │  Routing     │ │  Persistence │ │  Tools                  │ │
│  │  Ollama 1st  │ │  /opt/hybrid-│ │  search_brave / exa     │ │
│  │  Claude 2nd  │ │  llm/chats/  │ │  list/search/grep/read  │ │
│  │              │ │              │ │  ha_* (read-only, local │ │
│  │              │ │              │ │   only; never to Claude)│ │
│  │              │ │  *.json      │ │  _files (/mnt/storage)  │ │
│  │              │ │              │ │  immich photo search    │ │
│  └──────────────┘ └──────────────┘ └─────────────────────────┘ │
└────────────────────────────────────────────────────────────────┘
   │ :11434 (LAN)                                │ HTTPS
   ▼                                             ▼
┌──────────────────────────┐          ┌─────────────────────┐
│ Ollama (workstation, .45)    │          │ External services   │
│  qwen3.8:27b ★           │          │  Brave / Exa /      │
│  hybridai-think / -fast  │          │  Tavily / DDG       │
│  qwen3.6:27b, gemma4:12b │          │  Anthropic API      │
│                          │          └─────────────────────┘
│  qwen3-embedding (embed.)│
│  GPU: RX 7900 XTX (ROCm) │
└──────────────────────────┘
   ▲ :11434 (LAN, allow-list .13 .14 .50 .52)          ▲ :11434
   │                                  ┌─────────────────────────┐
   │                                  │ VM113 breifne (.52)     │
   │                                  │ Home Assistant Assist   │
   │                                  │ → qwen3.8:27b           │
   │                                  │ ◄── chat server reads   │
   │                                  │     HA API (GET only)   │
   │                                  └─────────────────────────┘
┌──────────────────────────────────────────┐
│ CT124 lamagan (pve3, .14) — AnythingLLM  │
│  Docker-in-LXC · :3001                   │
│  LLM: qwen3.8:27b (via workstation)          │
│  Embedder: qwen3-embedding:0.6b          │
│  /mnt/storage → /app/storage-mount (ro)  │
└──────────────────────────────────────────┘

┌──────────────────────────────────────────┐   ┌────────────────────┐
│ CT125 chimneyrock (pve3, .15) —          │◄──│ CT112 immich       │
│ Immich ML · Docker-in-LXC · :3003        │   │ (pve2, .21:2283)   │
│  OpenVINO on Arc A310 (renderD129,       │   │ sends previews for │
│  shared with CT122 Plex)                 │   │ GPU inference      │
│  CLIP: ViT-B-16-SigLIP2__webli           │   └────────────────────┘
│  Faces: buffalo_l (now GPU)              │
└──────────────────────────────────────────┘
```

Storage: `/mnt/storage` inside CT123/124 is a read-only bind of the pve3 host's CIFS mount of `//10.0.0.32/storage` (oriel). GPU: the A310 is shared with Plex (CT122) via render-node bind; `MODEL_TTL=600` releases VRAM when ML idles.

---

## 3. Deployment Reference

Full build commands, rationale and rollback live in `llm-migration-pve3-INTERNAL.md` — this section is the operating summary.

### 3.1 CT123 `bearnagh` — chat server

- `/opt/hybrid-llm/server.py` — pure stdlib Python (3.13), no pip dependencies.
- `hybrid-llm.service`: `User=hybridllm`, `EnvironmentFile=/opt/hybrid-llm/.env.local`, `Restart=on-failure`, `NoNewPrivileges=yes`.
- `.env.local` (chmod 600, owner `hybridllm`): `ANTHROPIC_API_KEY`, `BRAVE_API_KEY`, `EXA_API_KEY`, `TAVILY_API_KEY`, `OPENWEATHER_API_KEY`, `IMMICH_URL`, `IMMICH_API_KEY`, `FS_ALLOWED_PATHS=/mnt/storage`, `OLLAMA_ENDPOINT=http://workstation.lan.example.com:11434`, `PORT=8765`, `OLLAMA_TIMEOUT=600`, `CHAT_DIR=/opt/hybrid-llm/chats`, `PYTHONUNBUFFERED=1`, `DEFAULT_MODEL=qwen3.8:27b`, `FALLBACK_MODEL=hybridai-fast:latest`, `HA_URL=http://10.0.0.52:8123`, `HA_TOKEN` (HA long-lived token named `hybrid-chat`). Each key must appear once: systemd silently uses the last copy (duplicate, dead Tavily/OpenWeather lines were removed 4 Dec 2026). Every line must be `KEY=value` — a pasted token on its own line is silently ignored by systemd but is a stray secret (one was found and removed 4 Dec 2026).
- **Model selection (fixed 4 Dec 2026):** `DEFAULT_MODEL` is read from `.env.local` (code default `qwen3.8:27b`). `/api/status` returns it as `default`, and the page puts it first in the model dropdown, so a newly pulled model no longer becomes the default by accident. If a request names a model Ollama doesn't have, the server uses `DEFAULT_MODEL`, and only falls back to the first listed model if that is missing too. `FALLBACK_MODEL=hybridai-fast:latest` is the model-level retry. To change the default, edit `.env.local` and restart; no code change needed.
- **Home Assistant tools** (Dec 2026): `ha_search_entities`, `ha_get_state`, `ha_get_history` — HTTP GET only, 10 s state cache, entity-id validation, attribute values truncated. Only offered to Ollama models; `build_tools_anthropic` strips every `ha_*` tool, so HA data never reaches the Claude fallback. Answers that used them show a "Home Assistant" tag.
- **Immich tag** (Dec 2026): answers that used `search_photos` show an "Immich" tag (hover lists the searches); the status line reads "Searching Immich".
- **Local service tools** (5 Dec 2026), in `/opt/hybrid-llm/local_services.py`: read-only (HTTP GET only) tools for Paperless (`paperless_search`, `paperless_get_document`), Mealie (`mealie_search_recipes`, `mealie_get_recipe`, `mealie_meal_plan`), Uptime Kuma (`uptime_status`, via `/metrics` with an API key), Sonarr + Radarr (`media_upcoming`), Sonarr + Radarr + Plex (`media_search`), Plex (`plex_activity`), Seerr (`media_requests`) and Audiobookshelf (`audiobooks`). Each is offered only when its key is in `.env.local`: `PAPERLESS_TOKEN`, `MEALIE_TOKEN`, `UPTIME_KUMA_KEY`, `SONARR_KEY`, `RADARR_KEY`, `SEERR_KEY`, `PLEX_TOKEN`, `ABS_TOKEN` (URLs default to the LAN IPs; override with `*_URL`). Save keys with `~/homelab/save-chat-keys.sh` on workstation (hidden input). Each service has its own coloured tag in the chat; file tools show a grey "Files" tag. Plex also answers without a token from the LAN (its "allowed without auth" networks include the LAN).
- **Reply records** (5 Dec 2026): each saved assistant message carries `meta` = `{source, model, fallback, searches, time}`. The page shows it as a badge (`qwen3.8:27b · local` or `Claude · cloud`, hover for detail), the service tags and the reply time, and redraws them when a chat is reopened. `model_msgs()` strips `meta` before history goes to Ollama or Claude (Claude rejects unknown keys). Replies saved before this show "not recorded"; older photo replies still get an inferred Immich tag from their thumbnail grid. Note `/api/chat` (non-stream) saves a chat too, so delete API test chats afterwards (`DELETE /api/chat/<id>`).
- **Memories + past chats** (5 Dec 2026), in `/opt/hybrid-llm/chat_memory.py`. **Memories:** short facts kept in `/opt/hybrid-llm/memories.json` (chmod 600, max 100 × 300 chars). The model's `remember` / `forget` tools act only when the user asks ("remember that…"); users can also add and delete memories in **Settings → Memories** (API: `GET/POST /api/memories`, `DELETE /api/memories/<id>`). Memories are appended to the system prompt of **Ollama requests only**; Claude calls get the plain prompt. **Past chats:** `search_chats` (keyword search over `chats/*.json`, excluding the chat being answered) and `get_chat` (one conversation, HTML stripped, long chats trimmed in the middle). Tags: "Past chats" and "Memory". Back up `memories.json` with the chats folder.
- **Help** (5 Dec 2026): sidebar **Help** button and a "What can I do?" link on the new-chat screen open a guide with tappable example questions. Sections hide themselves when their tools are off (`/api/status` now returns `tools`, the names from `build_tools()`). The `HELP` array in the page script holds the text; add a section there when a new service is added. The composer chip formerly labelled "Web search" is now **Tools**: it always switched *all* tools (web, HA, photos, local services, memories) on or off.
- **Embedder change** (5 Dec 2026): bge-m3 → **`qwen3-embedding:0.6b`** (Qwen-published MTEB multilingual ~64.3 vs ~59.6; same 1024 dimensions; 32K context). The 4b/8b sizes are better but do not fit beside qwen3.8:27b on the 24 GB card. Changing `EmbeddingModelPref` makes AnythingLLM **reset every workspace** (vectors and vector cache purged, documents detached but kept): save each workspace's document list first, then re-add via `POST /workspace/<slug>/update-embeddings` (lists from 5 Dec in `~/homelab/anythingllm-embed-swap/` on workstation). Re-adding 70 docs took ~50 s. Rollback = same procedure with `bge-m3:latest`.
- **Local-first rule** (5 Dec 2026): `CLOUD_TOOLS` in `server.py` is an allowlist — only `search_brave`, `search_ddg`, `search_exa`, `search_tavily`, `search_pubmed` and `get_weather` are offered to the Claude fallback, and the Claude tool loop refuses anything else. Photos, files, Home Assistant and all local services stay on the LAN; new tools are local-only by default. Remaining gap: earlier answers in a conversation are sent as history if a later turn falls back to Claude.
- **UI** (Dec 2026): Onyx-style single page — light/dark/system theme, chat history grouped by date, **rename** (pencil icon or click the title → `PATCH /api/chat/<id>`), delete, copy answer, settings modal, mobile drawer + iOS-safe input; favicon/PWA icons in `/opt/hybrid-llm/static/`. The page is an HTML string inside `server.py` (backslashes doubled).
- Backups of `server.py` before each change: `server.py.bak*` (12 as of 4 Dec 2026).

### 3.2 CT124 `lamagan` — AnythingLLM

- Data: `/opt/anythingllm` (owner 1000:1000). `SIG_KEY`/`SIG_SALT` in `.env` are unrecoverable if lost — they are inside the restic-scoped path only if this tree is added to backup (see §8 backlog).
- Container: `mintplexlabs/anythingllm`, `-e STORAGE_DIR="/app/server/storage"` (**required** — omitting crashes the collector), five binds per the migration runbook, `--restart unless-stopped`.
- Ollama base path and model pref live in `/opt/anythingllm/.env`, not the container env. Live (4 Dec 2026): base path `http://workstation.lan.example.com:11434`, embedder `qwen3-embedding:0.6b` (bge-m3 until 5 Dec 2026), vector DB LanceDB. **Settings (5 Dec 2026):** Ollama context window (`OllamaLLMTokenLimit`) **32768** — must match the chat server and HA, or AnythingLLM loads its own copy (it was unset and loaded at 16K, evicting the shared copy on every chat); keep-alive **1800 s**; telemetry **off**; password protection **on** (password in Bitwarden; the API key still works). House workspace: **rerank** search, top 6 (PEDs already rerank). System default model and all three workspaces (House, PEDs, Training) use **`qwen3.8:27b`** (Training and the system default were re-pointed from deleted models on 4 Dec 2026, via the API: `workspace/<slug>/update` `chatModel`, and `system/update-env` `OllamaLLMModelPref`).
- Developer API enabled (key held on workstation `~/homelab/.env.local`). The API returns document metadata only, not text. `update-embeddings` deletes remove one entry per call when a document is embedded twice.

### 3.3 CT125 `chimneyrock` — Immich ML

- Image **must match CT112's Immich version**. Immich is **3.4.2** (4 Dec 2026); v3 recorded `v2.7.5-openvino` — check the running tag with `pct exec 125 -- docker ps --format '{{.Image}}'` and keep it equal to the server version. **Upgrading Immich on CT112 requires re-tagging this container in the same maintenance window.**
- GPU: `dev0: /dev/dri/renderD129,gid=44` on the LXC; `-v /dev/dri/renderD129:/dev/dri/renderD129 --group-add 44` on the container.
- Env: `MACHINE_LEARNING_WORKERS=1`, `MODEL_TTL=600`, `INTER_OP_THREADS=1`, `INTRA_OP_THREADS=2`, `OMP_NUM_THREADS=2`.
- Model cache persists at `/opt/immich-ml/cache`.
- **Never change the CLIP model** (`ViT-B-16-SigLIP2__webli`) without accepting a full re-embed of the library (~38k assets).

### 3.4 Fedora `workstation` — Ollama

ROCm + Ollama install as in v2 §4.1–4.2. **Version 0.40.19** (upgraded 3 Dec 2026 from 0.32.4 — qwen3.8 needs ≥ the newer release). Override `/etc/systemd/system/ollama.service.d/override.conf`:

| Setting | Value | Why |
|---|---|---|
| `OLLAMA_HOST` | `10.0.0.45:11434` | Management IP only, never `0.0.0.0`; needs `After=/Wants=network-online.target` |
| `OLLAMA_ORIGINS` | `*` | Browser clients |
| `OLLAMA_NUM_PARALLEL` | `1` | KV cache is per slot |
| `OLLAMA_FLASH_ATTENTION` + `OLLAMA_KV_CACHE_TYPE` | `1` + `q8_0` | KV quantisation requires flash attention |
| `OLLAMA_MAX_LOADED_MODELS` | `2` | VRAM-aware LRU |
| `OLLAMA_KEEP_ALIVE` | `30m` | **Not** `-1` — pinning a 27B starves the embedder |

**firewalld** (zone `FedoraWorkstation`): rich rules accept 11434/tcp only from `.13` (chat), `.14` (AnythingLLM), `.50` (eagle/Kuma), `.52` (Home Assistant). A `--permanent` rule is not live until `firewall-cmd --reload` — check with `firewall-cmd --query-rich-rule=...` (no `--permanent`).

**Reminders:** the installer **resets the override** on upgrade — re-apply and check `ss -tlnp | grep 11434` shows `.45`. `ollama pull` exits 0 even when the registry answers 412 "requires a newer version of Ollama" — confirm with `ollama list`.

### 3.5 Models (live inventory, 4 December 2026)

| Model | Size | Role |
|---|---|---|
| `qwen3.8:27b` ★ | 17 GB (Q4_K_M) | Default — chat server, AnythingLLM (House/PEDs), Home Assistant Assist. ~16 GB VRAM at 32K context, 100 % GPU, ~37–60 tok/s |
| `hybridai-think:latest` | 17 GB | Custom reasoning persona (built on `qwen3.6:27b`) |
| `hybridai-fast:latest` | 7.6 GB | Custom fast persona |
| `qwen3.6:27b` | 17 GB | Kept as the base of `hybridai-think` |
| `gemma4:12b` | 7.6 GB | Alternative |
| `qwen3-embedding:0.6b` | 0.6 GB (1.3 GB loaded at 8K) | Embedder (AnythingLLM RAG), since 5 Dec 2026 |
| `bge-m3:latest` | 1.2 GB | Previous embedder, kept for rollback only |

FP8 / q8_0 builds of the 27B (~30 GB) do not fit the 24 GB RX 7900 XTX. All clients use `num_ctx 32768` so they **share one loaded instance** — a client asking for a different context size forces a second copy and evicts the embedder. The July names (`hybridai-fast-qwen:3.5-9B`, `hybridai-fast-gemma:e4b`, `hybridai-think-qwen`, `hybridai-think-gemma`) no longer exist; nor do the v2-era `custom`, `custom-fast` and `deepseek-r1`. Modelfiles live on Fedora (`~/hybrid-llm/*.modelfile`) and are consumed by `ollama create` there.

---

## 4. Operating the System

### Logs

```bash
pct exec 123 -- journalctl -u hybrid-llm.service -f          # chat server
pct exec 124 -- docker logs -f anythingllm                    # RAG
pct exec 125 -- docker logs -f immich-ml                      # photo ML
journalctl -u ollama -f                                       # Fedora (shows client IPs per request)
```

### GPU observation (pve3)

```bash
intel_gpu_top -d drm:/dev/dri/card2      # A310: Compute = ML inference; Video = Plex transcode
```

Expected during an Immich job: Compute engine busy (15–50%+), the ML `python` process holding ~1 GB; RC6 high at idle (models unloaded after 600 s).

### Updating

```bash
# AnythingLLM (unpinned :latest — check release notes first)
pct exec 124 -- bash -c 'docker pull mintplexlabs/anythingllm && docker rm -f anythingllm' && <re-run command from migration runbook §4.2>

# Immich ML — ONLY in lock-step with CT112:
#   1. upgrade Immich on CT112 to vX.Y.Z
#   2. pct exec 125 -- docker rm -f immich-ml
#   3. re-run with image tag vX.Y.Z-openvino
```

### Backups

- CT123/124/125 are on pve3 `vmstorage`; include them in the pve3 vzdump schedule (backlog item — verify they were added).
- The irreplaceable state: `/opt/anythingllm/.env` (SIG keys) + `anythingllm.db` (CT124), `/opt/hybrid-llm/.env.local` + `chats/` (CT123). Model caches are re-downloadable.

---

## 5. Usage Guide

### Hybrid chat (8765)

Type and send; responses stream. The model chip in the composer selects any live Ollama model; **Web search** chip is on by default; **Claude** chip routes a message to the cloud. Chats persist server-side, grouped by date in the sidebar; rename with the pencil icon (desktop) or by tapping the title (phone). On phones, Enter adds a new line — send with the button.

Tool-calling (automatic): web search (Brave/Exa/Tavily/DDG), PubMed, weather, file list/search/grep/read within `/mnt/storage`, Immich photo search with inline thumbnails, and **Home Assistant** look-ups (e.g. "what's the battery charge?", "which plugs are on?") — read-only, local model only. Tags under each answer show which tools ran.

### AnythingLLM (3001)

Workspaces (4 Dec 2026): **House** (homelab documentation — the newest INTERNAL doc of each topic from `/mnt/storage/Household/HomeNetwork/`; 22 docs, tidied 4 Dec), **PEDs** (sports-science papers), **Training**. Normal chat only searches embedded documents — it cannot see the live network; live checks are done from Claude Code on workstation. Upload documents or point at the read-only `/app/storage-mount`. Embedder is qwen3-embedding:0.6b — cross-lingual retrieval (e.g. Norwegian-language documents surfacing for English queries) is expected to work but **remains unvalidated** (backlog).

### Home Assistant Assist

The Assist button / app / Surface Go dashboard uses the **"Ollama"** pipeline (preferred since 4 Dec 2026) → `conversation.ollama_conversation` → `qwen3.8:27b`. It can control only entities exposed to Assist. Speech-to-text / text-to-speech are still Google cloud (voice not used). With Fedora off, switch the preferred pipeline back to "GoogleAI" if Assist is needed.

### Immich smart search

In the Immich app, natural-language search ("grey car", "beach at sunset") uses CLIP embeddings computed on the A310. Face detection/recognition also runs there. New photos are indexed on upload; bulk jobs via Administration → Jobs.

---

## 6. Security Notes

- All three LXCs are `unprivileged: 1`; the chat server additionally runs as a nologin system user with `NoNewPrivileges`.
- Secrets live only in `/opt/hybrid-llm/.env.local` and `/opt/anythingllm/.env` (both chmod 600). Never `cat`/`cut` these files when diagnosing — print key names with `grep -oE '^[A-Z_]+=' .env.local`.
- The chat server's HA token is a long-lived token for a user that should be able to **read** only; the code uses GET only. HA tool output is never sent to Anthropic.
- Ollama listens on the management IP only and is source-restricted by firewalld; add a client = new rich rule + `--reload`. The `start.sh` cleartext anti-pattern is retired; Anthropic/Brave/Exa keys were rotated at migration.
- `/mnt/storage` is read-only in both consumers; the chat server's file tools are additionally sandboxed to `FS_ALLOWED_PATHS`.
- No new inbound exposure: everything is LAN + Tailscale; no router port-forwards.
- The A310 render node is shared with Plex — a compromised ML container could observe GPU contention but has no display/DRM-master access (`card2` not passed).

---

## 7. Troubleshooting

### Chat replies always come from Claude (cloud), never local
Fedora is off or Ollama is down. `curl http://10.0.0.45:11434/api/tags` from CT123 — power the workstation / `sudo systemctl start ollama`. This is expected behaviour overnight. If Ollama is up but a client still can't reach it, check workstation's firewalld allow-list (runtime, not just `--permanent`).

### `ollama list` on workstation says "could not connect"
The CLI targets localhost; Ollama is bound to .45. Use `OLLAMA_HOST=10.0.0.45:11434 ollama list`.

### Home Assistant: "Failed to connect" adding the Ollama integration
workstation's firewall doesn't allow .52 (or the rule is permanent-only). Add the rich rule and `firewall-cmd --reload`.

### Chat: Home Assistant questions answered without data / HTTP 401–400 from HA
`HA_TOKEN` missing, revoked or mangled (a garbled paste produced a 733-char value with a CR once). Replace the token line; restart `hybrid-llm`.

### Chat: photo search returns nothing
1. `IMMICH_URL` must be `http://<TAILSCALE-IP>:2283` (it pointed at the old `.108` until 4 Dec 2026).
2. The `IMMICH_API_KEY` must belong to the Immich user who owns the photos. A key from an account with no photos authenticates fine but every search returns nothing (this happened until 4 Dec 2026, when the key was replaced).

### Chat: a local service tag says the key was rejected, or a service isn't used
Check the key is in `.env.local` (`grep -c '^PAPERLESS_TOKEN=' .env.local`, never `cat`). Test the module directly on CT123: `set -a; . ./.env.local; set +a; python3 -c "import sys; sys.path.insert(0,'/opt/hybrid-llm'); import local_services as L; print(L.uptime_status(True))"`. The Paperless token must belong to the account that owns the documents: a token for an account that can see few documents works but finds almost nothing.

### Chat: photo results show links but no thumbnails
The log shows `thumb HTTP 403 … Forbidden` and `/photo-thumb/… 502`. The Immich API key has restricted permissions and lacks **`asset.view`** (Immich: `Missing required permission: asset.view`). Search only needs `asset.read`, so links still work. Edit the key in Immich (Account Settings → API Keys) and tick `asset.view`; no restart needed.

### Chat server: no logs in journal after restart
`PYTHONUNBUFFERED=1` missing from `.env.local` — Python block-buffers stdout under systemd.

### Chat server: "model not found" on default sends
`DEFAULT_MODEL` in `.env.local` names a model that no longer exists in `ollama list`. Fix the line and restart `hybrid-llm`. Same failure mode applies to AnythingLLM's system default (`OllamaLLMModelPref`) and per-workspace `chatModel`; fix via the API or UI.

### AnythingLLM crash loop: `TypeError … paths[0] … Received undefined` at `collector/utils/files/index.js:12`
`STORAGE_DIR` env missing from `docker run`. It is required, not image-baked.

### AnythingLLM: stored credentials/API keys gone after a move
`SIG_KEY`/`SIG_SALT` changed — the old `.env` wasn't carried across. Restore the original `.env` (this is why `.env.bak` exists).

### Immich: "machine learning service version mismatch" / ML requests rejected
CT112 and the CT125 image tag have diverged. Re-tag CT125 to the exact server version.

### Immich ML logs: `pthread_setaffinity_np failed … error code 22` spam
Benign — ORT cannot set CPU affinity inside an unprivileged LXC. Silenced by the explicit thread-count envs; if they've been dropped from the run command, re-add them.

### Immich ML: jobs run but slowly, `intel_gpu_top` Compute idle
OpenVINO fell back to CPU. Check the container sees `/dev/dri/renderD129` (`docker exec immich-ml ls -l /dev/dri`), the `--group-add 44` is present, and the LXC still carries `dev0:`.

### Plex transcode stutters during big ML jobs
VRAM contention on the shared 4 GB A310. `MODEL_TTL=600` bounds it; for a one-off bulk re-index, consider pausing Plex or running the job overnight.

### `/mnt/storage` empty inside CT123/124
The pve3 host CIFS mount is down (oriel offline or creds issue). `mount /mnt/storage-oriel` on the host; `_netdev,nofail` means a failed mount doesn't block boot but leaves the bind empty.

### Docker won't start in a new LXC
Missing `features: nesting=1,keyctl=1`. Expected storage driver on the ZFS rootfs is `overlayfs` (native); `vfs` indicates a problem.

---

## 8. Backlog / Future Enhancements

- Settings modal still shows an unused "Ollama endpoint" box (old .150 default) — remove or wire up.
- Chat ideas: stop button, image upload, thinking toggle, regenerate/edit.
- Optional: local speech for HA Assist (Whisper/Piper) — not needed while voice isn't used.
- Disable the Fedora chat-server autostart hook; delete retained Fedora data dirs after the confidence window.
- Add CT123/124/125 to the pve3 vzdump schedule; verify SIG-key state is captured.
- Validate qwen3-embedding cross-lingual retrieval (CERA/Norwegian documents).
- Optional model-level failover (qwen → gemma → Claude) in `server.py`.
- Optional `--cap-add SYS_ADMIN` on AnythingLLM if URL scraping is needed.
- Optional small always-on model on the A310 (IPEX-LLM path) for overnight local chat — parked; 4 GB VRAM limits this severely.

---

## 9. Change History

| Version | Date | Change |
|---|---|---|
| v1 | May 2026 | Initial Fedora-hosted build. |
| v2 | June 2026 | Immich remote-ML on workstation GPU; AnythingLLM; Tailscale; persistence. |
| v3 | 11 July 2026 | Front-ends + Immich ML migrated to pve3 (CT123/124/125). Immich ML → OpenVINO on Arc A310, faces on GPU, single container. Chat server → systemd/non-root/.env.local; keys rotated. Model inventory corrected to `hybridai-*` + `bge-m3`. Boot chain fully automatic. |
| **v4** | **4 December 2026** | **Ollama → workstation .45, 0.40.19, bound to mgmt IP + firewalld allow-list; `qwen3.8:27b` default everywhere. Chat server: Onyx-style UI, rename, icons, read-only HA tools + tag. Home Assistant Assist on Ollama (preferred pipeline). AnythingLLM House workspace rebuilt. Immich address .108 → .21 corrected (docs and chat server). Chat default model now `DEFAULT_MODEL` in `.env.local`; stale model names removed from chat server and AnythingLLM. Stray secret line removed from CT123 `.env.local`.** |

---

## 10. Quick-Reference Card

```
CHAT     http://10.0.0.13:8765      CT123 bearnagh   systemctl (in CT): hybrid-llm.service
RAG      http://10.0.0.14:3001      CT124 lamagan    docker: anythingllm
PHOTO ML http://10.0.0.15:3003      CT125 chimneyrock docker: immich-ml (A310/OpenVINO)
OLLAMA   http://10.0.0.45:11434     workstation          systemctl: ollama (nightly off = cloud fallback)
IMMICH   http://<TAILSCALE-IP>:2283      CT112 (pve2)
HA       http://10.0.0.52:8123      VM113 (pve2)     Assist pipeline "Ollama" (preferred)

Default model: qwen3.8:27b (num_ctx 32768)    Embedder: qwen3-embedding:0.6b
Ollama CLI:    OLLAMA_HOST=10.0.0.45:11434 ollama ps
Ollama allow-list (firewalld): .13 .14 .50 .52 — --permanent needs --reload
GPU watch: intel_gpu_top -d drm:/dev/dri/card2   (Compute = ML, Video = Plex)
Golden rules: ML image tag == Immich version · never change the CLIP model ·
              STORAGE_DIR env is mandatory · SIG_KEY/SIG_SALT are unrecoverable
```

## 11. Source Code

The chat server's code is in `hybridai-chat-PUBLIC/` next to this runbook: `server.py` (page, Ollama and Claude loops, web, Home Assistant, Immich and file tools), `local_services.py` (read-only Paperless, Mealie, Uptime Kuma, *arr, Seerr, Plex and Audiobookshelf tools), `chat_memory.py` (memories and past-chat search), plus `.env.example`, a systemd unit and a README with install steps. Standard-library Python only. It has no login: keep it on the LAN or behind a VPN or an authenticating proxy.
