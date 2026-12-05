# HybridAI — a local-first family chat assistant

A small, dependency-free Python web app that puts a ChatGPT-style chat page in front of a
local [Ollama](https://ollama.com) model, and lets that model look things up in your own
self-hosted services: Home Assistant, Immich, Paperless-ngx, Mealie, Uptime Kuma, Sonarr,
Radarr, Seerr (Overseerr/Jellyseerr), Plex, Audiobookshelf and a local file share.

If the GPU machine is off, it falls back to Claude for general questions. **Home data never
goes to the cloud**: the fallback only gets web search, PubMed and weather.

Full write-up of the stack (hardware, Ollama tuning, AnythingLLM, troubleshooting):
`hybrid-llm-runbook-PUBLIC.md`.

## Features

- Chat page that works on desktop and phone (installable as a home-screen app), light and dark themes
- Streaming replies, saved chats with rename and delete, model picker
- **Tools**, all read-only:
  - Home Assistant: search entities, current state, history
  - Immich: photo search by description, with thumbnails in the chat
  - Paperless-ngx: full-text document search and OCR text
  - Mealie: recipe search, recipe details, meal plan
  - Uptime Kuma: what is up or down
  - Sonarr / Radarr / Seerr / Plex: upcoming episodes, "have we got…?", requests, what's playing
  - Audiobookshelf: library search and in-progress books
  - Local files: list, search, grep and read inside allowed folders only
  - Web: Brave, Tavily, Exa or DuckDuckGo; PubMed; OpenWeather
- **Memories**: "remember that…" saves a fact that every future chat knows (local model only)
- **Past chats**: "what did we decide last time about…?" searches earlier conversations
- **Reply badges**: each answer shows which model produced it (local or cloud) and coloured tags for the services it used, kept in chat history
- **Help page** listing what it can do, showing only the services you have configured

## How the privacy rule works

`server.py` has a `CLOUD_TOOLS` allowlist (web search, PubMed, weather). The Claude
request is built only from that list, and the Claude tool loop refuses any other tool even
if one is requested. Memories are added to the system prompt for Ollama calls only.

## Requirements

- Python 3.10 or newer. Standard library only.
- Optional: `pip install ddgs` for the DuckDuckGo search tool.
- An Ollama server with a tool-calling model (developed with `qwen3.8:27b` on a 24 GB GPU, `num_ctx` 32768).
- Optional: an Anthropic API key for the cloud fallback (the model is set by `CLAUDE_MODEL` in `server.py`).

## Install (Debian/Ubuntu LXC or VM)

```bash
sudo useradd --system --home /opt/hybrid-llm --shell /usr/sbin/nologin hybridllm
sudo mkdir -p /opt/hybrid-llm && sudo cp -r server.py local_services.py chat_memory.py static /opt/hybrid-llm/
sudo cp .env.example /opt/hybrid-llm/.env.local        # then edit it
sudo chown -R hybridllm:hybridllm /opt/hybrid-llm && sudo chmod 600 /opt/hybrid-llm/.env.local
sudo cp hybrid-llm.service /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now hybrid-llm
```

Open `http://<server>:8765`. To try it without installing:
`set -a; . ./.env.local; set +a; python3 server.py`.

## Configuration

Everything is in `.env.local`; see `.env.example`. Each service switches on only when its
URL **and** key are set, so start with just `OLLAMA_ENDPOINT` and add services one at a time.
Use read-only or least-privilege keys where the service supports them. For example, an Immich
key needs only `asset.read` and `asset.view`.

## Security

- **There is no login.** The server listens on all interfaces on port 8765. Run it on a trusted
  LAN or behind a VPN, or put it behind a reverse proxy that adds authentication.
  **Do not expose it to the internet as it is.**
- Every service call is a GET request; nothing can be changed, downloaded or deleted.
- File tools resolve real paths and refuse anything outside `FS_ALLOWED_PATHS`, and files over 1 MB.
- Chats and memories are stored as plain JSON on the server; `memories.json` is written with mode 600.
- Keep `.env.local`, `chats/` and `memories.json` out of git (see `.gitignore`).

## Files

| File | What it is |
|---|---|
| `server.py` | HTTP server, chat page (HTML/CSS/JS inline), Ollama and Claude loops, web, Home Assistant, Immich and file tools |
| `local_services.py` | Read-only tools for Paperless, Mealie, Uptime Kuma, Sonarr, Radarr, Seerr, Plex, Audiobookshelf |
| `chat_memory.py` | Saved memories and past-chat search |
| `static/` | Icons |
| `.env.example` | All settings, with comments |
| `hybrid-llm.service` | systemd unit |
