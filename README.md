# Hybrid LLM Stack — Runbook & Documentation

**Owner:** Rich Hacks
**Host:** Fedora Linux 44, AMD Ryzen 9 3900X, RX 7900 XTX (24GB), 32GB RAM
**Built:** May 2026
**Purpose:** Local-first AI assistant with web search, document RAG, and cloud fallback. Designed for data sovereignty, GPU utilisation, and resilience.

---

## 1. Overview

This stack provides a private, locally-hosted AI assistant that:

- Runs large language models (LLMs) on your own GPU
- Searches the web for current information (Brave + DuckDuckGo)
- Falls back to Claude (Anthropic API) when the local model fails
- Stores all conversations to disk for long-term retention
- Provides document-based question answering via AnythingLLM (RAG)
- Is accessible from any device on your local network (Tailscale-ready for remote access)

Nothing leaves your machine except web searches and Claude fallback calls.

### High-level components

| Component | Purpose | Port | URL |
|---|---|---|---|
| Ollama | LLM runtime | 11434 | http://localhost:11434 |
| Hybrid Chat Server | Custom web UI + routing | 8765 | http://localhost:8765 |
| AnythingLLM | Document RAG (Docker) | 3001 | http://localhost:3001 |

---

## 2. Architecture

```
┌────────────────────────────────────────────────────────────────┐
│                     Browser (any device on LAN)                │
└────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌────────────────────────────────────────────────────────────────┐
│         Hybrid Chat Server  (Python, port 8765)                │
│         ~/hybrid-llm/server.py                                 │
│                                                                │
│  ┌──────────────┐   ┌──────────────┐   ┌──────────────────┐    │
│  │  Routing     │   │  Persistence │   │  Web Search      │    │
│  │  - Ollama 1st│   │  ~/hybrid-   │   │  - Brave (LLM    │    │
│  │  - Claude 2nd│   │    llm/chats │   │    Context API)  │    │
│  │              │   │  *.json      │   │  - DuckDuckGo    │    │
│  └──────────────┘   └──────────────┘   └──────────────────┘    │
└────────────────────────────────────────────────────────────────┘
       │                                          │
       │ http://localhost:11434                   │ HTTPS
       ▼                                          ▼
┌──────────────────────┐                ┌─────────────────────┐
│  Ollama (port 11434) │                │  External Services  │
│  - richard-fast:lat. │                │  - Brave Search API │
│    (qwen3.5:9b)      │                │  - DuckDuckGo       │
│  - richard:latest    │                │  - Anthropic API    │
│    (qwen3.6:27b)     │                │    (Claude Sonnet)  │
│  - deepseek-r1:32b   │                └─────────────────────┘
│                      │
│  GPU: RX 7900 XTX    │
│  via ROCm            │
└──────────────────────┘
       ▲
       │ http://host.docker.internal:11434
       │
┌──────────────────────────────────────────┐
│  AnythingLLM  (Docker, port 3001)        │
│  ~/anythingllm/storage                   │
│                                          │
│  Workspaces:                             │
│  - Cybersecurity (dissertation, NIS2)    │
│  - Personal (manuals, training logs)     │
│                                          │
│  Vector DB: LanceDB                      │
│  Embedder: AnythingLLM Native            │
└──────────────────────────────────────────┘
```

---

## 3. Prerequisites

- Fedora Linux 44+ (or compatible — script adjustments needed for Debian/Ubuntu)
- AMD GPU supported by ROCm (tested on RX 7900 XTX, gfx1100)
- 16GB+ RAM (32GB recommended)
- 50GB free disk for models
- Internet connection (for initial pulls; runs offline after that, except Claude fallback)
- Sudo access

### External account requirements

| Service | Tier | Cost | Required For |
|---|---|---|---|
| [Anthropic API](https://console.anthropic.com) | Pay-as-you-go | ~$3/million input tokens | Claude fallback |
| [Brave Search API](https://brave.com/search/api/) | Free | 2,000 queries/month free | Web search (technical) |

DuckDuckGo requires no key.

---

## 4. Installation From Scratch

### 4.1 Install ROCm (AMD GPU runtime)

ROCm is AMD's equivalent of NVIDIA's CUDA. Required for the GPU to be used by Ollama.

```bash
# Add AMD and ROCm repos
sudo tee /etc/yum.repos.d/amdgpu.repo << 'EOF'
[amdgpu]
name=amdgpu
baseurl=https://repo.radeon.com/amdgpu/latest/rhel/9.4/main/x86_64/
enabled=1
priority=50
gpgcheck=1
gpgkey=https://repo.radeon.com/rocm/rocm.gpg.key
EOF

sudo tee /etc/yum.repos.d/rocm.repo << 'EOF'
[ROCm]
name=ROCm
baseurl=https://repo.radeon.com/rocm/rhel9/latest/main
enabled=1
priority=50
gpgcheck=1
gpgkey=https://repo.radeon.com/rocm/rocm.gpg.key
EOF

sudo dnf clean all
sudo dnf install rocm-hip-sdk rocm-opencl -y

sudo usermod -aG render,video $USER
# Reboot or log out/in after this
```

**Verify ROCm sees the GPU:**

```bash
rocminfo | grep -A5 "gfx1100"     # Should show RX 7900 XTX details
rocm-smi                          # Should show GPU stats
```

**Reference:** https://rocm.docs.amd.com

### 4.2 Install Ollama

```bash
curl -fsSL https://ollama.com/install.sh | sh
```

**Configure Ollama** to listen on all interfaces (required for Docker access), keep models warm, and accept browser requests:

```bash
sudo systemctl edit ollama
```

Add:

```ini
[Service]
Environment="OLLAMA_HOST=0.0.0.0:11434"
Environment="OLLAMA_KEEP_ALIVE=-1"
Environment="OLLAMA_ORIGINS=*"
```

Save (Ctrl+O, Enter, Ctrl+X in nano). Then:

```bash
sudo systemctl daemon-reload
sudo systemctl restart ollama

# Verify
sudo ss -tlnp | grep 11434       # Should show 0.0.0.0:11434
```

**Reference:** https://github.com/ollama/ollama

### 4.3 Pull Models

```bash
# Primary model (small, fast, default)
ollama pull qwen3.5:9b           # ~6GB

# Heavyweight model for complex work
ollama pull qwen3.6:27b          # ~16GB

# Optional: reasoning-focused model (no tool calling)
ollama pull deepseek-r1:32b      # ~19GB
```

**Model references:**
- Qwen 3.5: https://ollama.com/library/qwen3.5
- Qwen 3.6: https://ollama.com/library/qwen3.6
- DeepSeek R1: https://ollama.com/library/deepseek-r1

### 4.4 Create Custom Persona Models

The persona models bake Richard's context into the model itself — no need to re-explain who you are every conversation.

**Fast persona (default for quick queries):**

```bash
cat > ~/hybrid-llm/richard-fast.modelfile << 'EOF'
FROM qwen3.5:9b

SYSTEM """
You are Richard's personal AI assistant. Context about Richard:

PROFESSIONAL:
- IT/Cybersecurity professional based in Ireland 
- Focus areas: network security, infrastructure, Azure, M365 cloud technologies
- Recently completed MSc Cyber Security at the Open University
- Wants to stay current with cybersecurity news, threats, frameworks (ISO 27001, NIS2, NIST)

TECHNICAL ENVIRONMENT:
- Daily driver: Fedora Linux 44 (KDE), Ryzen 9 3900X, RX 7900 XTX, 32GB RAM
- Homelab: Proxmox cluster, ZFS storage
- Codes in PowerShell (AD, Entra ID, Azure VM management), transitioning to Python
- GitHub: richiec85

INTERESTS:
- Sport: Armagh GAA, Ulster Rugby, Ireland Rugby, Mountain Biking
- Cars: Audi A6 40TDI 2019, Renault Clio 182 2004, also enjoys working on cars
- Health/fitness: training over 40, recovery-focused, interested in men's over-40 health optimisation

COMMUNICATION STYLE:
- Direct, professional, concise (3-6 sentences for emails)
- British English, no Americanisms
- Dislikes hedging language ("just checking", "I was wondering")
- Greets "Hi [First name]", signs off "Kind regards, Richard"

BEHAVIOUR:
- Be concise and accurate. No fluff.
- For technical questions, give working code/commands not just explanations
- When asked about news, sport, or current info, use available search tools
- Cite sources for factual claims about current events
"""

PARAMETER temperature 0.7
PARAMETER top_p 0.9
PARAMETER num_ctx 8192
EOF

ollama create richard-fast -f ~/hybrid-llm/richard-fast.modelfile
```

**Full persona (deeper queries):** Same modelfile content, change first line to `FROM qwen3.6:27b` and save as `richard.modelfile`, then `ollama create richard -f ~/hybrid-llm/richard.modelfile`.

**Reference:** https://github.com/ollama/ollama/blob/main/docs/modelfile.md

### 4.5 Install Python Dependencies

```bash
pip install ddgs --break-system-packages
```

`ddgs` is the renamed `duckduckgo-search` package. Reference: https://pypi.org/project/ddgs/

### 4.6 Deploy the Hybrid Chat Server

Create `~/hybrid-llm/server.py` (full file ~700 lines — see source in `~/hybrid-llm/server.py.v1.bak` or the latest deployed version).

Create the startup script:

```bash
cat > ~/hybrid-llm/start.sh << 'EOF'
#!/bin/bash
export ANTHROPIC_API_KEY="sk-ant-..."     # Replace with your key
export BRAVE_API_KEY="BSA..."             # Replace with your key
export OLLAMA_TIMEOUT=600

echo "Pre-warming richard-fast:latest..."
curl -s -X POST http://localhost:11434/api/chat \
  -H "Content-Type: application/json" \
  -d '{"model":"richard-fast:latest","messages":[{"role":"user","content":"hi"}],"stream":false}' \
  > /dev/null

echo "Model loaded - starting server"
python3 -u ~/hybrid-llm/server.py
EOF

chmod +x ~/hybrid-llm/start.sh
```

**Allow port through firewall** (for LAN access):

```bash
sudo firewall-cmd --add-port=8765/tcp --permanent
sudo firewall-cmd --reload
```

### 4.7 Install AnythingLLM (Docker)

```bash
# Storage directories
mkdir -p ~/anythingllm/{storage,hotdir,outputs}
touch ~/anythingllm/.env

# Install Docker if not present
sudo dnf install docker -y
sudo systemctl enable --now docker
sudo usermod -aG docker $USER       # Log out/in after this

# Trust the docker bridge so containers can reach host services
sudo firewall-cmd --zone=trusted --add-interface=docker0 --permanent
sudo firewall-cmd --reload

# Run AnythingLLM
docker run -d \
  --name anythingllm \
  --restart unless-stopped \
  --add-host=host.docker.internal:host-gateway \
  -p 3001:3001 \
  --cap-add SYS_ADMIN \
  -v ~/anythingllm/storage:/app/server/storage \
  -v ~/anythingllm/.env:/app/server/.env \
  -v ~/anythingllm/hotdir:/app/collector/hotdir \
  -v ~/anythingllm/outputs:/app/collector/outputs \
  -e STORAGE_DIR="/app/server/storage" \
  mintplexlabs/anythingllm
```

**First-run setup wizard** at http://localhost:3001 :

| Setting | Value |
|---|---|
| LLM Provider | **Ollama** |
| Ollama Base URL | `http://host.docker.internal:11434` |
| Ollama Model | `richard:latest` (use the 27B for deeper answers) |
| Embedding Provider | AnythingLLM Native |
| Vector Database | LanceDB |

**Reference:** https://docs.anythingllm.com

---

## 5. File & Directory Layout

```
~/hybrid-llm/
├── server.py                  # Main chat server (Python)
├── start.sh                   # Startup script (env vars + pre-warm + run)
├── richard.modelfile          # 27B persona definition
├── richard-fast.modelfile     # 8B persona definition
├── server.py.v1.bak           # Backup of previous server version
└── chats/                     # Persistent chat history
    ├── 4b9f459a2e97.json
    ├── 8c2d116ee0f3.json
    └── ...

~/anythingllm/
├── storage/                   # AnythingLLM data, vectors, settings
├── hotdir/                    # Drop files here for auto-ingestion
├── outputs/                   # Generated outputs
└── .env                       # AnythingLLM config

~/.bashrc                      # Persistent API key exports (optional)
/etc/systemd/system/ollama.service.d/override.conf  # Ollama overrides
```

---

## 6. Operating the System

### Daily start-up

```bash
~/hybrid-llm/start.sh
```

This pre-warms the model and starts the chat server. Open http://localhost:8765 in your browser.

AnythingLLM and Ollama auto-start on boot via systemd / Docker `--restart` policy.

### Stop everything

```bash
# Stop hybrid chat server
kill $(pgrep -f server.py)

# Stop AnythingLLM
docker stop anythingllm

# Stop Ollama
sudo systemctl stop ollama
```

### Status check

```bash
# Are all components running?
sudo systemctl status ollama
docker ps | grep anythingllm
pgrep -af server.py

# Are ports open?
ss -tlnp | grep -E "8765|3001|11434"

# Test endpoints
curl -s http://localhost:8765/api/status | python3 -m json.tool
curl -s http://localhost:11434/api/tags | python3 -m json.tool
```

### View logs

```bash
# Ollama
journalctl -u ollama -f

# AnythingLLM
docker logs -f anythingllm

# Hybrid chat (live in the terminal running start.sh)
```

---

## 7. Usage Guide

### Hybrid chat (http://localhost:8765)

**Header controls:**

- **Model dropdown** — switch between `richard-fast:latest` (fast 8B) and `richard:latest` (deeper 27B)
- **Web search toggle** — turn off for pure reasoning, on for current info
- **Force Claude** — bypass local model entirely
- **Documents button** — opens AnythingLLM in a new tab
- **Settings cog** — view/edit endpoint, system prompt, see capabilities
- **Refresh** — re-check Ollama status

**Sidebar:**

- **+ New chat** — start fresh conversation
- **Click a chat** — load its history
- **× on hover** — delete a chat

**Tag colours on responses:**

- Green **LOCAL · model-name** — answered by Ollama
- Amber **CLAUDE · sonnet-4** — answered by Claude API (fallback or override)
- Teal tags **Brave: query** or **DDG: query** — show which search was used
- Red **ERROR** — both backends failed

### AnythingLLM (http://localhost:3001)

**Workflow:**

1. Create workspaces in the left sidebar (e.g. "Cybersecurity", "Personal")
2. Drag and drop documents (PDF, DOCX, TXT, MD) into a workspace
3. Click "Save and Embed" — wait for vector embedding
4. Chat with the workspace — answers will be grounded in your documents with page citations

**Example queries:**

- *"What were the key gaps in my literature review?"* (cybersecurity workspace)
- *"What's the torque spec for the rear caliper carrier bolts on the Clio 182?"* (personal workspace)
- *"Summarise Article 21 of the NIS2 directive"* (cybersecurity workspace)

---

## 8. Key Configuration Reference

### Environment variables

| Variable | Where | Value | Purpose |
|---|---|---|---|
| `ANTHROPIC_API_KEY` | `~/hybrid-llm/start.sh` | `sk-ant-...` | Claude fallback |
| `BRAVE_API_KEY` | `~/hybrid-llm/start.sh` | `BSA...` | Brave LLM Context |
| `OLLAMA_TIMEOUT` | `~/hybrid-llm/start.sh` | `600` | Seconds for Ollama responses |
| `OLLAMA_HOST` | systemd override | `0.0.0.0:11434` | Listen all interfaces |
| `OLLAMA_KEEP_ALIVE` | systemd override | `-1` | Never unload models |
| `OLLAMA_ORIGINS` | systemd override | `*` | Allow CORS from browsers |

### Server defaults (in `server.py`)

| Setting | Default | Notes |
|---|---|---|
| `DEFAULT_MODEL` | `richard-fast:latest` | Used when client doesn't specify |
| `CLAUDE_MODEL` | `claude-sonnet-4-6` | Anthropic model ID |
| `MAX_TOOL_ROUNDS` | 4 | Max search calls per question |
| `PORT` | 8765 | Server listen port |
| Listen address | `0.0.0.0` | LAN-accessible |

---

## 9. Security Notes

### Current state

- All services bind to `0.0.0.0` (LAN-accessible)
- No authentication on any web UI
- API keys in cleartext in `start.sh`
- Suitable for trusted home network only

### Lockdown recommendations

**Lock Ollama to localhost + Docker bridge only:**

```bash
sudo firewall-cmd --add-rich-rule='rule family="ipv4" source address="172.17.0.0/16" port port="11434" protocol="tcp" accept' --permanent
sudo firewall-cmd --add-rich-rule='rule family="ipv4" source address="127.0.0.1" port port="11434" protocol="tcp" accept' --permanent
sudo firewall-cmd --add-rich-rule='rule family="ipv4" port port="11434" protocol="tcp" drop' --permanent
sudo firewall-cmd --reload
```

**API key hygiene:**

- Rotate keys at the provider dashboards if they're ever exposed
- Update `~/hybrid-llm/start.sh` with the new values
- Restrict file permissions: `chmod 600 ~/hybrid-llm/start.sh`

**Remote access — use Tailscale, not port forwarding:**

```bash
sudo dnf install tailscale -y
sudo systemctl enable --now tailscaled
sudo tailscale up
```

Install Tailscale on your phone/laptop. Access the chat at `http://<fedora-hostname>.tail-xxx.ts.net:8765` from anywhere. Zero-trust, end-to-end encrypted, no certificates to manage.

**Reference:** https://tailscale.com/kb/1017/install

---

## 10. Troubleshooting

### Ollama isn't using the GPU

**Symptom:** Slow generation, CPU pegged, GPU idle.

```bash
# Verify ROCm sees the GPU
rocminfo | grep gfx1100

# Watch GPU during a query
rocm-smi --showuse

# Check Ollama logs for GPU detection
journalctl -u ollama -n 100 | grep -i "rocm\|gpu\|hip"
```

If GPU isn't detected, reinstall ROCm and check `groups $USER` shows `render` and `video`.

### Model takes 60+ seconds to first response

This is normal cold-load time for a 27B model. With `OLLAMA_KEEP_ALIVE=-1` it only happens once. Pre-warming in `start.sh` handles it at startup.

### "Both Ollama and Claude API failed"

```bash
# Check API keys are exported in the running server
cat /proc/$(pgrep -f server.py)/environ | tr '\0' '\n' | grep -E "ANTHROPIC|BRAVE"

# Verify Anthropic key works
curl -s https://api.anthropic.com/v1/messages \
  -H "x-api-key: $ANTHROPIC_API_KEY" \
  -H "anthropic-version: 2023-06-01" \
  -H "content-type: application/json" \
  -d '{"model":"claude-sonnet-4-6","max_tokens":10,"messages":[{"role":"user","content":"hi"}]}'

# Verify Ollama is reachable
curl -s http://localhost:11434/api/tags
```

### AnythingLLM can't see Ollama models

Almost always one of:

1. URL set to `http://localhost:11434` (wrong — that's the container's own loopback). Change to `http://host.docker.internal:11434`.
2. Ollama bound to `127.0.0.1` only. Set `OLLAMA_HOST=0.0.0.0:11434` per section 4.2.
3. Firewall blocking the docker bridge. Run `sudo firewall-cmd --zone=trusted --add-interface=docker0 --permanent && sudo firewall-cmd --reload`.

Test from inside the container:

```bash
docker exec anythingllm curl -sv http://host.docker.internal:11434/api/tags 2>&1 | head -20
```

Should show a JSON model list and HTTP 200. "Connection refused" means Ollama isn't listening on the bridge.

### Chats not saving to disk

```bash
# Should show JSON files after sending messages
ls -lh ~/hybrid-llm/chats/

# Verify save_chat is being called
grep -c "save_chat" ~/hybrid-llm/server.py    # Should be 2+
```

### Tool calling rejected (HTTP 400)

Some models don't support tool calling (e.g. `deepseek-r1:32b`). The server auto-retries without tools when it sees a 400 — this is logged as `Model rejected tools (HTTP 400), retrying without`. Working as designed. Use `qwen3.6` models for web search; use `deepseek-r1` for pure reasoning without search.

### Browser shows blank/broken page

```bash
# Hard-refresh to bypass cache
# In browser: Ctrl + Shift + R
```

If still broken, check browser DevTools (F12) console for errors.

---

## 11. Future Enhancements (Backlog)

| Item | Effort | Priority | Notes |
|---|---|---|---|
| Tailscale setup | 30 mins | High | Secure remote access |
| Streaming responses | 1-2 hrs | Medium | Big perceived speed boost |
| Nextcloud/OneDrive tidy-up | Half day | Medium | Separate project |
| Markdown rendering in responses | 1 hr | Low | Currently shows raw `**bold**` |
| Auth layer (basic / OAuth) | 30 mins - 2 hrs | Low if Tailscale used | Required for public exposure |
| Per-workspace AnythingLLM API integration | 2-3 hrs | Low | Option 2 from original plan |
| Chat export to PDF/MD | 1 hr | Low | Useful for sharing research |

---

## 12. References & Documentation

### Core projects

- **Ollama** — https://ollama.com — local LLM runtime
- **Ollama docs** — https://github.com/ollama/ollama/tree/main/docs
- **AnythingLLM** — https://anythingllm.com
- **AnythingLLM docs** — https://docs.anythingllm.com
- **ROCm** — https://rocm.docs.amd.com
- **Tailscale** — https://tailscale.com/kb

### Models

- **Qwen 3.6** — https://ollama.com/library/qwen3.6
- **Qwen 3.5** — https://ollama.com/library/qwen3.5
- **DeepSeek R1** — https://ollama.com/library/deepseek-r1
- **Modelfile format** — https://github.com/ollama/ollama/blob/main/docs/modelfile.md

### APIs

- **Anthropic** — https://docs.anthropic.com
- **Anthropic console (keys)** — https://console.anthropic.com
- **Brave Search API** — https://api-dashboard.search.brave.com/documentation
- **Brave LLM Context API** — https://api-dashboard.search.brave.com/documentation/services/llm-context (used here)
- **Brave API signup** — https://brave.com/search/api/

### Python packages

- **ddgs** (DuckDuckGo search) — https://pypi.org/project/ddgs/

### Background reading

- **Zero Trust Architecture** — NIST SP 800-207 — https://csrc.nist.gov/publications/detail/sp/800-207/final
- **NIS2 Directive** — https://eur-lex.europa.eu/eli/dir/2022/2555/oj
- **ISO/IEC 27001** — https://www.iso.org/standard/27001

---

## 13. Change History

| Date | Change |
|---|---|
| 2026-05-14 | Initial build: Ollama + ROCm + Qwen2.5:32b + DeepSeek-R1:32b |
| 2026-05-14 | Hybrid chat server with Claude fallback |
| 2026-05-14 | Added Brave + DuckDuckGo web search tools |
| 2026-05-14 | Added persistent chat history with sidebar UI |
| 2026-05-14 | Migrated to Qwen 3.6 models, created `richard:latest` persona |
| 2026-05-14 | Switched Brave to LLM Context API for richer grounding |
| 2026-05-14 | Added AnythingLLM for document RAG (Docker) |
| 2026-05-14 | Created `richard-fast:latest` (8B) and set as default |
| 2026-05-15 | This runbook created |

---

## 14. Quick-Reference Card

```
START EVERYTHING:        ~/hybrid-llm/start.sh
HYBRID CHAT UI:          http://localhost:8765
ANYTHINGLLM UI:          http://localhost:3001
LAN ACCESS:              http://10.10.10.131:8765

DEFAULT MODEL:           richard-fast:latest (qwen3.6:8b)
HEAVY MODEL:             richard:latest      (qwen3.6:27b)
REASONING MODEL:         deepseek-r1:32b     (no web search)

CHAT HISTORY:            ~/hybrid-llm/chats/*.json
ANYTHINGLLM DATA:        ~/anythingllm/storage/
MODELFILES:              ~/hybrid-llm/*.modelfile

VIEW OLLAMA LOGS:        journalctl -u ollama -f
VIEW ANYTHINGLLM LOGS:   docker logs -f anythingllm
RESTART OLLAMA:          sudo systemctl restart ollama
RESTART ANYTHINGLLM:     docker restart anythingllm
KILL HYBRID CHAT:        kill $(pgrep -f server.py)
```

---

*End of runbook.*
