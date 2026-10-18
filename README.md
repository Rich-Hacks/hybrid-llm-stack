# Hybrid LLM Stack — Runbook & Documentation (v2.1)
 
**Owner:** Richard Carragher
**Host:** Fedora Linux 44 workstation `fedhome` — AMD Ryzen 9 3900X, RX 7900 XTX (24GB), 32GB RAM · `enp5s0` **10.10.10.45** (wired, primary), `wlp4s0` 10.10.10.46 (Wi-Fi), Tailscale 100.125.232.66
**Built:** May 2026 · **Last updated:** 11 October 2026
**Purpose:** Local-first AI assistant with web search, document RAG, photo ML, and cloud fallback. Designed for data sovereignty, GPU utilisation, and resilience.
 
> **Status — read first (11 Oct 2026).**
> - **Since 11 Jul 2026 only Ollama runs on `fedhome`.** The application tier moved to `pve3`: CT123 `bearnagh` 10.10.10.13 (hybrid chat server, systemd unit, keys in `/opt/hybrid-llm/.env.local`), CT124 `lamagan` 10.10.10.14 (AnythingLLM, bge-m3 embedder), CT125 `chimneyrock` 10.10.10.15 (Immich ML on the Arc A310 via OpenVINO). See `ARCHITECTURE.md` (pve3 guest table).
> - The Fedora chat server, `~/anythingllm` and the ROCm Immich ML container are **kept stopped as rollback** until the confidence window closes (`TASKS_REMINDERS.md`, LLM Stack). §4.6, §4.7 and §4.10 below describe that Fedora deployment — historical/rollback reference only.
> - **Workstation IP is 10.10.10.45.** Earlier revisions of this runbook said 10.10.10.131, and the chat-server defaults and some notes said .150 — both are stale. Anything pointing at Ollama must use `http://10.10.10.45:11434`.
> - Open: chat server Documents-button + endpoint-default fix in `server.py` (~L742/L750 → AnythingLLM .14, Ollama .45); disable the Fedora chat-server autostart hook; re-verify `KEEP_ALIVE` after every Ollama upgrade.
 
---
 
## 0. Quick Start
 
### Start everything
 
On `fedhome` only Ollama needs to be up (it is `systemctl enable`d):
 
```bash
sudo systemctl start ollama              # if not running
sudo ss -tlnp | grep 11434               # must show 0.0.0.0:11434 (CT123/CT124 reach it over the LAN)
```
 
The chat server (CT123), AnythingLLM (CT124) and Immich ML (CT125) start with their containers on `pve3`.
 
<details><summary>Historical — Fedora-hosted start sequence (pre-11 Jul 2026 / rollback)</summary>
```bash
ls /mnt/storage || sudo mount /mnt/storage
sudo systemctl start docker
docker start anythingllm
docker start immich_machine_learning
sudo systemctl start ollama
~/hybrid-llm/start.sh
```
</details>
### Use it
 
| What | Where |
|---|---|
| Chat UI | CT123 `bearnagh` (10.10.10.13), LAN or Tailscale |
| Documents / RAG | CT124 `lamagan` (10.10.10.14) |
| Immich ML endpoint | CT125 `chimneyrock` (10.10.10.15) — consumed by Immich CT112, not browsed |
| Ollama API | http://10.10.10.45:11434 |
| Family guide | `hybrid-llm-family-guide.md` |
 
### Shut down (workstation)
 
```bash
sudo systemctl stop ollama               # frees VRAM/RAM; chat server falls back to Claude while it is down
```
 
### Boot dependency chain (current)
 
```
fedhome:  Ollama            → systemctl enabled → automatic
pve3:     CT123 chat server → onboot + systemd  → automatic
pve3:     CT124 AnythingLLM → onboot + Docker   → automatic
pve3:     CT125 Immich ML   → onboot            → automatic
```
 
---
 
## 1. Overview
 
This stack provides a private, locally-hosted AI assistant that:
 
- Runs large language models (LLMs) on your own GPU
- Searches the web for current information (Brave LLM Context + DuckDuckGo)
- Reads, lists, and searches files on local/CIFS storage (sandboxed)
- Falls back to Claude (Anthropic API) when the local model fails
- Stores all conversations to disk with a sidebar chat history
- Provides document-based Q&A via AnythingLLM (RAG)
- Accelerates Immich photo ML (Smart Search, face detection) on a GPU
- Is installable as a PWA app on phones and accessible anywhere via Tailscale
### Components
 
| Component | Purpose | Port | Where (current) | Where (May–Jul 2026) |
|---|---|---|---|---|
| Ollama | LLM runtime | 11434 | `fedhome` 10.10.10.45 (systemd) | same |
| Hybrid Chat Server | Custom web UI + routing | 8765 | CT123 `bearnagh` .13 (systemd) | Fedora (manual `start.sh`) |
| AnythingLLM | Document RAG | 3001 | CT124 `lamagan` .14 (Docker-in-LXC) | Fedora (Docker) |
| Immich ML (remote) | Photo ML on GPU | 3003 | CT125 `chimneyrock` .15 (OpenVINO, Arc A310) | Fedora (Docker, ROCm) |
| Immich server | Photo management | 2283 | CT112 `immich` (pve2) | same |
 
---
 
## 2. Architecture
 
Current: browser/PWA → CT123 chat server → Ollama on `fedhome` (:11434) or Claude API; CT123 → CT124 AnythingLLM for documents; Immich CT112 → CT125 for ML. The diagram below is the original single-host layout; the boxes are unchanged, only their hosts moved.
 
```
┌────────────────────────────────────────────────────────────────┐
│            Browser / PWA (any device, LAN or Tailscale)        │
└────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌────────────────────────────────────────────────────────────────┐
│         Hybrid Chat Server  (Python, port 8765)  [now CT123]   │
│  ┌──────────────┐ ┌──────────────┐ ┌─────────────────────────┐ │
│  │  Routing     │ │  Persistence │ │  Tools                  │ │
│  │  Ollama 1st  │ │  chats/      │ │  search_brave (LLM ctx) │ │
│  │  Claude 2nd  │ │  *.json      │ │  search_ddg             │ │
│  │              │ │              │ │  list/search/grep/read  │ │
│  │              │ │              │ │  _files (/mnt/storage)  │ │
│  └──────────────┘ └──────────────┘ └─────────────────────────┘ │
└────────────────────────────────────────────────────────────────┘
       │                                          │
       ▼ 10.10.10.45:11434                        ▼ HTTPS
┌──────────────────────┐                ┌─────────────────────┐
│ Ollama  [fedhome]    │                │ External services   │
│  richard-fast (8B) ★ │                │  Brave Search API   │
│  richard (27B)       │                │  DuckDuckGo (ddgs)  │
│  deepseek-r1:32b     │                │  Anthropic API      │
│  GPU: RX 7900 XTX    │                └─────────────────────┘
└──────────────────────┘
       ▲ 10.10.10.45:11434
┌──────────────────────────────────────────┐
│ AnythingLLM (:3001)  [now CT124]         │
│  Workspaces: Cybersecurity, Personal     │
│  Embedder: bge-m3                        │
└──────────────────────────────────────────┘
 
┌──────────────────────────────────────────┐     ┌────────────────────┐
│ Immich ML (:3003)  [now CT125, OpenVINO] │◄────│ Immich (CT112,     │
│  CLIP: ViT-B-16-SigLIP2__webli           │     │ :2283) sends       │
│  Faces: buffalo_l                        │     │ previews for GPU   │
│  GPU: Arc A310 (was RX 7900 XTX/ROCm)    │     │ inference          │
└──────────────────────────────────────────┘     └────────────────────┘
```
 
---
 
## 3. Prerequisites
 
- Fedora Linux 44+ (adjust scripts for Debian/Ubuntu)
- AMD GPU supported by ROCm (tested: RX 7900 XTX, gfx1100)
- 32GB RAM recommended
- 100GB+ free disk for models (~40GB)
- Sudo access
### External accounts
 
| Service | Tier | Cost | For |
|---|---|---|---|
| [Anthropic API](https://console.anthropic.com) | Pay-as-you-go | ~$3/M input tokens | Claude fallback |
| [Brave Search API](https://brave.com/search/api/) | Free | 2,000 queries/mo | Web search |
| [Tailscale](https://tailscale.com) | Free (personal) | — | Remote access |
 
DuckDuckGo requires no key.
 
---
 
## 4. Installation From Scratch
 
### 4.1 ROCm (AMD GPU runtime)
 
```bash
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
# Reboot or re-login
 
# Verify
rocminfo | grep -A5 "gfx1100"
rocm-smi
```
 
Reference: https://rocm.docs.amd.com
 
### 4.2 Ollama
 
```bash
curl -fsSL https://ollama.com/install.sh | sh
sudo systemctl edit ollama
```
 
Add:
 
```ini
[Service]
Environment="OLLAMA_HOST=0.0.0.0:11434"
Environment="OLLAMA_KEEP_ALIVE=-1"
Environment="OLLAMA_ORIGINS=*"
```
 
```bash
sudo systemctl daemon-reload && sudo systemctl restart ollama
sudo ss -tlnp | grep 11434   # must show 0.0.0.0:11434
```
 
Notes:
- `OLLAMA_HOST=0.0.0.0` is required so CT123 (chat server) and CT124 (AnythingLLM) on pve3 can reach Ollama over the LAN. `OLLAMA_HOST` takes a single address, so binding to 10.10.10.45 alone would break local use — restrict by firewall instead (§9).
- `OLLAMA_KEEP_ALIVE=-1` keeps models in memory (no cold starts). Trade-off: holds 6-8GB RAM permanently — release temporarily with `curl -s http://localhost:11434/api/chat -d '{"model":"richard-fast:latest","keep_alive":0}'` during RAM-heavy jobs.
- Ollama upgrades reset this override — re-check after every upgrade.
Reference: https://github.com/ollama/ollama
 
### 4.3 Models
 
```bash
ollama pull qwen3.6:8b        # fast default base (~5GB)
ollama pull qwen3.6:27b       # heavyweight base (~16GB)
ollama pull deepseek-r1:32b   # optional reasoning model, no tool calling (~19GB)
```
 
### 4.4 Persona models
 
Two custom models bake Richard's context in. Both share the same SYSTEM block (professional context, technical environment, interests, communication style, behaviour rules) — see `~/hybrid-llm/richard-fast.modelfile` for the canonical copy.
 
```bash
# Fast (default): FROM qwen3.6:8b, PARAMETER num_ctx 8192
ollama create richard-fast -f ~/hybrid-llm/richard-fast.modelfile
 
# Deep: identical but FROM qwen3.6:27b
ollama create richard -f ~/hybrid-llm/richard.modelfile
```
 
Modelfile reference: https://github.com/ollama/ollama/blob/main/docs/modelfile.md
 
### 4.5 Python dependencies
 
```bash
pip install ddgs --break-system-packages       # DuckDuckGo search (renamed from duckduckgo-search)
pip install pillow --break-system-packages     # PWA icon generation (optional)
```
 
### 4.6 Hybrid chat server — *historical (Fedora); now CT123 `bearnagh`*
 
> Production now runs on CT123 under a systemd unit with `/opt/hybrid-llm/.env.local` (chmod 600) — keys rotated during the July migration. The Fedora copy below is rollback only; do not restart it while CT123 is live (both would answer on different hosts and confuse clients).
 
Key features of `server.py`:
- Ollama-first routing with Claude API fallback (`claude-sonnet-4-6`)
- Brave **LLM Context API** (`/res/v1/llm/context`) — pre-extracted page content, not snippets
- DuckDuckGo via `ddgs`
- Filesystem tools (see §7)
- Persistent chats with sidebar (`chats/*.json`)
- PWA manifest, icons, and service worker
- HTTP 400 tool-rejection auto-retry (for models without tool calling); default model `richard-fast:latest`
Fedora startup script (rollback):
 
```bash
cat > ~/hybrid-llm/start.sh << 'EOF'
#!/bin/bash
source ~/hybrid-llm/.env.local   # keys live here, not in this script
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
 
# Secrets file (NOT in git) — populate with an editor, never echo keys into shell history
touch ~/hybrid-llm/.env.local && chmod 600 ~/hybrid-llm/.env.local
#   export ANTHROPIC_API_KEY=...
#   export BRAVE_API_KEY=...
```
 
### 4.7 AnythingLLM (Docker) — *historical (Fedora); now CT124 `lamagan`*
 
> Production runs on CT124 (Docker-in-LXC, bge-m3 embedder) and talks to Ollama at `http://10.10.10.45:11434`. `~/anythingllm` on Fedora is the rollback copy — back up its `.env` (SIG_KEY/SIG_SALT) before deleting it.
 
```bash
mkdir -p ~/anythingllm/{storage,hotdir,outputs}
mkdir -p ~/anythingllm/storage/documents/custom-documents
sudo dnf install docker docker-compose-plugin -y
sudo systemctl enable --now docker
sudo usermod -aG docker $USER   # re-login after
 
docker run -d \
  --name anythingllm \
  --restart unless-stopped \
  --add-host=host.docker.internal:host-gateway \
  -p 3001:3001 \
  --cap-add SYS_ADMIN \
  --security-opt label=disable \
  -v ~/anythingllm/storage:/app/server/storage:z \
  -v ~/anythingllm/.env:/app/server/.env:z \
  -v ~/anythingllm/hotdir:/app/collector/hotdir:z \
  -v ~/anythingllm/outputs:/app/collector/outputs:z \
  -v /mnt/storage:/app/storage-mount:ro \
  -e STORAGE_DIR="/app/server/storage" \
  mintplexlabs/anythingllm
```
 
Flag explanations (hard-won — see Troubleshooting):
- `:z` on local volumes — shared SELinux label; without it, container recreation leaves stale MCS labels and the collector crash-loops
- `--security-opt label=disable` — required for the CIFS mount (CIFS files carry no SELinux context, labelling fails)
- `/mnt/storage` read-only — AnythingLLM reads all documents, can never modify them
- `.env` must exist as a FILE before first run, or Docker creates it as a root-owned directory
First-run wizard (Fedora era): LLM Provider = Ollama at `http://host.docker.internal:11434`, model `richard:latest`, embedder Native (since replaced by bge-m3), vector DB LanceDB. Workspaces: **Cybersecurity**, **Personal**.
 
Reference: https://docs.anythingllm.com
 
### 4.8 CIFS storage mount
 
`/etc/fstab` (or systemd automount) entry for the NAS share — critical mount options:
 
```
//10.10.10.32/storage  /mnt/storage  cifs  credentials=...,uid=1000,gid=1000,file_mode=0644,dir_mode=0755,_netdev,x-systemd.automount  0 0
```
 
`file_mode=0644,dir_mode=0755` (world-readable) is required for Docker containers to read the share. The previous `0664/0775` blocked the container user. (On pve3 the CTs get storage via host mounts instead.)
 
### 4.9 Tailscale (remote access)
 
```bash
sudo dnf install tailscale -y
sudo systemctl enable --now tailscaled
sudo tailscale up   # follow auth link
```
 
Install the Tailscale app on each phone/laptop with the same account. Services are reachable from anywhere over the tailnet (CT123/124 via the `slievemore` subnet router) — no port forwarding, end-to-end encrypted.
 
Reference: https://tailscale.com/kb/1017/install
 
### 4.10 Immich Remote ML on the workstation GPU — *historical; now CT125 `chimneyrock` (OpenVINO, Arc A310)*
 
> Immich's ML URL now points at CT125 (10.10.10.15:3003); faces and Smart Search run on the A310 (GPU-verified 11 Jul 2026). The ROCm container below is the rollback path; if re-enabled, its URL is `http://10.10.10.45:3003`.
 
```bash
docker run -d \
  --name immich_machine_learning \
  --restart unless-stopped \
  --device /dev/kfd \
  --device /dev/dri \
  --group-add video \
  --group-add render \
  --security-opt seccomp=unconfined \
  --security-opt label=disable \
  -v immich-model-cache:/cache \
  -p 3003:3003 \
  -e MACHINE_LEARNING_PRELOAD__CLIP__VISUAL="ViT-B-16-SigLIP2__webli" \
  -e MACHINE_LEARNING_PRELOAD__CLIP__TEXTUAL="ViT-B-16-SigLIP2__webli" \
  -e MACHINE_LEARNING_PRELOAD__FACIAL_RECOGNITION__DETECTION="buffalo_l" \
  -e MACHINE_LEARNING_PRELOAD__FACIAL_RECOGNITION__RECOGNITION="buffalo_l" \
  -e MACHINE_LEARNING_WORKERS=1 \
  -e MACHINE_LEARNING_MODEL_TTL=0 \
  ghcr.io/immich-app/immich-machine-learning:release-rocm
 
docker update --memory=10g --memory-swap=12g immich_machine_learning
 
sudo firewall-cmd --add-port=3003/tcp --permanent
sudo firewall-cmd --reload
```
 
Critical env vars (see Troubleshooting for the crash story):
- **PRELOAD vars** — force sequential MIGraphX model compilation at startup. Without them, concurrent compiles corrupt the heap → SIGSEGV crash loop
- **WORKERS=1** — single worker serialises model loads
- **MODEL_TTL=0** — never unload models; reload windows risk re-triggering concurrent compiles
Immich configuration (web UI on CT112):
- **Admin → Settings → Machine Learning → URL:** CT125 `http://10.10.10.15:3003` (rollback: `http://10.10.10.45:3003`)
- **Smart Search model:** `ViT-B-16-SigLIP2__webli` — `ViT-SO400M-16-SigLIP2-384__webli` failed MIGraphX compile on gfx1100 and silently fell back to CPU
- **Version sync:** when updating Immich on CT112, update the ML container too (pin both to version tags)
Job concurrency (Admin → Settings → Job Settings):
 
| Job | Value | Constraint |
|---|---|---|
| Smart Search | 3 | Remote GPU (shared pipeline) |
| Face Detection | 3 | Remote GPU (shared pipeline) |
| Facial Recognition | 2 | CT112 CPU + DB |
| Thumbnails | 3 | CT112 CPU |
| Video Transcoding | 1 | CT112 CPU (heaviest) |
| Metadata Extraction | 5 | Light I/O |
 
Bulk re-index sequencing: Smart Search fully first → Face Detection → Facial Recognition (depends on detection output).
 
References:
- https://docs.immich.app/guides/remote-machine-learning/
- https://docs.immich.app/features/ml-hardware-acceleration/
---
 
## 5. File & Directory Layout
 
```
fedhome (current role: Ollama + rollback copies)
~/hybrid-llm/                  # rollback copy of the chat server (stopped)
├── server.py  start.sh  .env.local (chmod 600)
├── richard.modelfile          # 27B persona   ← canonical, used by ollama create
├── richard-fast.modelfile     # 8B persona    ← canonical
└── chats/
~/anythingllm/                 # rollback copy (stopped) — back up .env before deleting
/etc/systemd/system/ollama.service.d/override.conf
 
CT123 bearnagh:  /opt/hybrid-llm/   (server.py, .env.local chmod 600, chats/) — systemd unit
CT124 lamagan:   AnythingLLM storage + .env (SIG_KEY/SIG_SALT — back up)
CT125 chimneyrock: Immich ML (OpenVINO) model cache
```
 
---
 
## 6. Operating the System
 
Workstation status checks:
 
```bash
sudo systemctl status ollama --no-pager | grep Active
ss -tlnp | grep 11434
curl -s http://10.10.10.45:11434/api/tags | python3 -m json.tool | head
journalctl -u ollama -f
```
 
From pve3 (application tier):
 
```bash
pct exec 123 -- systemctl list-units --type=service --no-pager | grep -iE 'llm|chat'   # unit name per the migration build
pct exec 123 -- curl -s -o /dev/null -w '%{http_code}\n' http://10.10.10.45:11434/api/tags   # 200 = Ollama reachable
pct exec 124 -- docker ps --format 'table {{.Names}}\t{{.Status}}'
```
 
---
 
## 7. Usage Guide
 
### Hybrid chat (8765)
 
Header: model dropdown (richard-fast default; richard for depth; deepseek-r1 for reasoning without search) · Web search toggle · Force Claude · Documents button (opens AnythingLLM — still points at the old Fedora URL until the `server.py` fix, see Status) · Settings · Refresh.
Sidebar: + New chat, history list (click to load, × to delete).
Badges: green LOCAL = Ollama answered; amber CLAUDE = fallback; teal tags show searches performed; red = both failed.
 
**PWA install (Android):** Chrome → menu ⋮ → Add to Home screen. Works over Tailscale from anywhere.
 
### Tool-calling abilities (automatic)
 
| Ask about... | Tool used |
|---|---|
| Current events, technical research | search_brave (LLM Context — full extracted content) |
| Sport, news, weather, general | search_ddg |
| "What's in my storage folder?" | list_files |
| "Find the boiler manual" | search_files |
| "Which docs mention X?" | grep_files |
| "Read me my training log" | read_file |
 
Filesystem tools safety: sandboxed to `FS_ALLOWED_PATHS` (default `/mnt/storage`); realpath resolution blocks `../` traversal; read-only; 1MB read cap; binary extensions blocked.
 
### AnythingLLM (3001)
 
Create/choose a workspace → upload documents → Save and Embed → ask questions; answers cite source pages. Use for deep multi-document Q&A; use the chat's filesystem tools for quick file lookups. Chunk large documents before embedding.
 
### Immich smart search
 
Natural-language photo search works in the Immich UI/app: "red car in the snow", "birthday cake", "documents and receipts".
 
---
 
## 8. Key Configuration Reference
 
| Variable | Where | Value | Purpose |
|---|---|---|---|
| ANTHROPIC_API_KEY | CT123 `/opt/hybrid-llm/.env.local` | (Keeper) | Claude fallback |
| BRAVE_API_KEY | CT123 `/opt/hybrid-llm/.env.local` | (Keeper) | Brave LLM Context |
| Ollama endpoint | CT123 `server.py` / CT124 LLM provider | `http://10.10.10.45:11434` | Was .131 / .150 in older configs — stale |
| OLLAMA_TIMEOUT | chat server env | 600 | Ollama response timeout (s) |
| FS_ALLOWED_PATHS | chat server env (optional) | /mnt/storage | Filesystem tool sandbox |
| OLLAMA_HOST | fedhome systemd override | 0.0.0.0:11434 | LAN access for CT123/CT124 |
| OLLAMA_KEEP_ALIVE | fedhome systemd override | -1 | No cold starts |
| OLLAMA_ORIGINS | fedhome systemd override | * | Browser CORS |
| DEFAULT_MODEL | server.py | richard-fast:latest | Default chat model |
| CLAUDE_MODEL | server.py | claude-sonnet-4-6 | Fallback model |
 
---
 
## 9. Security Notes
 
- Web UIs have no auth — trusted LAN + Tailscale only; never port-forward or tunnel them publicly.
- API keys: `.env.local`, chmod 600, never in scripts or git; rotate at provider dashboards if exposed (rotated July 2026).
- **Ollama lockdown (recommended now that only CT123/CT124 and localhost need it):**
```bash
sudo firewall-cmd --permanent --add-rich-rule='rule family="ipv4" source address="127.0.0.1" port port="11434" protocol="tcp" accept'
sudo firewall-cmd --permanent --add-rich-rule='rule family="ipv4" source address="10.10.10.13" port port="11434" protocol="tcp" accept'
sudo firewall-cmd --permanent --add-rich-rule='rule family="ipv4" source address="10.10.10.14" port port="11434" protocol="tcp" accept'
sudo firewall-cmd --permanent --add-rich-rule='rule family="ipv4" port port="11434" protocol="tcp" drop'
sudo firewall-cmd --reload
```
 
  Add `172.17.0.0/16` only if the Fedora AnythingLLM rollback container is brought back. If Uptime Kuma (`eagle`, 10.10.10.50) monitors Ollama, allow it too — dropped probes stall Kuma.
- `fedhome` has wired (.45) and Wi-Fi (.46) both up — disable Wi-Fi or reserve both in DHCP to avoid asymmetric routing (backlog).
- Immich remote ML: image previews cross the LAN unencrypted — fine on trusted LAN; never expose 3003 to the internet.
- Do NOT manually add docker0 to firewalld zones (see Troubleshooting: ZONE_CONFLICT).
---
 
## 10. Troubleshooting
 
### Chat server answers only via Claude / "Ollama unreachable"
From CT123: `curl -s -o /dev/null -w '%{http_code}' http://10.10.10.45:11434/api/tags`. Not 200 → Ollama down, bound to 127.0.0.1 after an upgrade (check `ss -tlnp | grep 11434` on fedhome), firewalld rule missing, or the config still points at .150/.131.
 
### Ollama not using GPU
`rocminfo | grep gfx1100`; `rocm-smi --showuse` during a query; `journalctl -u ollama | grep -i "rocm\|gpu"`. Check `groups $USER` includes render+video.
 
### "Both Ollama and Claude API failed"
Check the running server actually has keys (on CT123: `cat /proc/$(pgrep -f server.py)/environ | tr '\0' '\n' | grep -cE "ANTHROPIC|BRAVE"` — count only, don't print values). Classic cause: an old instance started before keys were loaded still holds the port — restart the unit.
 
### Model takes 60s+ on first reply
Cold load. Normal once per Ollama start; KEEP_ALIVE=-1 prevents recurrence (re-check after upgrades).
 
### Tool calling rejected (HTTP 400)
Model doesn't support tools (e.g. deepseek-r1). Server auto-retries without tools — by design. Use qwen-based models for search.
 
### Docker daemon won't start: ZONE_CONFLICT 'docker0' already bound to 'trusted'
Docker 29.x manages docker0 in its own firewalld zone; a manual `--zone=trusted --add-interface=docker0` now blocks daemon startup.
Fix: `sudo firewall-cmd --zone=trusted --remove-interface=docker0 --permanent && sudo firewall-cmd --reload && sudo systemctl start docker`
 
### AnythingLLM crash loop: "TypeError: files is not iterable" (collector)
Causes in order found: (1) SELinux MCS label from a deleted container stuck on storage files; (2) missing `storage/documents/custom-documents/`; (3) stale hotdir/outputs state. Fix: recreate with `:z` volume flags, ensure the documents subdir exists. (Fedora-era; SELinux does not apply on CT124.)
 
### AnythingLLM: Permission denied on the CIFS mount
(1) CIFS mount needs `file_mode=0644,dir_mode=0755`; (2) container needs `--security-opt label=disable`.
 
### Container won't start: mount .env "not a directory"
Docker auto-created `.env` as a root-owned directory when the bind source was missing. Remove it, fix ownership, recreate the file with the original SIG_KEY/SIG_SALT (must match or stored credentials are orphaned).
 
### Immich ML crash loop: SIGSEGV (ROCm era)
MIGraphX compilation is not thread-safe. Fix: PRELOAD + WORKERS=1 + MODEL_TTL=0 (§4.10).
 
### Immich ML: 100% CPU, GPU idle, with a large CLIP model (ROCm era)
`ViT-SO400M-16-SigLIP2-384__webli` fails MIGraphX compile on gfx1100 and falls back to CPU. Use `ViT-B-16-SigLIP2__webli`.
 
### Workstation OOM during heavy jobs
Historically caused by Ollama + Immich ML compiles + AnythingLLM sharing 32 GB; resolved by the July migration (only Ollama remains). If it recurs, unload models with a `keep_alive:0` request and confirm zram (`zramctl`).
 
### Browser shows stale/broken chat UI
Hard refresh: Ctrl+Shift+R. Known past bug: `history` is a reserved browser global — the chat uses `chatHistory`.
 
---
 
## 11. Backlog / Future Enhancements
 
| Item | Priority | Notes |
|---|---|---|
| ~~Project 3: LXC migration~~ | Done 11 Jul 2026 | Chat server CT123, AnythingLLM CT124, Immich ML CT125 (A310 OpenVINO); Ollama stays on fedhome |
| ~~systemd unit for chat server~~ | Done 11 Jul 2026 | On CT123 |
| `server.py` Documents-button + endpoint defaults → .14 / .45 | High | ~L742/L750; restart unit |
| Disable Fedora chat-server autostart hook | Medium | `llm-stop.sh` name mismatch — find the real starter |
| Delete Fedora rollback copies | Medium | After confidence window; back up `~/anythingllm/.env` first |
| Ollama firewalld lockdown (§9) | Medium | Allow .13/.14/localhost only |
| Home Assistant Ollama integration | Medium | VM113 → `http://10.10.10.45:11434` |
| Project 2: Immich search in hybrid chat | High | search_photos tool → Immich API |
| bge-m3 cross-lingual validation | Medium | CERA/Norwegian test set |
| Streaming responses / Markdown rendering | Medium/Low | |
| Chat export (MD/PDF) | Low | |
| btrfs snapshot before dnf update | Medium | Rollback safety on fedhome |
 
---
 
## 12. References
 
**Core:** Ollama https://ollama.com · AnythingLLM https://docs.anythingllm.com · ROCm https://rocm.docs.amd.com · Tailscale https://tailscale.com/kb · Immich remote ML https://docs.immich.app/guides/remote-machine-learning/ · Immich HW accel https://docs.immich.app/features/ml-hardware-acceleration/
**Models:** Qwen3.6 https://ollama.com/library/qwen3.6 · DeepSeek-R1 https://ollama.com/library/deepseek-r1 · Modelfile https://github.com/ollama/ollama/blob/main/docs/modelfile.md
**APIs:** Anthropic https://docs.anthropic.com · Brave LLM Context https://api-dashboard.search.brave.com/documentation/services/llm-context
**Python:** ddgs https://pypi.org/project/ddgs/
 
---
 
## 13. Change History
 
| Date | Change |
|---|---|
| 2026-05-14 | Initial build: ROCm + Ollama + Qwen2.5:32b/DeepSeek-R1; hybrid chat server with Claude fallback |
| 2026-05-14 | Brave + DDG search tools; persistent chats with sidebar; Qwen 3.6 migration; richard persona |
| 2026-05-14 | Brave switched to LLM Context API; AnythingLLM deployed; richard-fast (8B) created as default |
| 2026-05-15 | Runbook v1 |
| 2026-05-16 | AnythingLLM bind-mounted to /mnt/storage; SELinux :z + label=disable; CIFS modes 0644/0755 |
| 2026-06-12 | Docker 29.x ZONE_CONFLICT fix; .env-as-directory recovery; SIG_KEY importance documented |
| 2026-06-12 | Filesystem tools (list/search/grep/read, sandboxed); Tailscale; PWA; family guide |
| 2026-06-12 | Immich remote ML on RX 7900 XTX (ROCm); MIGraphX crash loop fixed; memory cap; job concurrency tuned; runbook v2 |
| 2026-07-11 | Application tier migrated to pve3 (CT123 chat server, CT124 AnythingLLM + bge-m3, CT125 Immich ML on Arc A310/OpenVINO); keys rotated into `.env.local` on CT123 |
| 2026-10-11 | v2.1: workstation IP corrected to 10.10.10.45 (was .131 here, .150 elsewhere); current-state banner; Fedora sections marked historical/rollback; Ollama firewalld lockdown for .13/.14; backlog refreshed |
 
---
 
## 14. Quick-Reference Card
 
```
OLLAMA (fedhome):        http://10.10.10.45:11434      sudo systemctl restart ollama
CHAT SERVER:             CT123 bearnagh 10.10.10.13    (pve3, systemd)
ANYTHINGLLM:             CT124 lamagan  10.10.10.14    (pve3, Docker-in-LXC, bge-m3)
IMMICH ML:               CT125 chimneyrock 10.10.10.15 (pve3, OpenVINO / Arc A310)
 
DEFAULT MODEL:           richard-fast:latest  (qwen3.6:8b)
DEEP MODEL:              richard:latest       (qwen3.6:27b)
REASONING (no search):   deepseek-r1:32b
 
SECRETS:                 CT123 /opt/hybrid-llm/.env.local   (chmod 600)
LOGS:                    journalctl -u ollama -f            (fedhome)
GPU CHECK:               rocm-smi --showuse                 (fedhome)
REACHABILITY:            pct exec 123 -- curl -s -o /dev/null -w '%{http_code}\n' http://10.10.10.45:11434/api/tags
```
 
*End of runbook v2.1.*
 
