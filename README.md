# LLM Stack + Immich ML → Proxmox GPU Node — Migration Runbook

> **🌐 PUBLIC / SANITISED VERSION**
> Hostnames, IP addressing and identifying details have been replaced with placeholders (RFC 1918 / documentation addresses, generic hostnames). No secrets appear in this document. Substitute your own values throughout.

| | |
|---|---|
| **Maintainer** | Richard Carragher (RC COMMS) |
| **Last updated** | 11 July 2026 |
| **Document version** | 1.0 |
| **Cluster** | 3-node Proxmox VE cluster |
| **Proxmox VE version** | 9.2.0 (kernel 7.0.14-4-pve) |
| **Guests created** | CT123 `llm-chat`, CT124 `rag-server`, CT125 `ml-server` |
| **Immich** | 2.7.5 (server CT112 / ML image `v2.7.5-openvino`) |
| **GPU** | Intel Arc A310 (04:00.0, `renderD129`, i915) — shared with CT122 Plex |
| **Classification** | Public |

---

## Related documents

- `hybrid-llm-runbook-v3.md` — day-2 operating runbook for the post-migration stack (supersedes v2)
- `ARCHITECTURE.md` — cluster topology (guest table updated for CT123–125)
- `proxmox-infrastructure-PUBLIC.md` — sanitised infrastructure reference
- `hybrid-llm-family-guide.md` — plain-language family guide

---

## Table of contents

1. [Outcome](#1-outcome)
2. [GPU passthrough — design rationale](#2-gpu-passthrough--design-rationale)
3. [Container build specs](#3-container-build-specs)
4. [Service configuration](#4-service-configuration)
5. [Immich cutover (CT112)](#5-immich-cutover-ct112)
6. [Fedora decommission](#6-fedora-decommission)
7. [Health check](#7-health-check)
8. [Rollback](#8-rollback)
9. [Errata — doc drift found during migration](#9-errata--doc-drift-found-during-migration)
10. [Follow-ups](#10-follow-ups)

---

## 1. Outcome

Relocated the Fedora-hosted LLM front-ends and Immich machine-learning onto the GPU node so they no longer depend on the nightly-shutdown Fedora workstation. **Ollama inference stays on Fedora** (RX 7900 XTX / ROCm) — the only component bound to that GPU. Three new unprivileged LXCs on the GPU node:

| CTID | Host | IP | Service | GPU |
|---|---|---|---|---|
| 123 | `llm-chat` | 10.0.0.13 | Hybrid LLM chat server (native Python 3.13 + systemd) | — |
| 124 | `rag-server` | 10.0.0.14 | AnythingLLM (Docker-in-LXC) | — |
| 125 | `ml-server` | 10.0.0.15 | Immich ML — OpenVINO | Arc A310 (`renderD129`) |

Net wins: Immich ML is now always-on and GPU-accelerated; **face detection/recognition runs on the GPU for the first time** (RetinaFace/`buffalo_l` previously stuck on CPU because it crashed under ROCm/MIGraphX on the 7900 XTX); the two-container GPU-CLIP + CPU-faces split is collapsed into one OpenVINO container; the chat server gains a proper systemd unit and secret hygiene.

Residual Fedora dependency: `llm-chat` and `rag-server` are *hosted* on an always-on node but still reach Fedora for actual inference — when Fedora sleeps, the chat server falls back to the Claude API and AnythingLLM RAG pauses. Only Immich ML is fully Fedora-independent. This is by design (Ollama stays on the 7900 XTX).

## 2. GPU passthrough — design rationale

The A310 is passed to `ml-server` by **LXC render-node bind-mount, not VFIO passthrough to a VM**. Consequences:

- VFIO would require `intel_iommu=on` device isolation — the same condition under which the GPU node's Thunderbolt/USB4 PCIe AER storm occurs. The render-node path uses the host's `i915` driver and is **independent of the IOMMU/AER question**; `intel_iommu=on iommu=pt` in the live cmdline is irrelevant to it.
- Device map on the GPU node: `00:02.0` = 285HX iGPU → `card1`/`renderD128` (**left untouched**); `04:00.0` = Arc A310 → `card2`/`renderD129` (passed). Confirmed via `/dev/dri/by-path`.
- CT122 (Plex) already passes the same A310 (`dev0 card2`, `dev1 renderD129`), proving render nodes are shareable. `ml-server` co-tenants the card; compute needs the render node only, so **only `renderD129` is passed** (no `card2`).
- Host `render` GID is 993, `video` is 44. The device is passed with `gid=44` to match CT122's working line.
- VRAM (4 GB) is shared between Plex transcode and OpenVINO. `MACHINE_LEARNING_MODEL_TTL=600` unloads idle models so VRAM returns to Plex — deliberately overriding Fedora's `TTL=0` (models pinned), which was safe only because that GPU was dedicated.

## 3. Container build specs

All three: Debian 13 (`iso:vztmpl/debian-13-standard_13.1-2_amd64.tar.zst`), `unprivileged: 1`, `onboot: 1`, nameserver 10.0.0.53, `vmstorage` rootfs, `firewall=1` veth. `llm-chat` runs the service natively; `rag-server`/`ml-server` carry `features: nesting=1,keyctl=1` for Docker.

```
# CT123 llm-chat — 2c / 1024M / 512 swap / 8G root / startup order=4 / nesting=1
# CT124 rag-server  — 2c / 4096M / 1024 swap / 20G root / startup order=5 / nesting=1,keyctl=1
# CT125 ml-server — 4c / 8192M / 2048 swap / 16G root / startup order=6 / nesting=1,keyctl=1
pct set 125 -dev0 /dev/dri/renderD129,gid=44
```

CIFS doc share (read-only) is mounted on the **the GPU node host** from the NAS container (10.0.0.32) and bind-mounted into `llm-chat` and `rag-server`:

```
# /etc/fstab on the GPU node (creds in /root/.smbcreds-nas, chmod 600)
//10.0.0.32/storage /mnt/storage-nas cifs credentials=/root/.smbcreds-nas,ro,uid=100000,gid=100000,file_mode=0644,dir_mode=0755,vers=3.0,_netdev,nofail 0 0
# per-CT bind
pct set 123 -mp0 /mnt/storage-nas,mp=/mnt/storage,ro=1,replicate=0
pct set 124 -mp0 /mnt/storage-nas,mp=/mnt/storage,ro=1,replicate=0
```

Docker inside both nesting LXCs negotiated the native **`overlayfs`** driver (not `vfs`) on the ZFS rootfs — the desired path.

## 4. Service configuration

### 4.1 `llm-chat` — hybrid chat server

- Code at `/opt/hybrid-llm/server.py` (pure stdlib; no pip). Pulled live from Fedora via a non-root user (root SSH disabled there).
- Runs as system user `hybridllm` (nologin) via `hybrid-llm.service`, `EnvironmentFile=/opt/hybrid-llm/.env.local`, `NoNewPrivileges=yes`, `Restart=on-failure`.
- `/opt/hybrid-llm/.env.local` (chmod 600, owned `hybridllm`): `ANTHROPIC_API_KEY`, `BRAVE_API_KEY`, `EXA_API_KEY` (**all three rotated during migration**); `IMMICH_URL=http://10.0.0.108:2283`, `IMMICH_API_KEY`; `FS_ALLOWED_PATHS=/mnt/storage`; `OLLAMA_ENDPOINT=http://10.0.0.150:11434`; `PORT=8765`; `OLLAMA_TIMEOUT=600`; `CHAT_DIR=/opt/hybrid-llm/chats`; `PYTHONUNBUFFERED=1`.
- **`server.py` local patches** (`.bak`/`.bak2` retained): `DEFAULT_MODEL = "hybridai-fast-qwen:3.5-9B"` (was dead `richard-fast:latest`); `CHAT_DIR = os.environ.get("CHAT_DIR", os.path.expanduser("~/hybrid-llm/chats"))` (was unconditional `~/hybrid-llm/chats`, which nested to `/opt/hybrid-llm/hybrid-llm/chats` under the service user's home).
- `PYTHONUNBUFFERED=1` is required to get startup-banner output into the journal — Python block-buffers stdout under systemd otherwise (cost several silent-verify cycles).

### 4.2 `rag-server` — AnythingLLM

- Data at `/opt/anythingllm` (rsync'd from `<user>@10.0.0.150:/home/<user>/anythingllm/`, owner `1000:1000` through the unprivileged idmap). `storage/` (SQLite `anythingllm.db` + LanceDB vectors), `.env`, `hotdir/`, `outputs/` all carried across intact. **`SIG_KEY` + `SIG_SALT` preserved** (decrypt stored creds — losing them is unrecoverable); `JWT_SECRET` was absent, regenerated on boot (forces one re-login).
- `.env` repoints (`.bak` kept): `OLLAMA_BASE_PATH='http://10.0.0.150:11434'` (was `host.docker.internal:11434`); `OLLAMA_MODEL_PREF='hybridai-fast-qwen:3.5-9B'` (was dead `richard-fast:latest`). `EMBEDDING_ENGINE='ollama'` / `EMBEDDING_MODEL_PREF='bge-m3:latest'` already set — see errata.
- Run command:

```
docker run -d --name anythingllm --restart unless-stopped \
  --add-host host.docker.internal:host-gateway \
  -e STORAGE_DIR="/app/server/storage" \
  -p 3001:3001 \
  -v /opt/anythingllm/storage:/app/server/storage \
  -v /opt/anythingllm/.env:/app/server/.env \
  -v /opt/anythingllm/hotdir:/app/collector/hotdir \
  -v /opt/anythingllm/outputs:/app/collector/outputs \
  -v /mnt/storage:/app/storage-mount:ro \
  mintplexlabs/anythingllm
```

- `--cap-add SYS_ADMIN` (Puppeteer scraper) **deliberately omitted** — awkward under nested unprivileged Docker and not needed to serve existing RAG. Add only if URL-scrape/document-upload throws a Chromium sandbox error.
- Image: pulled `:latest` digest `sha256:de3b7dfd…`; Fedora ran `sha256:16bdd383…`. Booted clean on the newer build (no schema-migration loop), so **not pinned**. Roll back to Fedora's digest if a future `pull` regresses.

### 4.3 `ml-server` — Immich ML (OpenVINO)

- Image pinned to `ghcr.io/immich-app/immich-machine-learning:v2.7.5-openvino` — **must match CT112 server version (2.7.5)**; Immich rejects a mismatched ML service.
- Model cache persisted at `/opt/immich-ml/cache` → `/cache` (avoids re-download on restart).
- Run command:

```
docker run -d --name immich-ml --restart unless-stopped \
  -p 3003:3003 \
  -v /dev/dri/renderD129:/dev/dri/renderD129 --group-add 44 \
  -e MACHINE_LEARNING_WORKERS=1 -e MACHINE_LEARNING_MODEL_TTL=600 \
  -e MACHINE_LEARNING_MODEL_INTER_OP_THREADS=1 \
  -e MACHINE_LEARNING_MODEL_INTRA_OP_THREADS=2 \
  -e OMP_NUM_THREADS=2 \
  -v /opt/immich-ml/cache:/cache \
  ghcr.io/immich-app/immich-machine-learning:v2.7.5-openvino
```

- Device bind is `-v` (not `--device`) because `--device`'s cgroup rule can fail under nested unprivileged Docker; the LXC `dev0` line already sets the cgroup allow.
- `WORKERS=1` matches OpenVINO's single-stream concurrency. The thread-count env vars silence a benign `pthread_setaffinity_np … error code 22 (EINVAL)` storm — ONNX Runtime can't pin threads to CPU cores inside an unprivileged LXC, so it logs ~20 lines per model load and carries on. Explicit low thread counts stop both the spam and needless CPU-thread spawning (compute is GPU-side).
- Models loaded on first job: `ViT-B-16-SigLIP2__webli` (CLIP) and `buffalo_l` (face detection + recognition), both on `OpenVINOExecutionProvider`.

## 5. Immich cutover (CT112)

Immich Admin → Settings → Machine Learning: replaced the two Fedora URLs (`10.0.0.150:3003` CLIP + `10.0.0.150:3004` CPU faces) with the single `http://10.0.0.15:3003`. **CLIP model kept identical** (`ViT-B-16-SigLIP2__webli`) so existing smart-search embeddings (~38k assets) stay valid — no re-embed. `buffalo_l` unchanged, so existing face data persists; faces simply move CPU→GPU.

Verification: `intel_gpu_top -d drm:/dev/dri/card2` showed the **Compute** engine at 16.7% → 46.9% with the ML `python` process holding ~1 GB VRAM during Smart Search + Face Detection jobs; RC6 ~66% at idle (VRAM released). Jobs drained to zero on the new endpoint.

## 6. Fedora decommission

- Chat server stopped. AnythingLLM + both Immich-ML containers (`immich_machine_learning:release-rocm`, `immich_ml_cpu:release`) removed — all were already `Exited` ~2 weeks. **Ollama untouched, `active`.**
- Data dirs `~/anythingllm` and the chat-server dir **retained** as rollback until confidence window passes.
- **Outstanding:** the chat-server autostart hook wasn't disabled — `~/llm-stop.sh` doesn't exist under that name. Locate the real stopper/autostart (`ls ~/*.sh`, cron `@reboot`, systemd unit, desktop autostart) and disable it. Inert in the meantime (nothing points at `.150:8765`, and Fedora nightly-shuts-down).

## 7. Health check

`llm-status.sh` / `llm-start.sh` updated to the new IPs. Corrected status probes (the `:3004` "Immich CPU" line is removed — OpenVINO serves CLIP + faces on one endpoint):

```
Ollama      : http://localhost:11434/api/tags    (Fedora)
Immich ML   : http://10.0.0.15:3003/ping       (ml-server, was :3003 GPU + :3004 CPU)
AnythingLLM : http://10.0.0.14:3001
Chat server : http://10.0.0.13:8765/api/status
```

## 8. Rollback

Per container: `docker rm -f <name>` on the GPU node and restart the corresponding Fedora container / chat-server unit (data dirs preserved on both sides). Immich: revert the ML URL in CT112 admin to the Fedora addresses. No destructive operations were performed; all edits carry `.bak` files and originals remain on Fedora.

## 9. Errata — doc drift found during migration

Fold into the affected runbooks (`hybrid-llm-runbook-v3.md` incorporates all of these):

1. **Ollama model rename.** Live models are `hybridai-fast-qwen:3.5-9B`, `hybridai-fast-gemma:e4b`, `hybridai-think-qwen:3.5-9B`, `hybridai-think-gemma:31b`, `bge-m3:latest`. The documented `richard` / `richard-fast` / `deepseek-r1` set is gone; deepseek dropped, gemma added. Both `server.py` `DEFAULT_MODEL` and AnythingLLM `OLLAMA_MODEL_PREF` still pointed at the dead `richard-fast:latest` — corrected during migration.
2. **bge-m3 already shipped.** It's pulled on Fedora Ollama and was already AnythingLLM's `EMBEDDING_MODEL_PREF`. The "bge-m3 switch" backlog item was done pre-migration; migrated LanceDB vectors are already bge-m3 (no re-index). Cross-lingual (CERA/Norwegian) validation still unconfirmed.
3. **AnythingLLM `STORAGE_DIR`** is a required `-e` env (was in Fedora's container env, not image-baked). Omitting it crashes the collector at `index.js:12` (`path.resolve(undefined)`).
4. **Immich ML image tag must equal the server version** (`v2.7.5`).

## 10. Follow-ups

- Chat server **Documents button** (`server.py` ~L742) opens `:3001` on its own host — nothing listens there; repoint to `http://10.0.0.14:3001`. Same HTML pass: fix the cosmetic `localhost:11434` endpoint default (L750) → `10.0.0.150:11434`. Then restart the unit.
- Disable the Fedora chat-server autostart hook (§6).
- Delete Fedora `~/anythingllm` + chat-server dir once confident.
- Optional: push the two-line `server.py` change back to Fedora for parity; pin AnythingLLM to a digest if `:latest` ever regresses.
- Optional: qwen→gemma→cloud model-level failover in `server.py` (currently only Ollama-down → Claude fallback exists; gemma is a manual dropdown pick, not automatic).
- Optional: `--cap-add SYS_ADMIN` on AnythingLLM if the URL scraper is needed.

---

## Change history

| Version | Date | Change |
|---|---|---|
| 1.0 | 11 July 2026 | Initial document — migration executed and verified same day. |
