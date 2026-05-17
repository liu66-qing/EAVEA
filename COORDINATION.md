# TAVEA Server Coordination Protocol

## Overview

This repo uses a **local-server split workflow**:
- **Local (Claude Code):** modifies code, writes instructions, reviews results, plans next steps
- **Server (Codex on 2×RTX 4090):** executes training/evaluation, logs results, pushes updates

The server cannot run Claude. Instead, Codex follows instructions from `SERVER_INSTRUCTIONS.md` and reports back via `SERVER_LOG.md`.

## Workflow

```
Local: write code + SERVER_INSTRUCTIONS.md → git push
Server: git pull → execute instructions → update SERVER_LOG.md → git push
Local: git pull → review SERVER_LOG.md → plan next step → repeat
```

## Rules for Server (Codex)

1. **Always read `SERVER_INSTRUCTIONS.md` first** — it contains your current task
2. **Never modify code files** unless explicitly instructed
3. **Log everything** to `SERVER_LOG.md` in append-only mode (never delete previous entries)
4. **Push after every completed task** — do not batch multiple tasks
5. **If a task fails**, log the full error and stop. Do not attempt fixes without new instructions.
6. **Report exact metrics** — no rounding, no summarizing. Copy raw output.
7. **Include timestamps** in all log entries (UTC+8)
8. **GPU allocation**: use CUDA_VISIBLE_DEVICES to assign tasks to specific GPUs

## Rules for Local (Claude Code)

1. Review `SERVER_LOG.md` after each pull
2. Update `SERVER_INSTRUCTIONS.md` with next task
3. Never push incomplete code — server will execute immediately on pull
4. Tag instruction versions: `## Task N: <description>`

## File Contracts

| File | Owner | Purpose |
|------|-------|---------|
| `SERVER_INSTRUCTIONS.md` | Local | Current task for server to execute |
| `SERVER_LOG.md` | Server | Append-only execution log |
| `EXPERIMENT_STATUS.md` | Both | High-level progress tracker |
| `configs/*.json` | Local | Experiment configs (server reads only) |
| `scripts/*.sh` | Local | Shell scripts for server to run |
| All `.py` files | Local | Code (server reads only) |

## Emergency Protocol

If server encounters:
- OOM: log GPU memory usage, reduce batch size by half, retry once
- Data missing: log exact path, stop
- Import error: log full traceback, stop
- Training divergence (loss=NaN): log last 10 loss values, stop
