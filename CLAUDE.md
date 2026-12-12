# Claude Code Project Instructions

Follow all repository rules in `AGENTS.md` and documentation rules in `docs/AGENTS.md` verbatim.

## Key Reminders

- **Chinese-primary bilingual docs**: update `*_CN.md` first, then sync the paired `*.md` file (see `docs/AGENTS.md`).
- **Archive instead of delete**: keep user docs focused on usage/config/integration, point to `python launcher.py --help` instead of copying full CLI flags, and move deep internal mechanics to `docs/archive/` with links from main docs.
- **Check Code -> Doc impact**: whenever modifying `args.py`, `gateway/`, `Dockerfile.gateway`, `core/data_manager/`, `clusters/`, `evaluator/`, `manager/simulation_worker.py`, `env/`, or `rl/`, check the impact matrix in `docs/AGENTS.md`.
- **Verify before finishing**:
  - `npm --prefix docs run docs:build`
  - `python3 scripts/check_docs_pr.py`
