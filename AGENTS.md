# AGENTS.md

Climbing-coach web app (UI in French), single-user: a FastAPI app that streams LLM coaching (OpenRouter) and training plans, fed by climbing data synced from sboulder.com (Arkose+ gyms). No accounts, no login — one profile file (`database/franck.json` by default).

## Layout
- `climbing_coach/server.py` is the real app: FastAPI backend that serves a single page, `chat.html` (same dir), at `/`. No PWA (manifest/service worker were removed on purpose) and no static-file mount. Root `*.ipynb` files are scratch notebooks, not part of the app.
- `climbing_coach/src/` is the library: `coach.py` (`ClimbingCoach` orchestrator + `chat_agent` tool loop — the class to touch for behavior changes), `coach_tools.py` (the agent tools: capped DB reads, notes memory, plans — new tools go here), `climbing_coach.py` (re-export facade only), `climbing_stats.py` (SQLite stats), `coaching_prompts.py` (`PlanBlock`/`SessionPlan` plan model only — the agent's system prompt lives in `coach_tools.py`), `plan_store.py` (`PlanStore`: plans JSON, re-read before every write — `coach.plans` is a store, not a list), `llm_client.py` (OpenAI-compatible LLM wrapper incl. tool-calling; only an OpenRouter factory), `sboulder_collector.py` (WebSocket sync + CLI; re-exports grade helpers for the notebooks), `boulder_db.py` (SQLite schema and writes), `models.py` (`Boulder`, `BoulderComment`, `SyncResult`, `SyncError`), `grades.py` (route types and grade labels), `climber_profile.py` (profile model). Agent memory persists in `database/coach_notes.json` and `database/coach_plans.json`. Per-gym info (equipment, weights, hours, notes) lives in `database/gym_info.json` as `{gym slug: {field: text or list}}`: hand-editable (any field name is shown to the agent) or written by the agent via `update_gym_info` (fields limited to `GYM_INFO_FIELDS`).
- `database/` holds local data: `climbing.db` (tables: boulders, ascents, comments, sync_log; the users/magic_links/auth_sessions tables are inert leftovers from the removed magic-link auth) and JSON profiles. Gym names are slugs like `arkose/montmartre`.

## Running the server
- `OPENROUTER_API_KEY` is required in `.env` (repo root, see `.env.example`); the server hard-fails at import without it.
- CWD must be `climbing_coach/` (HTML pages are read by relative path and `from src...` imports assume that directory):
  `cd climbing_coach && uv run python -m uvicorn server:app`
- Single process only: the chat session lives in memory (`server.sessions`) — no `--workers`, and restarting drops it. Only the latest session is kept: `/session/start` closes the previous one, so an older tab gets a 404 and offers to restart.

## Running the tests
- From the repo root: `uv run --with pytest python -m pytest tests/ -q` (pytest is not in the pyproject dev group — hence `--with`).
- Single test: `uv run --with pytest python -m pytest "tests/test_server.py::test_sync_unknown_session_returns_404" -q`
- No test touches the real LLM, sboulder or DB: `test_server.py` injects a `FakeCoach` into `server.sessions`, `test_agent_loop.py` fakes only the LLM network client, `test_sync.py` fakes the sboulder WebSocket, the others use temp files. They only need `OPENROUTER_API_KEY` set — no other env prerequisite.

## Gotchas
- The repo is OneDrive-synced and developed on both Windows and WSL. The root `.venv` is a Windows venv (`pyvenv.cfg` points at `C:\`): do NOT run `uv run`/`uv sync` in WSL — it rebuilds `.venv` for Linux and wrecks the Windows environment. In WSL use a separate venv. (`uv lock` is safe — it only rewrites `uv.lock`.)
- Nearly every tracked `.py`/`.html` file shows as modified in `git status` due to CRLF↔LF churn, not content. Use `git diff --ignore-cr-at-eol` to see real diffs.
- `database/` is gitignored and no longer tracked: it holds personal data (yours and other climbers' comments), never `git add -f` it. Older versions are still in the git history; `climbing.db.bak-nanterre-cleanup` is a local backup.
- `sboulder_user_id` links the profile to the DB and is authoritative: the server strips it from any `PUT /session/profile` payload; set it by editing the profile JSON directly (or via `PUT /session/profile/sboulder-id`). Find the ID on plus.arkose.com via `Meteor.userId()` in the browser console.
- Manual sync CLI: from `climbing_coach/`, `uv run python -m src.sboulder_collector --gym arkose/montmartre --db ../database/climbing.db --profile ../database/franck.json` (pass `--profile` or it creates a stray `climber_profile.json` in CWD). `python -m src.climber_profile <path> --show` prints the LLM context block.
- A sync that gets nothing or only part of the data raises `SyncError` (502 in the API): received boulders are kept, but a cut feed is not written to `sync_log`. sboulder sends one `ready` message per subscription, not one for all.
- In `chat.html`, text put in `innerHTML` must go through `esc()` or `renderMarkdown()`, and session requests through `api()` (it detects the expired session by the exact detail `server.SESSION_NOT_FOUND`).
- Non-GET requests coming from another website get a 403 (`server._reject_cross_site`): there is no login.
- A mid-stream LLM crash ends the response with the `[[STREAM_ERROR]]` marker (`server.STREAM_ERROR_MARKER`) instead of a silent cut — that contract is tested and the chat page relies on it; don't remove it.
- LLM goes through OpenRouter's OpenAI-compatible API (`openrouter.ai/api/v1`); default model is `google/gemma-4-31b-it` — pass `model=` to use any OpenRouter slug.
