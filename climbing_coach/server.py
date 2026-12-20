import inspect
import logging
import os
import threading
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from fastapi import Depends, FastAPI, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi import HTTPException
from pydantic import BaseModel
import uuid
from typing import Optional
from urllib.parse import urlsplit

from src.climbing_coach import ClimbingCoach, ClimbingStats, PlanBlock
from src.climber_profile import ClimberProfile
from src.sboulder_collector import setup_logging

def _reject_cross_site(request: Request) -> None:
    """There is no login, so other websites open in the same browser must not
    be able to trigger actions here (start a session, spend LLM credits)."""
    if request.method in ("GET", "HEAD"):
        return
    site = request.headers.get("sec-fetch-site")
    origin = request.headers.get("origin")
    if site:
        allowed = site in ("same-origin", "none")
    else:
        allowed = not origin or urlsplit(origin).netloc == request.headers.get("host")
    if not allowed:
        raise HTTPException(status_code=403, detail="Cross-site request refused")

setup_logging()
app = FastAPI(dependencies=[Depends(_reject_cross_site)])
logger = logging.getLogger("climbing_coach")

STREAM_ERROR_MARKER = "[[STREAM_ERROR]]"

async def _safe_stream(gen):
    """Wrap a coach stream so a mid-stream crash (e.g. LLM API failure)
    ends with a detectable marker instead of just cutting the connection,
    which the client can't distinguish from a normal end of stream."""
    try:
        if inspect.isasyncgen(gen):
            async for chunk in gen:
                yield chunk
        else:
            for chunk in gen:
                yield chunk
    except Exception:
        logger.exception("stream failed")
        yield f"\n\n{STREAM_ERROR_MARKER}"

_REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = os.environ.get("CLIMBING_DB_PATH", str(_REPO_ROOT / "database" / "climbing.db"))
DEFAULT_PROFILE_PATH = os.environ.get("CLIMBING_PROFILE_PATH", str(_REPO_ROOT / "database" / "franck.json"))

OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY")
if not OPENROUTER_API_KEY:
    raise RuntimeError(
        "OPENROUTER_API_KEY is not set. Create a .env file (see .env.example) "
        "or set it in your environment before starting the server."
    )

# In-memory session store: session_id -> ClimbingCoach instance.
# Single-user app: only the latest session is kept.
sessions: dict[str, ClimbingCoach] = {}
_sessions_lock = threading.Lock()

def _replace_session(session_id: str, coach: ClimbingCoach) -> None:
    """Make coach the only session and release the previous ones."""
    with _sessions_lock:
        previous = list(sessions.values())
        sessions.clear()
        sessions[session_id] = coach
    for old in previous:
        old.close()

# The page recognises this exact detail to offer a restart.
SESSION_NOT_FOUND = "Session not found"

def _get_coach(session_id: str) -> ClimbingCoach:
    coach = sessions.get(session_id)
    if not coach:
        raise HTTPException(status_code=404, detail=SESSION_NOT_FOUND)
    return coach

class ChatRequest(BaseModel):
    session_id: str
    message: str

class SyncRequest(BaseModel):
    session_id: str

class PlanBlockEdit(BaseModel):
    name: str
    sets: Optional[int] = None
    reps: Optional[str] = None
    duration_min: Optional[int] = None
    rest_sec: Optional[int] = None
    notes: str = ""

class PlanEditRequest(BaseModel):
    title: Optional[str] = None
    warmup: Optional[list[PlanBlockEdit]] = None
    blocks: Optional[list[PlanBlockEdit]] = None
    cooldown: Optional[list[PlanBlockEdit]] = None

class ProfileUpdateRequest(BaseModel):
    session_id: str
    profile: dict

class SboulderIdRequest(BaseModel):
    session_id: str
    sboulder_user_id: str

def _last_sync(stats: Optional[ClimbingStats]) -> Optional[str]:
    if not stats or not stats.last_sync:
        return None
    timestamps = [ts for ts in stats.last_sync.values() if ts]
    return max(timestamps) if timestamps else None

@app.post("/session/start")
def start_session():
    session_id = str(uuid.uuid4())

    coach = ClimbingCoach.from_openrouter(
        api_key=OPENROUTER_API_KEY,
        db_path=DEFAULT_DB_PATH,
        profile_path=DEFAULT_PROFILE_PATH,
    )
    try:
        coach.profile = ClimberProfile.load_or_create(DEFAULT_PROFILE_PATH)
        last_sync = _last_sync(coach.get_stats())
    except Exception:
        coach.close()
        raise
    _replace_session(session_id, coach)
    headers = {
        "X-Session-Id": session_id,
        "X-Last-Sync": last_sync or "",
    }
    return StreamingResponse(
        _safe_stream(coach.start_session_stream()),
        media_type="text/plain",
        headers=headers,
    )

@app.post("/session/chat/stream")
def chat_stream(req: ChatRequest):
    coach = _get_coach(req.session_id)
    # Plans are saved by the agent's save_plan tool inside the tool loop, so
    # they already exist when the stream ends; the UI fetches /session/plan once.
    return StreamingResponse(
        _safe_stream(coach.chat_stream(req.message)),
        media_type="text/plain",
    )

@app.post("/session/sync")
def sync_session(req: SyncRequest):
    coach = _get_coach(req.session_id)
    try:
        stats = coach.sync_now()
    except Exception as e:
        logger.exception("sync failed")
        raise HTTPException(status_code=502, detail=str(e))
    return {"status": "ok", "last_sync": _last_sync(stats)}

# --- Serve the minimal chat page ---
@app.get("/", response_class=HTMLResponse)
def index():
    with open("chat.html", encoding="utf-8") as f:
        return f.read()

@app.get("/session/stats")
def get_stats(session_id: str):
    coach = _get_coach(session_id)
    stats = coach.get_stats()
    if not stats:
        raise HTTPException(status_code=404, detail="No stats available")
    return {
        "current_level": stats.current_level,
        "current_flash_level": stats.current_flash_level,
        "total_sends": stats.total_sends,
        "total_flashes": stats.total_flashes,
        "sends_by_grade": stats.sends_by_grade,
        "flashes_by_grade": stats.flashes_by_grade,
        "last_sync": _last_sync(stats),
    }

@app.get("/session/plan")
def get_plan(session_id: str):
    coach = _get_coach(session_id)
    return {"plans": [p.to_dict() for p in coach.plans.load()]}

@app.delete("/session/plan/{plan_id}")
def delete_plan(plan_id: str, session_id: str):
    coach = _get_coach(session_id)
    if not coach.plans.delete(plan_id):
        raise HTTPException(status_code=404, detail="Plan not found")
    return {"status": "ok"}

@app.patch("/session/plan/{plan_id}")
def edit_plan(plan_id: str, req: PlanEditRequest, session_id: str):
    coach = _get_coach(session_id)
    changes = {"title": req.title} if req.title is not None else {}
    for section in ("warmup", "blocks", "cooldown"):
        edits = getattr(req, section)
        if edits is not None:
            changes[section] = [PlanBlock(**b.model_dump()) for b in edits]
    plan = coach.plans.update(plan_id, **changes)
    if not plan:
        raise HTTPException(status_code=404, detail="Plan not found")
    return {"status": "ok", "plan": plan.to_dict()}

@app.get("/session/profile")
def get_profile(session_id: str):
    coach = _get_coach(session_id)
    if not coach.profile:
        raise HTTPException(status_code=404, detail="Profile not found")
    return coach.profile.to_dict()

@app.get("/session/gyms")
def get_available_gyms(session_id: str):
    coach = _get_coach(session_id)
    return {"gyms": coach.available_gyms()}

@app.put("/session/profile")
def update_profile(req: ProfileUpdateRequest):
    coach = _get_coach(req.session_id)
    if not coach.profile:
        raise HTTPException(status_code=404, detail="Profile not found")
    # sboulder_user_id links the profile to the DB — never let the edit form
    # overwrite it, even if the submitted payload includes it (use
    # /session/profile/sboulder-id for that).
    incoming = dict(req.profile)
    incoming["sboulder_user_id"] = coach.profile.sboulder_user_id
    # gyms must stay within the DB's known slugs (checkboxes on the frontend
    # enforce this already; re-check server-side against free-form input).
    valid_gyms = set(coach.available_gyms())
    submitted_gyms = incoming.get("gyms") or []
    unknown = [g for g in submitted_gyms if g not in valid_gyms]
    if unknown:
        raise HTTPException(status_code=400, detail=f"Unknown gym(s): {', '.join(unknown)}")
    coach.profile = ClimberProfile.from_dict(incoming)
    coach.save_profile()
    return {"status": "ok"}

def _set_sboulder_user_id(coach: ClimbingCoach, sboulder_user_id: str) -> None:
    if not coach.profile:
        raise HTTPException(status_code=404, detail="Profile not found")
    sboulder_user_id = sboulder_user_id.strip()
    coach.profile.sboulder_user_id = sboulder_user_id
    coach.save_profile()

@app.put("/session/profile/sboulder-id")
def update_sboulder_id(req: SboulderIdRequest):
    """Set the Arkose+ ID manually (e.g. from the browser console on
    plus.arkose.com: Meteor.userId())."""
    coach = _get_coach(req.session_id)
    _set_sboulder_user_id(coach, req.sboulder_user_id)
    return {"status": "ok"}
