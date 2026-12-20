"""
coach.py
--------
ClimbingCoach — the top-level orchestrator and the only class most
callers interact with directly (see climbing_coach.py for the stable
import path).
"""

from __future__ import annotations

import logging
import json
import threading
from pathlib import Path
from typing import Optional

from .climber_profile import ClimberProfile
from .climbing_stats import ClimbingStats, StatsBuilder
from .coach_tools import CoachTools
from .grades import encode_grade_level
from .llm_client import LLMClient
from .models import SyncError
from .plan_store import PlanStore
from .sboulder_collector import SBoulderCollector

log = logging.getLogger("climbing_coach")
log.addHandler(logging.NullHandler())

ROUND_LIMIT_RESULT = (
    "Limite d'appels d'outils atteinte : non exécuté. "
    "Réponds maintenant avec les informations déjà obtenues."
)


# One sync at a time, even when a new session replaces one that is still syncing.
_sync_lock = threading.Lock()


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

class ClimbingCoach:
    """
    Top-level orchestrator. The only class you need in the notebook.

    Handles:
    - Session lifecycle (start/reset)
    - Profile persistence
    - Stats injection into coaching prompts
    """

    def __init__(
        self,
        llm: LLMClient,
        profile: Optional[ClimberProfile] = None,
        db_path: Optional[str | Path] = None,
        profile_path: str | Path = "climber_profile.json",
        auto_sync: bool = False,

    ):
        self.llm = llm
        self.profile = profile
        self.profile_path = Path(profile_path)
        self.auto_sync = auto_sync
        self.plans = PlanStore(self.profile_path.parent / "coach_plans.json")
        self._tools: Optional[CoachTools] = None
        self._state_lock = threading.Lock()  # guards the two flags below
        self._syncing = False
        self._closing = False

        # StatsBuilder is optional — works without a DB
        self.stats_builder: Optional[StatsBuilder] = None
        self.collector: Optional[SBoulderCollector] = None
        if db_path and Path(db_path).exists():
            self.collector = SBoulderCollector(
                user_id=self.profile.sboulder_user_id if self.profile else None,
                db_path=db_path
            )
            self.stats_builder = StatsBuilder(db_path)
            log.info("StatsBuilder ready (db=%s)", db_path)
        elif db_path:
            log.warning("DB path %s not found — stats will be unavailable", db_path)

    # ------------------------------------------------------------------
    # Factory methods (mirror LLMClient factories)
    # ------------------------------------------------------------------

    @classmethod
    def from_openrouter(
        cls,
        api_key: str,
        model: str = "google/gemma-4-31b-it",
        profile: Optional[ClimberProfile] = None,
        db_path: Optional[str | Path] = None,
        profile_path: str | Path = "climber_profile.json",
        auto_sync: bool = False,
        **llm_kwargs,
    ) -> "ClimbingCoach":
        llm = LLMClient.openrouter(api_key=api_key, model=model, **llm_kwargs)
        return cls(llm=llm, profile=profile, db_path=db_path, profile_path=profile_path, auto_sync=auto_sync)

    # ------------------------------------------------------------------
    # Session lifecycle
    # ------------------------------------------------------------------

    def _prepare_session(self) -> str:
        """
        Reset history, build the agent system prompt, and return the
        opening trigger message. Shared by start_session() and start_session_stream().
        Stats are no longer pre-injected — the agent fetches them via tools.
        """
        self.llm.reset_history()

        if not self.profile:
            raise ValueError(
                "No profile loaded. Load one with ClimberProfile.load()."
            )
        if self.stats_builder and self.auto_sync:
            try:
                self.collector.sync_from_profile(self.profile)
            except SyncError as e:  # start anyway, on the data we have
                log.warning("Auto-sync incomplete: %s", e)
        self._sync_profile_from_stats(self._build_stats())
        self._tools = CoachTools(self)
        self.llm.set_system(self._tools.system_prompt())
        return f"Bonjour coach, c'est {self.profile.name or 'grimpeur'}."

    def _agent_reply(self, message: str) -> str:
        """Run the tool loop for one user message, return the final reply."""
        return self.chat_agent(message, self._tools.schemas, self._tools.tool_map)["reply"]

    def start_session(self) -> str:
        """
        Reset history, build the agent system prompt, and send the opening
        message through the tool loop. Returns the coach's opening line.
        """
        opening_trigger = self._prepare_session()
        return self._agent_reply(opening_trigger)

    def start_session_stream(self):
        """Same as start_session(); yields the opening line once the tool
        rounds are done (the reply arrives as one chunk)."""
        opening_trigger = self._prepare_session()
        yield self._agent_reply(opening_trigger)

    def chat(self, message: str) -> str:
        """Send a message and get the coach's reply (agent loop)."""
        if self._tools is None:
            raise RuntimeError("Call start_session() before chat().")
        return self._agent_reply(message)

    def chat_stream(self, message: str):
        """Send a message, run the agent loop, yield the final reply.
        Tool rounds happen before the reply, so it arrives in one chunk."""
        if self._tools is None:
            raise RuntimeError("Call start_session() before chat().")
        yield self._agent_reply(message)

    # ------------------------------------------------------------------
    # Agentic loop (tool-calling)
    # ------------------------------------------------------------------

    def chat_agent(
        self,
        message: str,
        tools: list[dict],
        tool_map: dict,
        max_rounds: int = 4,
    ) -> dict:
        """
        Run the tool loop: user message -> LLM round -> tool execution -> ...
        until the model answers in plain text. After max_rounds, pending calls
        are refused and the model gets one last round without tools, so the
        history never ends on an unanswered tool call (providers reject that).

        tools: OpenAI-format tool schemas. tool_map: {tool name: callable}.
        Tool outputs must stay compact (cheap models hallucinate on large
        tool results). Returns {"reply": str, "rounds": [{"tool", "arguments",
        "result"}]} so callers can log/inspect what the model did.
        """
        if not self.profile:
            raise RuntimeError("No profile loaded. Load one with ClimberProfile.load().")
        trace: list[dict] = []
        text, tool_calls = self.llm.chat_tools(message, tools=tools or None)
        for _ in range(max_rounds):
            if not tool_calls:
                break
            results = []
            for tc in tool_calls:
                args, result = self._run_tool(tc, tool_map)
                trace.append({"tool": tc["name"], "arguments": args, "result": result})
                results.append({"tool_call_id": tc["id"], "content": result})
            self.llm.add_tool_results(results)
            text, tool_calls = self.llm.call_round(tools or None)
        if tool_calls:
            self.llm.add_tool_results([
                {"tool_call_id": tc["id"], "content": ROUND_LIMIT_RESULT} for tc in tool_calls
            ])
            text, _ = self.llm.call_round()
            text = text or "(limite de tours d'outils atteinte sans réponse finale)"
        return {"reply": text or "", "rounds": trace}

    @staticmethod
    def _run_tool(tool_call: dict, tool_map: dict) -> tuple[Optional[dict], str]:
        """Run one tool call. Returns (parsed arguments, result text); every
        failure becomes a result the model can read and recover from."""
        name = tool_call["name"]
        fn = tool_map.get(name)
        if fn is None:
            return None, f"Outil inconnu : {name}. Outils disponibles : {', '.join(tool_map)}"
        try:
            args = json.loads(tool_call["arguments"] or "{}")
        except json.JSONDecodeError as e:
            return None, f"Arguments JSON invalides ({e}) — réessaie avec un JSON valide."
        if args is None:  # some models send "null" for a tool without arguments
            args = {}
        if not isinstance(args, dict):
            return None, f"Arguments invalides pour {name} : un objet JSON est attendu."
        try:
            return args, str(fn(**args))
        except TypeError as e:
            return args, f"Arguments invalides pour {name} : {e}"
        except Exception as e:
            log.exception("tool %s failed", name)
            return args, f"Échec de l'outil {name} : {e}"

    def sync_now(self) -> Optional[ClimbingStats]:
        """Manually trigger a sync, regardless of auto_sync setting. Returns the
        fresh stats; raises SyncError if sboulder sent nothing or partial data."""
        if not self.stats_builder or not self.profile:
            raise RuntimeError("No collector/profile configured — cannot sync.")
        if not _sync_lock.acquire(blocking=False):
            raise RuntimeError("une synchronisation est déjà en cours")
        try:
            with self._state_lock:
                if self._closing:
                    raise RuntimeError("session fermée")
                self._syncing = True
            try:
                return self._sync_and_refresh()
            finally:
                with self._state_lock:
                    self._syncing = False
                    if self._closing:  # close() was called meanwhile
                        self._release()
        finally:
            _sync_lock.release()

    def _sync_and_refresh(self) -> Optional[ClimbingStats]:
        log.info("Manual sync triggered for user %s", self.profile.sboulder_user_id)
        try:
            self.collector.sync_from_profile(self.profile)
        finally:  # even a partial sync may have brought new ascents
            stats = self._build_stats()
            if not self._closing:  # a newer session owns the profile file now
                self._sync_profile_from_stats(stats)
        return stats

    def _sync_profile_from_stats(self, stats: Optional[ClimbingStats]) -> None:
        """
        Copy DB-derived facts (current Arkose redpoint/flash level) into the
        profile — deterministic, no LLM involved. Saves the profile if
        anything actually changed.
        """
        if not stats or not self.profile:
            return
        changed = False
        if stats.current_level and stats.current_level != self.profile.current_redpoint_level_arkose:
            self.profile.current_redpoint_level_arkose = stats.current_level
            changed = True
        if stats.current_flash_level and stats.current_flash_level != self.profile.current_flash_level_arkose:
            self.profile.current_flash_level_arkose = stats.current_flash_level
            changed = True
        if changed:
            self.save_profile()
            log.info("Profile levels auto-updated from stats")

    # ------------------------------------------------------------------
    # Profile
    # ------------------------------------------------------------------

    def available_gyms(self) -> list[str]:
        """Gym slugs known to the DB — the only valid values for profile.gyms."""
        if not self.stats_builder:
            return []
        return self.stats_builder.all_gyms()

    def save_profile(self, path: Optional[str | Path] = None) -> None:
        """Save the current profile to JSON."""
        if not self.profile:
            raise RuntimeError("No profile to save.")
        self.profile.save(path or self.profile_path)

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    def get_stats(self) -> Optional[ClimbingStats]:
        """Return current stats, or None if no DB is configured."""
        return self._build_stats()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _build_stats(self) -> Optional[ClimbingStats]:
        if not self.stats_builder or not self.profile or not self.profile.sboulder_user_id:
            return None
        
        min_level = None
        if self.profile.current_flash_level_arkose:
            min_level = encode_grade_level(self.profile.current_flash_level_arkose)

        return self.stats_builder.build(
            user_id=self.profile.sboulder_user_id,
            gyms=self.profile.gyms or None,
            min_level=min_level
        )

    def close(self) -> None:
        """Release the DB connections. The coach is unusable afterwards. If a
        sync is running, it finishes first and then releases them itself."""
        with self._state_lock:
            self._closing = True
            if not self._syncing:
                self._release()

    def _release(self) -> None:
        try:
            if self.stats_builder:
                self.stats_builder.close()
        finally:
            if self.collector:
                self.collector.close()
