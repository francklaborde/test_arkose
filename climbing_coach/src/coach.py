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
from pathlib import Path
from typing import Optional

from .climber_profile import ClimberProfile
from .climbing_stats import ClimbingStats, StatsBuilder
from .coaching_prompts import SessionPlan
from .coach_tools import CoachTools
from .llm_client import LLMClient
from .sboulder_collector import SBoulderCollector, encode_grade_level

log = logging.getLogger("climbing_coach")
log.addHandler(logging.NullHandler())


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
        self.plans: list[SessionPlan] = []
        self._db_path = db_path
        self._tools: Optional[CoachTools] = None

        # StatsBuilder is optional — works without a DB
        self._stats_builder: Optional[StatsBuilder] = None
        if db_path and Path(db_path).exists():
            self.collector = SBoulderCollector(
                user_id=self.profile.sboulder_user_id if self.profile else None,
                db_path=db_path
            )
            self._stats_builder = StatsBuilder(db_path)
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
        if self._stats_builder and self.auto_sync:
            self.collector.sync_from_profile(self.profile)
        self._sync_profile_from_stats(self._build_stats())
        if self._db_path:
            self.load_plans_from_file()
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
        until the model answers in plain text or max_rounds is reached.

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
                fn = tool_map.get(tc["name"])
                args = None
                if fn is None:
                    result = f"Outil inconnu : {tc['name']}. Outils disponibles : {', '.join(tool_map)}"
                else:
                    try:
                        args = json.loads(tc["arguments"] or "{}")
                    except json.JSONDecodeError as e:
                        result = f"Arguments JSON invalides ({e}) — réessaie avec un JSON valide."
                    if args is not None:
                        try:
                            result = str(fn(**args))
                        except TypeError as e:
                            result = f"Arguments invalides pour {tc['name']} : {e}"
                        except Exception as e:
                            result = f"Échec de l'outil {tc['name']} : {e}"
                trace.append({"tool": tc["name"], "arguments": args, "result": result})
                results.append({"tool_call_id": tc["id"], "content": result})
            self.llm.add_tool_results(results)
            text, tool_calls = self.llm.call_round(tools or None)
        if tool_calls:
            text = text or "(limite de tours d'outils atteinte sans réponse finale)"
        return {"reply": text or "", "rounds": trace}

    def sync_now(self) -> None:
        """Manually trigger a sync, regardless of auto_sync setting."""
        if not self._stats_builder or not self.profile:
            raise RuntimeError("No collector/profile configured — cannot sync.")
        self.collector.sync_from_profile(self.profile)
        self._sync_profile_from_stats(self._build_stats())
        log.info("Manual sync triggered for user %s", self.profile.sboulder_user_id)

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
    # Session plan
    # ------------------------------------------------------------------

    @property
    def plans_file(self) -> Path:
        return self.profile_path.parent / "coach_plans.json"

    def load_plans_from_file(self) -> None:
        """Load persisted plans into self.plans (keeps saved ids/timestamps)."""
        if not self.plans_file.exists():
            self.plans = []
            return
        try:
            raw = json.loads(self.plans_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            self.plans = []
            return
        plans = []
        for d in raw:
            p = SessionPlan.from_dict(d)
            p.id = d.get("id") or p.id
            p.generated_at = d.get("generated_at") or p.generated_at
            plans.append(p)
        self.plans = plans

    def save_plans_to_file(self) -> None:
        self.plans_file.write_text(
            json.dumps([p.to_dict() for p in self.plans], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def available_gyms(self) -> list[str]:
        """Gym slugs known to the DB — the only valid values for profile.gyms."""
        if not self._stats_builder:
            return []
        return self._stats_builder._all_gyms()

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
        if not self._stats_builder or not self.profile or not self.profile.sboulder_user_id:
            return None
        
        min_level = None
        if self.profile.current_flash_level_arkose:
            min_level = encode_grade_level(self.profile.current_flash_level_arkose)

        return self._stats_builder.build(
            user_id=self.profile.sboulder_user_id,
            gyms=self.profile.gyms or None,
            min_level=min_level
        )

    def close(self):
        if self._stats_builder:
            self._stats_builder.close()