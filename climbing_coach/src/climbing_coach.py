"""
climbing_coach.py
------------------
Backward-compatible facade. The implementation is split across:

  climbing_stats.py    — StatsBuilder, ClimbingStats, RouteTypeStat, RecentAscent
  coaching_prompts.py  — PlanBlock, SessionPlan
  llm_client.py        — LLMClient
  coach.py             — ClimbingCoach

Kept as a thin re-export so existing imports keep working unchanged, e.g.:

    from climbing_coach import ClimbingCoach
    from climber_profile import ClimberProfile

    profile = ClimberProfile.load("franck.json")
    coach = ClimbingCoach.from_openrouter(profile=profile, db_path="climbing.db")

    coach.start_session()
    coach.chat("Bonjour !")
"""

from .climbing_stats import ClimbingStats, RecentAscent, RouteTypeStat, StatsBuilder
from .coaching_prompts import PlanBlock, SessionPlan
from .llm_client import LLMClient
from .coach import ClimbingCoach

__all__ = [
    "ClimbingStats", "RouteTypeStat", "RecentAscent", "StatsBuilder",
    "PlanBlock", "SessionPlan",
    "LLMClient",
    "ClimbingCoach",
]
