"""
coach_tools.py
--------------
Tools for the agentic loop (ClimbingCoach.chat_agent): capped DB reads,
coach memory (notes JSON) and plans (PlanStore, a JSON file next to the
profile).

Outputs are deliberately compact — small models hallucinate on large
tool results. Schemas stay dumb-simple: one-line descriptions, defaults
everywhere, enums instead of free text where possible.
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from ._utils import _now_iso, write_json
from .coaching_prompts import PlanBlock, SessionPlan
from .grades import (
    COLOR_TO_CODE_FR,
    ROUTE_TYPE_LEAF_IDS,
    ROUTE_TYPES_FR,
    decode_grade,
    decode_route_types,
    sboulder_url,
)

TYPE_FR = {"send": "envoi", "flash": "flash"}
JOURS_FR = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]
MOIS_FR = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet",
           "août", "septembre", "octobre", "novembre", "décembre"]

NOTE_SECTIONS = ["objectifs", "blessures", "conseils_recents", "memo"]
# Fields the agent may write in gym_info.json. A hand-edited file may hold
# any other field: get_gym_info shows every non-empty one.
GYM_INFO_FIELDS = ["equipement", "poids", "horaires", "notes"]
MAX_GYM_INFO_FIELD = 1000
MAX_GYM_INFO_OUTPUT = 3000
PLAN_INT_FIELDS = ("sets", "duration_min", "rest_sec")
PLAN_TEXT_FIELDS = ("name", "reps", "notes")
MAX_PYRAMID_GRADES = 15
MAX_FOUND_BOULDERS = 15
# Leaf route types the agent can search by, keyed by their French label.
ROUTE_TYPE_BY_LABEL = {ROUTE_TYPES_FR[i]: i for i in sorted(ROUTE_TYPE_LEAF_IDS)}


def _opt_int(v) -> int | None:
    if v in (None, "", 0):
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def _setter(raw) -> str:
    try:
        v = json.loads(raw) if raw else []
        return ", ".join(v) if isinstance(v, list) else str(v)
    except (json.JSONDecodeError, TypeError):
        return str(raw or "")


class CoachTools:
    """Builds the tool callables + schemas + agent system prompt for a coach."""

    def __init__(self, coach):
        self.coach = coach
        self.stats = coach.stats_builder  # None when there is no DB
        self.notes_path = Path(coach.profile_path).parent / "coach_notes.json"
        self.gym_info_path = Path(coach.profile_path).parent / "gym_info.json"
        self.gyms = coach.available_gyms()

    # ------------------------------------------------------------------
    # DB helpers
    # ------------------------------------------------------------------

    def _user_id(self) -> str:
        return self.coach.profile.sboulder_user_id if self.coach.profile else ""

    @staticmethod
    def _clip_days(days) -> int:
        try:
            return max(1, min(int(days), 365))
        except (TypeError, ValueError):
            return 90

    # ------------------------------------------------------------------
    # Data reads (capped)
    # ------------------------------------------------------------------

    def get_profile(self) -> str:
        """Profil du grimpeur : niveau, salles, blessures, objectifs, préférences de coach."""
        p = self.coach.profile
        if not p:
            return "Profil non chargé."
        L = ["Profil grimpeur"]
        if p.gyms:
            L.append("- Salles : " + ", ".join(p.gyms))
        lvl = []
        if p.current_redpoint_level_arkose:
            lvl.append("redpoint " + p.current_redpoint_level_arkose)
        if p.current_flash_level_arkose:
            lvl.append("flash " + p.current_flash_level_arkose)
        if lvl:
            L.append("- Niveau : " + " · ".join(lvl))
        if p.started_at_level:
            L.append(f"  (départ : {p.started_at_level})")
        phys = []
        if p.sex:
            phys.append(p.sex)
        if p.age:
            phys.append(f"{p.age} ans")
        if p.height_cm:
            phys.append(f"{p.height_cm} cm")
        if p.weight_kg:
            phys.append(f"{p.weight_kg} kg")
        if p.ape_index is not None:
            phys.append(f"envergure {p.ape_index:+d} cm")
        if phys:
            L.append("- Physique : " + ", ".join(phys))
        if p.years_climbing:
            L.append(f"- Grimpe depuis {p.years_climbing} an(s)")
        if p.preferred_styles:
            L.append("- Styles : " + ", ".join(p.preferred_styles))
        if p.self_strengths:
            L.append("- Points forts : " + ", ".join(p.self_strengths))
        if p.self_weaknesses:
            L.append("- Points faibles : " + ", ".join(p.self_weaknesses))
        active = [i for i in p.injuries if i.active]
        if active:
            L.append("- Blessures actives (à respecter STRICTEMENT dans tout conseil) :")
            for i in active:
                ev = " (éviter : " + ", ".join(i.avoid) + ")" if i.avoid else ""
                L.append(f"  - {i.description}{ev}")
        if p.gym_sessions_per_week:
            L.append(f"- Rythme : {p.gym_sessions_per_week} séances/semaine"
                     + (f", ~{p.typical_session_duration_min} min" if p.typical_session_duration_min else ""))
        if p.short_term_goals:
            L.append("- Objectif court terme : " + ", ".join(p.short_term_goals))
        if p.long_term_goals:
            L.append("- Objectif long terme : " + ", ".join(p.long_term_goals))
        L.append(f"- Préférences coach : ton {p.coach_tone}, langue {p.coach_language}")
        return "\n".join(L)

    def get_recent_ascents(self, days: int = 30, gym: str = "") -> str:
        """Envois et flashs récents du grimpeur (25 max)."""
        if not self.stats:
            return "Pas de base de données configurée."
        if gym and gym not in self.gyms:
            return f"Gym inconnue : {gym}. Gyms disponibles : {', '.join(self.gyms + [''])}"
        days = self._clip_days(days)
        q = ("SELECT a.ascent_type, a.detected_at, b.gym, b.grade, b.holds_color, b.route_setter "
             "FROM ascents a JOIN boulders b ON b.boulder_id = a.boulder_id "
             "WHERE a.user_id = ? AND a.detected_at >= date('now', ?)")
        args = [self._user_id(), f"-{days} day"]
        if gym:
            q += " AND b.gym = ?"
            args.append(gym)
        q += " ORDER BY a.detected_at DESC LIMIT 25"
        rows = self.stats.query(q, args)
        if not rows:
            return f"Aucun envoi/flash sur les {days} derniers jours."
        out = [f"Envois & flashs des {days} derniers jours ({len(rows)} affichés) :"]
        for r in rows:
            setter = _setter(r["route_setter"])
            out.append(f"- {r['detected_at'][:10]} · {TYPE_FR.get(r['ascent_type'], r['ascent_type'])} · "
                       f"{decode_grade(r['holds_color'], r['grade'])} · {r['gym']}"
                       + (f" ({setter})" if setter else ""))
        return "\n".join(out)

    def get_grade_pyramid(self, days: int = 90) -> str:
        """Répartition de ses ascensions par cotation (facile → dur)."""
        if not self.stats:
            return "Pas de base de données configurée."
        days = self._clip_days(days)
        rows = self.stats.query(
            "SELECT b.holds_color, b.grade, "
            "SUM(CASE WHEN a.ascent_type='send' THEN 1 ELSE 0 END) AS s, "
            "SUM(CASE WHEN a.ascent_type='flash' THEN 1 ELSE 0 END) AS f "
            "FROM ascents a JOIN boulders b ON b.boulder_id = a.boulder_id "
            "WHERE a.user_id=? AND a.detected_at >= date('now', ?) "
            "GROUP BY b.holds_color, b.grade ORDER BY b.holds_color, b.grade",
            [self._user_id(), f"-{days} day"])
        if not rows:
            return f"Aucune ascension sur les {days} derniers jours."
        out = [f"Pyramide par grade ({days} j), facile → dur :"]
        easier = len(rows) - MAX_PYRAMID_GRADES
        if easier > 0:  # the hardest grades are the ones that matter for coaching
            out.append(f"… {easier} grades plus faciles non affichés")
        for r in rows[-MAX_PYRAMID_GRADES:]:
            out.append(f"- {decode_grade(r['holds_color'], r['grade'])} : {r['s']} envoi(s), {r['f']} flash")
        return "\n".join(out)

    def get_style_breakdown(self, days: int = 90) -> str:
        """Répartition de ses ascents par type de prise/mouvement (forces/faiblesses)."""
        if not self.stats:
            return "Pas de base de données configurée."
        days = self._clip_days(days)
        rows = self.stats.query(
            "SELECT b.route_types FROM ascents a "
            "JOIN boulders b ON b.boulder_id = a.boulder_id "
            "WHERE a.user_id=? AND a.detected_at >= date('now', ?)",
            [self._user_id(), f"-{days} day"])
        counts = {}
        for r in rows:
            try:
                ids = json.loads(r["route_types"] or "[]")
            except json.JSONDecodeError:
                ids = []
            for i in ids:
                if i in ROUTE_TYPE_LEAF_IDS:
                    counts[i] = counts.get(i, 0) + 1
        if not counts:
            return f"Aucun type de voie enregistré sur les {days} derniers jours."
        top = sorted(counts.items(), key=lambda kv: -kv[1])[:10]
        out = [f"Types de voie sur {len(rows)} ascensions ({days} j), principaux :"]
        out += [f"- {ROUTE_TYPES_FR.get(i, str(i))} : {n}" for i, n in top]
        return "\n".join(out)

    def get_boulder(self, boulder_id: str) -> str:
        """Détail d'un bloc précis : cotation, types, gym, stats salle, historique du grimpeur dessus."""
        if not self.stats:
            return "Pas de base de données configurée."
        rows = self.stats.query(
            "SELECT b.*, "
            "(SELECT COUNT(*) FROM ascents a WHERE a.boulder_id=b.boulder_id AND a.user_id=?) AS mine, "
            "(SELECT COUNT(*) FROM ascents a WHERE a.boulder_id=b.boulder_id AND a.user_id=? AND a.ascent_type='flash') AS my_flashes "
            "FROM boulders b WHERE b.boulder_id=?",
            [self._user_id(), self._user_id(), boulder_id])
        if not rows:
            return f"Aucun bloc avec l'id '{boulder_id}' en base."
        r = rows[0]
        try:
            ids = json.loads(r["route_types"] or "[]")
        except json.JSONDecodeError:
            ids = []
        types = decode_route_types([i for i in ids if i in ROUTE_TYPE_LEAF_IDS], lang="fr")
        setter = _setter(r["route_setter"])
        L = [f"Boulder {r['boulder_id']} @ {r['gym']}",
             f"- Cotation : {decode_grade(r['holds_color'], r['grade'])} (zone {r['zone']}, label {r['label']})"]
        if setter:
            L.append(f"- Setter : {setter}")
        if types:
            L.append("- Types : " + ", ".join(types))
        L.append(f"- Salle : {r['sents_count']} envois, {r['flashes_count']} flashs")
        L.append(f"- Toi : {r['mine']} ascension(s), dont {r['my_flashes']} flash")
        return "\n".join(L)

    def find_boulders(self, route_type: str, gym: str = "", color: str = "",
                      include_sent: bool = False) -> str:
        """Blocs encore au mur d'un type de prise/mouvement donné (15 max)."""
        if not self.stats:
            return "Pas de base de données configurée."
        type_id = ROUTE_TYPE_BY_LABEL.get(route_type)
        if type_id is None:
            return f"Type inconnu : {route_type}. Types : {', '.join(ROUTE_TYPE_BY_LABEL)}"
        if gym and gym not in self.gyms:
            return f"Gym inconnue : {gym}. Gyms disponibles : {', '.join(self.gyms)}"
        if color and color not in COLOR_TO_CODE_FR:
            return f"Couleur inconnue : {color}. Couleurs : {', '.join(COLOR_TO_CODE_FR)}"
        # closed_at is the planned removal date, often set in advance: a
        # boulder is still on the wall until that date passes.
        q = ("SELECT b.* FROM boulders b "
             "WHERE (b.closed_at IS NULL OR b.closed_at > ?) "
             "AND EXISTS (SELECT 1 FROM json_each(b.route_types) WHERE value = ?)")
        args: list = [_now_iso(), type_id]
        if gym:
            q += " AND b.gym = ?"
            args.append(gym)
        if color:
            q += " AND b.holds_color = ?"
            args.append(COLOR_TO_CODE_FR[color])
        if not include_sent:
            q += " AND NOT EXISTS (SELECT 1 FROM ascents a WHERE a.boulder_id = b.boulder_id AND a.user_id = ?)"
            args.append(self._user_id())
        q += " ORDER BY b.holds_color, CAST(b.grade AS INTEGER), b.gym LIMIT ?"
        args.append(MAX_FOUND_BOULDERS)
        rows = self.stats.query(q, args)
        if not rows:
            return f"Aucun bloc « {route_type} » au mur avec ces filtres."
        out = [f"Blocs « {route_type} » au mur ({len(rows)} affichés, facile → dur) :"]
        for r in rows:
            try:
                ids = json.loads(r["route_types"] or "[]")
            except json.JSONDecodeError:
                ids = []
            others = decode_route_types([i for i in ids if i in ROUTE_TYPE_LEAF_IDS and i != type_id], lang="fr")
            num = f" n°{r['boulder_num']}" if r["boulder_num"] else ""
            line = (f"- {decode_grade(r['holds_color'], r['grade'])} · {r['gym']}{num}"
                    f" (zone {r['zone']}) · {r['sents_count']} envois salle")
            if others:
                line += " · aussi : " + ", ".join(others)
            out.append(line + f" · id {r['boulder_id']} · {sboulder_url(r['gym'], r['boulder_id'])}")
        return "\n".join(out)

    # ------------------------------------------------------------------
    # Coach memory (notes JSON)
    # ------------------------------------------------------------------

    def _load_notes(self) -> dict:
        """A corrupt file raises instead of reading as empty, so the next
        write can't wipe notes that may still be recoverable."""
        if not self.notes_path.exists():
            return {}
        return json.loads(self.notes_path.read_text(encoding="utf-8"))

    def read_notes(self, section: str = "all") -> str:
        """Mémoire du coach : objectifs de travail, suivi blessures, conseils déjà donnés."""
        notes = self._load_notes()
        if not notes:
            return "Aucune note pour l'instant — utilise write_notes pour en créer."
        keys = list(notes) if section == "all" else ([section] if section in notes else [])
        if not keys:
            return f"Aucune note pour la section '{section}' (sections : {', '.join(NOTE_SECTIONS + ['all'])})."
        return "\n".join(f"## {k}\n{notes[k]}" for k in keys)[:2000]

    def write_notes(self, section: str, content: str) -> str:
        """Mettre à jour une section de la mémoire du coach (remplace le contenu)."""
        if section not in NOTE_SECTIONS:
            return f"Section inconnue : {section}. Sections : {', '.join(NOTE_SECTIONS)}"
        content = (content or "").strip()[:1500]
        notes = self._load_notes()
        others = {k: v for k, v in notes.items() if k != section}
        write_json(self.notes_path, {**others, section: content} if content else others)
        return f"Note '{section}' enregistrée ({len(content)} caractères)."

    # ------------------------------------------------------------------
    # Gym info (gym_info.json: {gym: {field: text or list of text}})
    # ------------------------------------------------------------------

    def _load_gym_info(self) -> dict:
        """Like _load_notes, a corrupt file raises rather than reading as empty.
        The file is hand-edited, so a wrong shape raises a message the agent
        can relay (the tool loop turns exceptions into tool results)."""
        if not self.gym_info_path.exists():
            return {}
        info = json.loads(self.gym_info_path.read_text(encoding="utf-8"))
        # ValueError, not TypeError: _run_tool reports TypeError as bad tool arguments.
        if not isinstance(info, dict):
            raise ValueError("gym_info.json mal formé : attendu {\"arkose/salle\": {champ: valeur}}")  # noqa: TRY004
        bad = [gym for gym, fields in info.items() if not isinstance(fields, dict)]
        if bad:
            raise ValueError(f"gym_info.json mal formé : {', '.join(bad)} doit être un objet {{champ: valeur}}")
        return info

    def get_gym_info(self, gym: str = "") -> str:
        """Infos sur une salle (ou toutes) : équipement, poids, horaires, notes."""
        if gym and gym not in self.gyms:
            return f"Gym inconnue : {gym}. Gyms disponibles : {', '.join(self.gyms)}"
        info = self._load_gym_info()
        out = []
        for name in ([gym] if gym else sorted(info)):
            lines = []
            for field, value in (info.get(name) or {}).items():
                text = ", ".join(map(str, value)) if isinstance(value, list) else str(value or "")
                if text.strip():
                    lines.append(f"- {field} : {text.strip()}")
            if lines:
                out.append(f"## {name}\n" + "\n".join(lines))
        if not out:
            target = f"pour {gym}" if gym else "sur les salles"
            return f"Aucune info {target} — demande au grimpeur et enregistre-la avec update_gym_info."
        return "\n".join(out)[:MAX_GYM_INFO_OUTPUT]

    def update_gym_info(self, gym: str, field: str, content: str) -> str:
        """Enregistrer une info sur une salle (remplace le champ ; vide = efface)."""
        if gym not in self.gyms:
            return f"Gym inconnue : {gym}. Gyms disponibles : {', '.join(self.gyms)}"
        if field not in GYM_INFO_FIELDS:
            return f"Champ inconnu : {field}. Champs : {', '.join(GYM_INFO_FIELDS)}"
        content = (content or "").strip()[:MAX_GYM_INFO_FIELD]
        info = self._load_gym_info()
        fields = {k: v for k, v in (info.get(gym) or {}).items() if k != field}
        if content:
            fields = {**fields, field: content}
        others = {k: v for k, v in info.items() if k != gym}
        write_json(self.gym_info_path, {**others, gym: fields} if fields else others)
        return f"Info '{field}' de {gym} enregistrée ({len(content)} caractères)."

    # ------------------------------------------------------------------
    # Plans (coach.plans, a PlanStore)
    # ------------------------------------------------------------------

    def _mk_blocks(self, arr) -> list[PlanBlock]:
        out = []
        for it in (arr or []):
            if not isinstance(it, dict) or not str(it.get("name") or "").strip():
                raise ValueError("chaque exercice doit avoir un 'name' non vide")
            # Models often send text fields as numbers (reps: 5).
            texts = {k: str(it[k]) for k in PLAN_TEXT_FIELDS if it.get(k) is not None}
            numbers = {k: _opt_int(it.get(k)) for k in PLAN_INT_FIELDS}
            out.append(PlanBlock(**texts, **numbers))
        return out

    def save_plan(self, title=None, blocks=None, warmup=None, cooldown=None,
                  total_duration_min=None, program_title=None, session_index=None,
                  session_total=None) -> str:
        """Enregistrer une séance d'entraînement (ou une séance d'un programme)."""
        if not str(title or "").strip():
            return "Plan invalide : 'title' est requis."
        try:
            main = self._mk_blocks(blocks)
            warm = self._mk_blocks(warmup)
            cool = self._mk_blocks(cooldown)
        except ValueError as e:
            return f"Plan invalide : {e}"
        if not main:
            return "Plan invalide : 'blocks' (série principale) requis, au moins 1 exercice."
        plan = SessionPlan(
            title=str(title).strip(),
            program_title=(program_title or "").strip() or None,
            session_index=_opt_int(session_index),
            session_total=_opt_int(session_total),
            warmup=warm,
            blocks=main,
            cooldown=cool,
            total_duration_min=_opt_int(total_duration_min),
        )
        total = self.coach.plans.add(plan)
        n = len(warm) + len(main) + len(cool)
        msg = f"Plan « {plan.title} » enregistré — {n} exercices"
        if plan.program_title:
            msg += f" (programme « {plan.program_title} », séance {plan.session_index or '?'}/{plan.session_total or '?'})"
        if plan.total_duration_min:
            msg += f", ~{plan.total_duration_min} min"
        return msg + f". Total : {total} plans."

    def read_plan(self) -> str:
        """Plans enregistrés (séances/programmes) — à lire avant de construire du nouveau training."""
        plans = self.coach.plans.load()
        if not plans:
            return "Aucun plan enregistré pour l'instant."
        shown = plans[-8:]
        out = [f"Plans enregistrés ({len(plans)}, {len(shown)} affichés) :"]
        for p in shown:
            head = p.title or "Séance"
            if p.program_title:
                head = f"[{p.program_title} {p.session_index or '?'}/{p.session_total or '?'}] {head}"
            if p.total_duration_min:
                head += f" (~{p.total_duration_min} min)"
            out.append("- " + head)
            for key in ("warmup", "blocks", "cooldown"):
                for b in getattr(p, key):
                    bits = [b.name]
                    if b.sets:
                        bits.append(f"{b.sets}x")
                    if b.reps:
                        bits.append(str(b.reps))
                    if b.duration_min:
                        bits.append(f"{b.duration_min} min")
                    if b.rest_sec:
                        bits.append(f"repos {b.rest_sec}s")
                    out.append("   " + " · ".join(bits))
        return ("\n".join(out))[:2500]

    # ------------------------------------------------------------------
    # Schemas + agent system prompt
    # ------------------------------------------------------------------

    @property
    def tool_map(self) -> dict:
        return {
            "get_profile": self.get_profile,
            "get_recent_ascents": self.get_recent_ascents,
            "get_grade_pyramid": self.get_grade_pyramid,
            "get_style_breakdown": self.get_style_breakdown,
            "get_boulder": self.get_boulder,
            "find_boulders": self.find_boulders,
            "get_gym_info": self.get_gym_info,
            "update_gym_info": self.update_gym_info,
            "read_notes": self.read_notes,
            "write_notes": self.write_notes,
            "save_plan": self.save_plan,
            "read_plan": self.read_plan,
        }

    @property
    def schemas(self) -> list[dict]:
        def t(name, description, properties, required=None) -> dict:
            d = {
                "type": "function",
                "function": {
                    "name": name,
                    "description": description,
                    "parameters": {"type": "object", "properties": properties, "additionalProperties": False},
                },
            }
            if required:
                d["function"]["required"] = required
            return d

        block = {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Nom de l'exercice (ex: 'Tractions', 'Gainage planche')"},
                "sets": {"type": "integer", "description": "Nombre de séries (0 si absent)", "default": 0},
                "reps": {"type": "string", "description": "Reps (ex: '8-10', 'max') — vide si absent"},
                "duration_min": {"type": "integer", "description": "Durée en minutes (0 si absente)", "default": 0},
                "rest_sec": {"type": "integer", "description": "Repos entre séries en secondes (0 si absent)", "default": 0},
                "notes": {"type": "string", "description": "Note courte — vide si absente"},
            },
            "required": ["name"],
        }

        return [
            t("get_profile", "Profil du grimpeur : niveau, salles, blessures, objectifs, préférences de coach.", {}),
            t("get_recent_ascents", "Envois et flashs récents du grimpeur (25 max).",
              {"days": {"type": "integer", "description": "Fenêtre en jours (ex: 7, 30)", "default": 30},
               "gym": {"type": "string", "description": "Restreindre à une gym. Vide = toutes.",
                       "enum": self.gyms + [""], "default": ""}}),
            t("get_grade_pyramid", "Répartition de ses ascensions par cotation (facile → dur).",
              {"days": {"type": "integer", "description": "Fenêtre en jours", "default": 90}}),
            t("get_style_breakdown", "Répartition de ses ascents par type de prise/mouvement (forces/faiblesses).",
              {"days": {"type": "integer", "description": "Fenêtre en jours", "default": 90}}),
            t("get_boulder", "Détail d'un bloc précis : cotation, types, stats salle, son historique dessus.",
              {"boulder_id": {"type": "string", "description": "id du bloc (ex: 'GsPdH4GTPWCwScmBg')"}},
              required=["boulder_id"]),
            t("find_boulders", "Chercher des blocs encore au mur par type de prise/mouvement (pince, arquée, plat...), non encore envoyés par défaut.",
              {"route_type": {"type": "string", "description": "Type recherché (Arquée = crimp, Pince = pinch, Plat = sloper)",
                              "enum": list(ROUTE_TYPE_BY_LABEL)},
               "gym": {"type": "string", "description": "Restreindre à une gym. Vide = toutes.",
                       "enum": self.gyms + [""], "default": ""},
               "color": {"type": "string", "description": "Couleur de cotation. Vide = toutes.",
                         "enum": list(COLOR_TO_CODE_FR) + [""], "default": ""},
               "include_sent": {"type": "boolean", "description": "Inclure les blocs déjà envoyés", "default": False}},
              required=["route_type"]),
            t("get_gym_info", "Infos sur une salle : équipement, poids, horaires, notes. À lire avant de construire une séance.",
              {"gym": {"type": "string", "description": "La salle. Vide = toutes.",
                       "enum": self.gyms + [""], "default": ""}}),
            t("update_gym_info", "Enregistrer une info sur une salle donnée par le grimpeur (remplace le champ).",
              {"gym": {"type": "string", "description": "La salle", "enum": self.gyms},
               "field": {"type": "string", "description": "Champ à écrire", "enum": GYM_INFO_FIELDS},
               "content": {"type": "string", "description": "Contenu COMPLET du champ (garde l'existant). Vide = efface."}},
              required=["gym", "field", "content"]),
            t("read_notes", "Mémoire du coach : objectifs de travail, suivi blessures, conseils déjà donnés.",
              {"section": {"type": "string", "description": "Section, ou 'all'",
                           "enum": NOTE_SECTIONS + ["all"], "default": "all"}}),
            t("write_notes", "Mettre à jour une section de la mémoire du coach (remplace le contenu).",
              {"section": {"type": "string", "description": "Section à écrire", "enum": NOTE_SECTIONS},
               "content": {"type": "string", "description": "Nouveau contenu (1-3 lignes, 1500 max). Vide = efface."}},
              required=["section", "content"]),
            t("save_plan", "Enregistrer une séance d'entraînement (ou une séance d'un programme) dans le stockage plans.",
              {"title": {"type": "string", "description": "Titre de la séance (ex: 'Puissance — crimps et jetés')"},
               "blocks": {"type": "array", "description": "Exercices de la série principale (REQUIS)", "items": block},
               "warmup": {"type": "array", "description": "Exercices d'échauffement", "items": block},
               "cooldown": {"type": "array", "description": "Exercices de retour au calme", "items": block},
               "total_duration_min": {"type": "integer", "description": "Durée totale estimée en minutes (0 si inconnue)", "default": 0},
               "program_title": {"type": "string", "description": "Nom du programme si cette séance en fait partie (sinon vide)"},
               "session_index": {"type": "integer", "description": "Numéro de la séance dans le programme (0 sinon)", "default": 0},
               "session_total": {"type": "integer", "description": "Nombre total de séances du programme (0 sinon)", "default": 0}},
              required=["title", "blocks"]),
            t("read_plan", "Plans enregistrés (séances/programmes). Appelle-le AVANT de construire du training pour rester cohérent.", {}),
        ]

    def system_prompt(self) -> str:
        today = date.today()
        date_fr = f"{JOURS_FR[today.weekday()]} {today.day} {MOIS_FR[today.month - 1]} {today.year}"
        parts = [
            f"Tu es le coach escalade personnel de ton grimpeur. Date du jour : {date_fr}.",
            "",
            "Tu disposes d'outils pour accéder à ses données réelles (boulders/ascents Arkose+) et à ta mémoire de coach.",
            "Règles :",
            "- Appelle TOUJOURS l'outil avant de citer un chiffre, un grade ou un bloc. N'invente jamais de données.",
            "- get_profile : niveau, blessures (à respecter STRICTEMENT), objectifs, préférences de ton.",
            "- get_recent_ascents : ce qu'il a envoyé/flashé récemment.",
            "- get_grade_pyramid : sa distribution par cotation.",
            "- get_style_breakdown : répartition par type de prise/mouvement (forces/faiblesses).",
            "- get_boulder : détail d'un bloc précis (son id est dans la conversation).",
            "- find_boulders : trouver des blocs au mur par type de prise/mouvement (crimp → Arquée, pinch → Pince, sloper → Plat). Vise sa couleur de niveau (get_profile) et donne le lien de chaque bloc proposé.",
            "- get_gym_info : équipement/poids/horaires de ses salles. Appelle-le AVANT une séance pour ne proposer que des exercices faisables sur place.",
            "- update_gym_info : quand il te décrit une salle (équipement, poids...), enregistre-le. Le champ est remplacé : relis-le d'abord et réécris-le en entier.",
            "- read_notes / write_notes : ta mémoire (conseils déjà donnés, suivi blessures, focus en cours). 1-3 lignes par section.",
            "- read_plan : les plans déjà enregistrés. Appelle-le AVANT de construire du training pour ne pas répéter ni contredire.",
            "- save_plan : dès que tu définis une séance concrète (ou un programme), enregistre-la (title + blocks requis). Même program_title pour les séances d'un même programme.",
        ]
        profile = self.coach.profile
        if profile and not profile.sboulder_user_id:
            parts.append(
                "- L'ID Arkose+ n'est pas encore renseigné : les outils de stats renverront vide. "
                "Dis-lui brièvement de renseigner son ID dans son profil avant un coaching chiffré."
            )
        parts.append("Réponds en français, de façon concise et actionnable.")
        return "\n".join(parts)
