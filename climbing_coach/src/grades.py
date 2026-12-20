"""
grades.py
---------
Arkose/sboulder vocabulary: route types, grade colours, and the helpers
that turn raw codes into labels (and back). Pure data and functions —
no DB, no network.
"""

from dataclasses import dataclass, field
from typing import Optional

# Route type definitions, sourced directly from _gyms.info → routeTypes payload.
# Structure per entry: id -> (label_fr, label_en, parent_id | None, children_ids)
#
# The raw API payload format is:
#   [id, [label, visible, usedForHand, usedForFoot, usedForPhysical, '', parent_id_or_False, [children...]?]]
#
# Categories (no parent): 30 (hand grips), 32 (foot grips), 41 (physical)
# Standalone (no parent, no children): 1, 31, 4, 39, 42

@dataclass(frozen=True)
class RouteTypeInfo:
    id: int
    label_fr: str
    label_en: str
    parent_id: Optional[int]        # None = top-level category or standalone
    children_ids: list[int] = field(default_factory=list)

    @property
    def is_category(self) -> bool:
        return bool(self.children_ids)


ROUTE_TYPE_DEFINITIONS: list[RouteTypeInfo] = [
    # ---- Hand grip category ----
    RouteTypeInfo(30, "Tenue de prise de main",          "Hand grip (category)",          None,  [28, 13, 11, 18, 34]),
    RouteTypeInfo(28, "Arquée/Semi-arquée/Tendu",        "Crimp/Half-crimp/Open hand",    30,    []),
    RouteTypeInfo(13, "Pince",                           "Pinch",                         30,    []),
    RouteTypeInfo(11, "Plat sans pouce",                 "Flat hold, no thumb",           30,    []),
    RouteTypeInfo(18, "Angle de volume",                 "Volume edge",                   30,    []),
    RouteTypeInfo(34, "Mono/Bidoigt/Coincement/Pommeau", "Mono/Two-finger/Jam/Pommel",    30,    []),
    # ---- Foot grip category ----
    RouteTypeInfo(32, "Tenue de prise de pied",          "Foot grip (category)",          None,  [40, 35, 36]),
    RouteTypeInfo(40, "Petit pied",                      "Small foothold",                32,    []),
    RouteTypeInfo(35, "Adhérence",                       "Friction/Smearing",             32,    []),
    RouteTypeInfo(36, "Crochet talon/pointe",            "Heel/Toe hook",                 32,    []),
    # ---- Physical category ----
    RouteTypeInfo(41, "Physique",                        "Physical (category)",           None,  [2, 37, 38]),
    RouteTypeInfo(2,  "Haut du corps",                   "Upper body",                    41,    []),
    RouteTypeInfo(37, "Bas du corps",                    "Lower body",                    41,    []),
    RouteTypeInfo(38, "Gainage",                         "Core",                          41,    []),
    # ---- Standalone types (no parent category) ----
    RouteTypeInfo(1,  "Placement/Sensation",             "Body positioning/feel",         None,  []),
    RouteTypeInfo(31, "Souplesse",                       "Flexibility",                   None,  []),
    RouteTypeInfo(4,  "Complexe/À méthode",              "Complex/Beta-intensive",        None,  []),
    RouteTypeInfo(39, "Engagement/Prise de décision",    "Commitment/Decision-making",    None,  []),
    RouteTypeInfo(42, "Coordination/Synchronisation",    "Coordination/Synchronization",  None,  []),
]

# Fast lookup by ID
ROUTE_TYPES_BY_ID: dict[int, RouteTypeInfo] = {rt.id: rt for rt in ROUTE_TYPE_DEFINITIONS}

# Convenience: flat label dicts (used for quick display / LLM prompts)
ROUTE_TYPES_FR: dict[int, str] = {rt.id: rt.label_fr for rt in ROUTE_TYPE_DEFINITIONS}
ROUTE_TYPES_EN: dict[int, str] = {rt.id: rt.label_en for rt in ROUTE_TYPE_DEFINITIONS}

# IDs that are leaf types (not categories themselves) — these are the ones
# worth aggregating for coaching analysis
ROUTE_TYPE_LEAF_IDS: set[int] = {
    rt.id for rt in ROUTE_TYPE_DEFINITIONS if not rt.is_category
}


def decode_route_types(ids: list[int], lang: str = "en") -> list[str]:
    """Return human-readable labels for a list of route type IDs."""
    lookup = ROUTE_TYPES_FR if lang == "fr" else ROUTE_TYPES_EN
    return [lookup.get(i, f"Unknown({i})") for i in ids]


def route_type_category(type_id: int) -> Optional["RouteTypeInfo"]:
    """Return the parent category for a leaf type ID, or None if already a category."""
    rt = ROUTE_TYPES_BY_ID.get(type_id)
    if rt is None or rt.parent_id is None:
        return None
    return ROUTE_TYPES_BY_ID.get(rt.parent_id)

def sboulder_url(gym: str, boulder_id: str) -> str:
    slug = gym.split("/")[-1]  # "arkose/montmartre" -> "montmartre"
    return f"https://plus.arkose.com/{slug}?b={boulder_id}"

@dataclass(frozen=True)
class GradeInfo:
    color_code: int      # holds_color value (3-8)
    color_fr: str
    color_en: str

GRADE_COLORS: dict[int, GradeInfo] = {
    3: GradeInfo(3, "jaune", "yellow"),
    4: GradeInfo(4, "vert", "green"),
    5: GradeInfo(5, "bleu", "blue"),
    6: GradeInfo(6, "rouge", "red"),
    7: GradeInfo(7, "noir", "black"),
    8: GradeInfo(8, "violet", "purple"),
}

def decode_grade(holds_color: int, grade: str, lang: str = "fr") -> str:
    """
    Turn (holds_color, grade) into a human-readable label,
    e.g. (7, '3') -> 'noir 3 barres' or 'black 3 bars'.
    """
    info = GRADE_COLORS.get(holds_color)
    if not info:
        return f"couleur inconnue ({holds_color}) {grade}"
    color = info.color_fr if lang == "fr" else info.color_en
    unit = "barre" if lang == "fr" and grade == "1" else ("barres" if lang == "fr" else ("bar" if grade == "1" else "bars"))
    return f"{color} {grade} {unit}"

COLOR_TO_CODE_FR = {info.color_fr: code for code, info in GRADE_COLORS.items()}

def encode_grade_level(label: str) -> Optional[tuple[int, int]]:
    """
    Parse a label like 'rouge 4 barres' back into (holds_color, grade).
    Returns None if unparseable (e.g. vague labels like 'rouge ou noir').
    """
    parts = label.strip().lower().split()
    if len(parts) < 2:
        return None
    color = parts[0]
    try:
        grade = int(parts[1])
    except ValueError:
        return None
    code = COLOR_TO_CODE_FR.get(color)
    if code is None:
        return None
    return (code, grade)
