"""Action-type registry — allowed labels only.

Canonical set (v2 production):
  pass | triple_threat | free_throw | layup | jump_shot

- ``triple_threat`` covers 三威胁 + 突破 (no separate dribble label);
  requires crouch evidence (person bbox aspect h/w drop / lowered CoG)
- shooting family: free_throw | jump_shot | layup
  (jump_shot ≈ free_throw form + vertical jump; layup = run-up toward hoop)
"""

from __future__ import annotations

from typing import Any

# Labels the system may emit after auto-classification
KNOWN_ACTION_TYPES = (
    "free_throw",
    "jump_shot",
    "layup",
    "triple_threat",
    "pass",
    "unknown",
)

# Shooting family: release peak + required cam_04 ball-above-hoop gate / make-miss
SHOOTING_ACTION_TYPES = frozenset({"free_throw", "jump_shot", "layup"})

# cam_04 ball/hoop is **required** to gate shooting events (ball above hoop)
# and for make/miss. It must NEVER be used to decide free_throw vs jump_shot vs layup.
USES_RIM_CAMERA_AUX = SHOOTING_ACTION_TYPES

# Pose-only family: pass needs cam_01–03 ball; triple_threat is pose-first (ball aux)
POSE_ONLY_ACTION_TYPES = frozenset({"triple_threat", "pass"})


def is_shooting_action(action_type: str | None) -> bool:
    return (action_type or "") in SHOOTING_ACTION_TYPES


def uses_rim_aux(action_type: str | None) -> bool:
    return (action_type or "") in USES_RIM_CAMERA_AUX


# Names a lesson may use for its drill (edge LessonContext.actionTypes, CLI --action-types):
# canonical ids, the page / vocabulary labels, and "shot" for the planted shooting pair.
_TYPE_ALIASES: dict[str, tuple[str, ...]] = {
    "free_throw": ("free_throw",), "罚篮": ("free_throw",), "罚球": ("free_throw",),
    "jump_shot": ("jump_shot",), "跳投": ("jump_shot",),
    "layup": ("layup",), "上篮": ("layup",),
    "triple_threat": ("triple_threat",), "突破": ("triple_threat",), "三威胁": ("triple_threat",),
    "pass": ("pass",), "传球": ("pass",),
    "shot": ("free_throw", "jump_shot"), "shooting": ("free_throw", "jump_shot"), "投篮": ("free_throw", "jump_shot"),
}


def parse_action_types(spec: Any) -> frozenset[str] | None:
    """The action types a class practises, or None for "all" (no filter).

    ``spec``: None / "" / "all" / [] → None; else a comma list or a list of ids or
    labels (``free_throw,jump_shot``, ``投篮``, ``["shot", "layup"]``). Unknown names
    raise ValueError so a typo does not silently turn detection off.
    """
    if spec is None:
        return None
    items = spec.replace("，", ",").split(",") if isinstance(spec, str) else list(spec)
    words = [str(x).strip() for x in items if str(x).strip()]
    if not words or [w.lower() for w in words] == ["all"]:
        return None
    out: set[str] = set()
    bad = []
    for w in words:
        hit = _TYPE_ALIASES.get(w) or _TYPE_ALIASES.get(w.lower())
        if hit:
            out.update(hit)
        else:
            bad.append(w)
    if bad:
        raise ValueError(f"unknown action type(s): {', '.join(bad)} "
                         f"(use {', '.join(sorted(SHOOTING_ACTION_TYPES | POSE_ONLY_ACTION_TYPES))} or shot)")
    return frozenset(out)


def fit_action_type(action_type: str, allowed: frozenset[str] | None) -> str | None:
    """The type to report under a class's allowed set, or None to drop the action.

    free_throw and jump_shot differ only by whether a hop was seen, so when only one
    of them is allowed the other is reported as it; any other type outside the set
    (a layup or a breakthrough in a set-shot class) is dropped.
    """
    if allowed is None or action_type in allowed:
        return action_type
    pair = {"free_throw": "jump_shot", "jump_shot": "free_throw"}
    other = pair.get(action_type)
    if other is not None and other in allowed:
        return other
    return None


def normalize_action_type(action_type: str | None) -> str:
    """Map legacy / internal labels onto the canonical five (+ unknown)."""
    t = (action_type or "").strip()
    if t in {"free_throw", "jump_shot", "layup", "triple_threat", "pass"}:
        return t
    if t in {"dribble", "drive", "breakthrough"}:
        return "triple_threat"
    if t in {"shot", "jumper"}:
        return "jump_shot"
    return "unknown"
