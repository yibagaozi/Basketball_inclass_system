"""Feedback cues for an action, as the edge rule engine would give them.

Port of the edge (Java) path ``LiveActionListener.emitCues`` →
``RealtimeRuleEngine.evaluate`` on ``checkpoints.yaml``:

- per phase, the angle row inside [phase.start_ms, phase.end_ms] that has at least
  one finite angle and is closest to the phase midpoint (``representativeRow``);
- elbow_angle = shooting_elbow / right_elbow / left_elbow (first present),
  knee_angle = min(right_knee, left_knee), wrist_angle = shooting_wrist / right_wrist /
  left_wrist (``toMeasured``);
- rules matching (action type, phase) case-insensitively, ``*`` = any; a rule is valid
  when enabled, with id + metric + action type + phase and min ≤ max, at least one set;
- skip when the metric is missing or the action confidence < min-confidence;
  below min → cue-low, above max → cue-high, inside → cue-ok (praise) — no text, no cue.

Deliberately NOT ported: the per (student, checkpoint) cooldown and the "student must be
bound" gate. Review judges every action, whoever did it.
"""

from __future__ import annotations

import io
import math
import zipfile
from pathlib import Path
from typing import Any

import yaml

BUNDLED = Path(__file__).resolve().parent / "checkpoints.yaml"
JAR_ENTRY = "BOOT-INF/classes/checkpoints.yaml"


def _num(v: Any) -> float | None:
    if isinstance(v, bool) or v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _rules_section(doc: dict[str, Any]) -> dict[str, Any]:
    node = doc
    for k in ("hoopshake", "edge", "rules"):
        if isinstance(node, dict) and isinstance(node.get(k), dict):
            node = node[k]
    return node if isinstance(node, dict) else {}


def _kebab(d: dict[str, Any]) -> dict[str, Any]:
    """Spring relaxed binding: cue-low / cueLow / cue_low are the same key."""
    out = {}
    for k, v in d.items():
        key = str(k).replace("_", "-")
        key = "".join("-" + c.lower() if c.isupper() else c for c in key)
        out[key] = v
    return out


def load_checkpoints(path: str | Path | None = None) -> dict[str, Any]:
    """Rules from a checkpoints.yaml, an edge jar (BOOT-INF/classes/checkpoints.yaml),
    or the copy bundled here. Returns {source, min_confidence, rules: [valid rules]}."""
    src = Path(path) if path else BUNDLED
    if src.suffix.lower() == ".jar":
        with zipfile.ZipFile(src) as z:
            text = z.read(JAR_ENTRY).decode("utf-8")
    else:
        text = src.read_text(encoding="utf-8")
    sec = _kebab(_rules_section(yaml.safe_load(io.StringIO(text)) or {}))
    rules = []
    for raw in sec.get("checkpoints") or []:
        r = _kebab(raw or {})
        enabled = r.get("enabled", True) is not False
        mn, mx = _num(r.get("min")), _num(r.get("max"))
        ok = (enabled and str(r.get("id") or "").strip() and str(r.get("metric") or "").strip()
              and r.get("action-type") is not None and r.get("phase") is not None
              and (mn is not None or mx is not None) and (mn is None or mx is None or mn <= mx))
        if not ok:
            continue
        rules.append({
            "id": str(r["id"]), "action_type": str(r["action-type"]), "phase": str(r["phase"]),
            "metric": str(r["metric"]), "min": mn, "max": mx,
            "severity": str(r.get("severity") or "MAJOR"), "safety": bool(r.get("safety") or False),
            "label": r.get("checkpoint-label"), "cue_low": r.get("cue-low"), "cue_high": r.get("cue-high"),
            "cue_ok": r.get("cue-ok"), "min_confidence": _num(r.get("min-confidence")),
        })
    mc = _num(sec.get("min-confidence"))
    return {"source": str(src), "min_confidence": 0.35 if mc is None else mc, "rules": rules}


def _matches(pattern: str, value: str | None) -> bool:
    return pattern == "*" or (value is not None and pattern.lower() == str(value).lower())


def rules_for(catalog: dict[str, Any], action_type: str | None, phase: str | None = None) -> list[dict[str, Any]]:
    if action_type is None:
        return []
    return [r for r in catalog["rules"] if _matches(r["action_type"], action_type)
            and (phase is None or _matches(r["phase"], phase))]


def has_rules(catalog: dict[str, Any], action_type: str | None) -> bool:
    """Whether any rule could ever fire for this action type (wildcard-type rules ignored:
    they apply to everything and need metrics live angles do not carry)."""
    return any(r["action_type"] != "*" for r in rules_for(catalog, action_type))


def _has_angle(row: dict[str, Any]) -> bool:
    return any(k != "t_ms" and _num(v) is not None for k, v in (row or {}).items())


def representative_row(angles: list[dict[str, Any]] | None, phase: dict[str, Any]) -> dict[str, Any] | None:
    ps, pe = _num(phase.get("start_ms")), _num(phase.get("end_ms"))
    if ps is None or pe is None or angles is None:
        return None
    mid = (ps + pe) / 2.0
    best, best_d = None, math.inf
    for row in angles:
        t = _num(row.get("t_ms"))
        if t is None or t < ps or t > pe or not _has_angle(row):
            continue
        d = abs(t - mid)
        if d < best_d:  # strict: the first of equally close rows wins, as in Java
            best, best_d = row, d
    return best


def to_measured(row: dict[str, Any]) -> dict[str, float]:
    def first(*keys: str) -> float | None:
        for k in keys:
            v = _num(row.get(k))
            if v is not None:
                return v
        return None

    m: dict[str, float] = {}
    elbow = first("shooting_elbow", "right_elbow", "left_elbow")
    if elbow is not None:
        m["elbow_angle"] = elbow
    rk, lk = _num(row.get("right_knee")), _num(row.get("left_knee"))
    knee = min(rk, lk) if rk is not None and lk is not None else (rk if rk is not None else lk)
    if knee is not None:
        m["knee_angle"] = knee
    wrist = first("shooting_wrist", "right_wrist", "left_wrist")
    if wrist is not None:
        m["wrist_angle"] = wrist
    return m


def evaluate(catalog: dict[str, Any], event: dict[str, Any]) -> dict[str, Any]:
    """Cues for one action event (live ``action_finalized`` shape).

    Returns {cues: [...], phasesWithAngles: n, phases: n}.
    """
    atype = event.get("action_type")
    conf = _num(event.get("confidence"))
    cues: list[dict[str, Any]] = []
    with_angles = 0
    phases = event.get("phases") or []
    for ph in phases:
        name = ph.get("name")
        row = representative_row(event.get("angles"), ph)
        if name is None or row is None:
            continue
        measured = to_measured(row)
        if not measured:
            continue
        with_angles += 1
        for r in rules_for(catalog, atype, name):
            val = measured.get(r["metric"])
            if val is None:
                continue
            min_conf = r["min_confidence"] if r["min_confidence"] is not None else catalog["min_confidence"]
            if conf is not None and conf < min_conf:
                continue
            if r["min"] is not None and val < r["min"]:
                band, text = "low", r["cue_low"]
            elif r["max"] is not None and val > r["max"]:
                band, text = "high", r["cue_high"]
            else:
                band, text = "ok", r["cue_ok"]
            if text is None or not str(text).strip():
                continue
            kind = "safety" if r["safety"] else ("praise" if band == "ok" else "correct")
            cues.append({
                "checkpoint": r["id"], "label": r["label"], "phase": name, "kind": kind, "band": band,
                "text": str(text), "metric": r["metric"], "value": round(val, 1),
                "range": [r["min"], r["max"]], "tMs": _num(row.get("t_ms")),
            })
    return {"cues": cues, "phasesWithAngles": with_angles, "phases": len(phases)}
