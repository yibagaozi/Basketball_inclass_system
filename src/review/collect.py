"""Gather what teachers filled in on the review pages, across classes.

data/outputs/review/_summary/
  identity_truth.csv   one row per track piece of a bound card: class, camera, track id,
                       time span, student number, name — ground truth for identity evaluation
  ratings.csv          one row per judged cue (or per judged action without cues)
  summary.json         per action type: judged, type right, not an action, mistaken for…;
                       per checkpoint: judged, appropriate, reasons; "should have cued" answers

Per class it reads bindings.json / ratings.json and also files exported from pages opened from disk
(bindings_<class>.json, …), newest first, skipping ones made on cards / actions of an earlier build.
"""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def _read(p: Path) -> Any:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


KEYS = {"bindings": "cardsKey", "ratings": "actionsKey"}


def pick_doc(d: Path, kind: str) -> dict[str, Any] | None:
    """The newest bindings / ratings document of a class folder that matches its current build."""
    key = (_read(d / "build.json") or {}).get(KEYS[kind])
    cands = []
    for p in d.glob(f"{kind}*.json"):
        doc = None if ".old-" in p.name else _read(p)
        if isinstance(doc, dict) and isinstance(doc.get(kind), list) and (not key or doc.get("key") == key):
            cands.append((str(doc.get("savedAt") or ""), p.name == f"{kind}.json", doc))
    return max(cands, key=lambda c: c[:2])[2] if cands else None


def collect(root: Path) -> dict[str, Any]:
    root = Path(root)
    out = root / "_summary"
    out.mkdir(parents=True, exist_ok=True)
    truth_rows, rating_rows = [], []
    per_type: dict[str, Counter] = defaultdict(Counter)
    confusion: dict[str, Counter] = defaultdict(Counter)
    per_cp: dict[str, Counter] = defaultdict(Counter)
    reasons: dict[str, Counter] = defaultdict(Counter)
    need = Counter()
    mixed: dict[str, Counter] = defaultdict(Counter)  # judged actions by whether the id hopped between people
    classes = []
    for d in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("_")):
        b, r, cards = pick_doc(d, "bindings"), pick_doc(d, "ratings"), _read(d / "cards.json")
        acts = {a["id"]: a for a in (_read(d / "actions.json") or {}).get("actions") or []}
        if not b and not r:
            continue
        les = (b or r or {}).get("lesson") or {}
        row = {"dir": d.name, "date": les.get("date"), "bound": 0, "cards": 0, "rated": 0}
        if b and cards:
            nodes, pieces = cards["nodes"], cards["pieces"]
            for x in b.get("bindings") or []:
                row["cards"] += 1
                if x.get("status") != "bound":
                    continue
                row["bound"] += 1
                for i in (nodes.get(x["cardId"]) or {}).get("pieces") or []:
                    p = pieces[i]
                    truth_rows.append({"class": d.name, "cam": p["cam"], "track_id": p["track_id"],
                                       "t0": round(p["t0"], 2), "t1": round(p["t1"], 2),
                                       "student_no": x["studentNo"], "name": x.get("name") or "",
                                       "card": x["cardId"], "system_sid": p.get("sid") or ""})
        for x in (r or {}).get("ratings") or []:
            row["rated"] += 1
            t, v = x.get("algoType"), x.get("verdict")
            per_type[t]["judged"] += 1
            per_type[t]["type_ok" if v == "ok" else {"none": "not_action", "staff": "not_student"}.get(v, "other_type")] += 1
            if v not in ("ok", "staff", None):
                confusion[t][v] += 1
            if v == "ok" and not x.get("cues") and x.get("needCue"):
                need[f"{t}:{x['needCue']}"] += 1
            people = len((acts.get(x.get("actionId")) or {}).get("tracks") or []) or None
            if people:
                m = mixed["single" if people == 1 else "mixed"]
                m["judged"] += 1
                m["type_ok"] += int(v == "ok")
            base = {"class": d.name, "action": x.get("actionId"), "start_s": x.get("startS"), "algo_type": t,
                    "verdict": v, "need_cue": x.get("needCue") or "", "people_in_action": people or ""}
            if not x.get("cues"):
                rating_rows.append({**base, "checkpoint": "", "kind": "", "value": "", "text": "", "ok": "", "why": ""})
            for c in x.get("cues") or []:
                rating_rows.append({**base, "checkpoint": c.get("checkpoint"), "kind": c.get("kind"),
                                    "value": c.get("value"), "text": c.get("text"),
                                    "ok": "" if c.get("ok") is None else c.get("ok"), "why": "|".join(c.get("why") or [])})
                if c.get("ok") is not None:
                    per_cp[c["checkpoint"]]["judged"] += 1
                    per_cp[c["checkpoint"]]["ok"] += int(c["ok"] == 1)
                    for w in c.get("why") or []:
                        reasons[c["checkpoint"]][w] += 1
        classes.append(row)
    for name, rows in (("identity_truth.csv", truth_rows), ("ratings.csv", rating_rows)):
        with (out / name).open("w", encoding="utf-8-sig", newline="") as f:
            if rows:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    summary = {
        "classes": classes,
        "types": {t: dict(c) for t, c in per_type.items()},
        "confusion": {t: dict(c) for t, c in confusion.items()},
        "checkpoints": {k: {**dict(c), "reasons": dict(reasons[k])} for k, c in per_cp.items()},
        "no_cue_answers": dict(need),
        "identity_in_action": {k: dict(c) for k, c in mixed.items()},  # mixed = id on >1 person during the action
        "truth_pieces": len(truth_rows),
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    return summary
