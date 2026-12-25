"""Build one class's review folder from a diag run (CPU only).

data/outputs/review/<date>_<short>/
  index.html, data.js       the page (opens from disk or through review.py serve)
  img/                      card images (piece crops)
  clips/A0001.mp4           cam_03 clips of the sampled actions
  cards.json                cards with their pieces (cam, track, time) — for collect
  actions.json              sampled actions: type, phases, cues, clip, actor boxes
  actions_all.jsonl         every replayed action event (live message + replay info)
  build.json                what was built from what, counts, settings
  bindings.json / ratings.json   written by the page through review.py serve (or exported)

A rebuild that changes the cards or the sampled actions (another diag run, other parameters) moves
bindings.json / ratings.json saved for the old ones aside (bindings.old-<time>.json): they carry the
key of the cards / actions they were made on, and the page ignores browser-saved state of another key.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from src.config import DATA

TYPES = {"free_throw": "罚篮", "jump_shot": "跳投", "layup": "上篮", "triple_threat": "突破",
         "pass": "传球", "dribble": "运球", "other": "其他"}
PHASES = {"load": "蓄力", "set": "设定点", "takeoff": "起跳", "release": "出手", "follow_through": "跟随",
          "approach": "起步", "gather": "收球", "finish": "终结", "action": "动作", "recover": "恢复"}
FILE_RE = re.compile(r"^(\d{14})_(cam_0[1-4])(_fixed)?\.mkv$", re.I)
ASSETS = Path(__file__).resolve().parent / "assets"


def _key(obj: Any) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
                        .encode("utf-8")).hexdigest()[:12]


def review_root() -> Path:
    return DATA / "outputs" / "review"


def diag_dir(run: str) -> Path:
    return DATA / "outputs" / "diag" / run


def lesson_info(run_meta: dict[str, Any], run: str) -> dict[str, Any]:
    """Class id / date / start time from the recording names (sessions/<uuid>/<yyyyMMddHHmmss>_cam_0X.mkv)."""
    files = run_meta.get("files") or {}
    path = Path(files.get("cam_03") or next(iter(files.values()), run))
    m = FILE_RE.match(path.name)
    lid = path.parent.name if m else run
    info = {"id": lid, "short": lid[:8], "diag": run, "date": None, "start": None}
    if m:
        ts = datetime.strptime(m.group(1), "%Y%m%d%H%M%S")
        info["date"], info["start"] = ts.strftime("%Y-%m-%d"), ts.strftime("%H:%M")
    return info


def default_name(info: dict[str, Any]) -> str:
    return f"{info['date']}_{info['short']}" if info.get("date") else info["short"]


def find_calib_dir(arg: str | None) -> Path | None:
    """--calib-dir: a folder, 'none', or 'auto' = newest data/calibration/live_* with cameras.json."""
    if arg and arg.lower() == "none":
        return None
    if arg and arg.lower() != "auto":
        p = Path(arg)
        if not p.is_absolute() and not p.exists():
            p = DATA.parent / arg
        return p
    cands = [d for d in (DATA / "calibration").glob("live_*") if (d / "cameras.json").is_file()]
    if not cands:
        return None
    return max(cands, key=lambda d: (d / "cameras.json").stat().st_mtime)


def sample_even(items: list[dict[str, Any]], k: int) -> list[dict[str, Any]]:
    """At most k items spread evenly over the list (it is in time order)."""
    if k <= 0 or len(items) <= k:
        return list(items)
    step = len(items) / float(k)
    return [items[int(i * step + step / 2)] for i in range(k)]


def _norm_box(b: list[float], w: int, h: int) -> list[float]:
    return [round(b[0] / w, 4), round(b[1] / h, 4), round(b[2] / w, 4), round(b[3] / h, 4)]


def gallery_staff(gallery: str | None) -> frozenset[str]:
    """The diagnosis gallery's staff (teacher) ids: ``data/enrollment/<gallery>/staff.json``."""
    if not gallery:
        return frozenset()
    from src.identity.enrollment import read_staff_ids

    try:
        return read_staff_ids(DATA / "enrollment" / str(gallery))
    except ValueError as exc:
        raise SystemExit(f"教师标记文件读不了：{exc}") from exc


def build_actions(ddir: Path, out: Path, info: dict[str, Any], run_meta: dict[str, Any], *,
                  calib_dir: Path | None, offsets: dict[str, float] | None, checkpoints: str | None,
                  per_type: int, pad_s: float, ffmpeg: str | None, force: bool, round_ms: float,
                  log: Callable[[str], None], action_types: Any = None) -> dict[str, Any]:
    from src.review.clips import cut_clips
    from src.review.cues import evaluate, has_rules, load_checkpoints
    from src.action.registry import parse_action_types
    from src.review.replay import actor_track, code_key, main_track, replay_actions, track_boxes, write_events

    poses = ddir / "poses.jsonl.gz"
    if not poses.is_file():
        log(f"没有 {poses}（诊断时要加 --save-poses），跳过动作")
        return {"actions": 0}
    staff = gallery_staff(run_meta.get("gallery"))
    all_path = out / "actions_all.jsonl"
    box_path = out / "boxes_cam03.json"
    rep_path = out / "replay.json"
    st = poses.stat()
    inputs = _key({"poses": str(poses.resolve()), "size": st.st_size, "mtime": int(st.st_mtime),
                   "calib": str(calib_dir) if calib_dir else None, "offsets": offsets, "roundMs": round_ms,
                   "actionTypes": sorted(parse_action_types(action_types) or []) if action_types else None,
                   "staff": sorted(staff), "code": code_key()})
    cached = json.loads(rep_path.read_text(encoding="utf-8")).get("inputs") if rep_path.is_file() else None
    if force or not all_path.is_file() or not box_path.is_file() or cached != inputs:
        log(f"复现动作识别（标定 {calib_dir or '无 → 无角度、无提示'}）…")
        if staff:
            log(f"教师（不做动作识别）：{', '.join(sorted(staff))}")
        res = replay_actions(poses, session_id=info["id"], calib_dir=calib_dir, offsets_ms=offsets,
                             round_ms=round_ms, action_types=action_types, staff_ids=staff, progress=log)
        write_events(all_path, res["events"])
        box_path.write_text(json.dumps({"boxes": res["boxes"]}, separators=(",", ":")), encoding="utf-8")
        rep_path.write_text(json.dumps({**res["settings"], "inputs": inputs}, ensure_ascii=False, indent=1),
                            encoding="utf-8")
        log(f"复现完成：{len(res['events'])} 个动作，学号换人处切开 {res['settings'].get('hops', 0)} 次，"
            f"离开画面处切开 {res['settings'].get('gaps', 0)} 次，"
            f"用时 {res['settings']['seconds']:.0f}s")
    events = [json.loads(line) for line in all_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    boxes = [tuple(b) for b in json.loads(box_path.read_text(encoding="utf-8"))["boxes"]]
    times = [b[0] for b in boxes]
    cat = load_checkpoints(checkpoints)
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in events:
        by_type[e.get("action_type") or "unknown"].append(e)
    chosen = []
    for t in sorted(by_type):
        chosen += sample_even(sorted(by_type[t], key=lambda e: e.get("start_ms") or 0.0), per_type)
    chosen.sort(key=lambda e: e.get("start_ms") or 0.0)
    W, H = (run_meta.get("frame_size") or {}).get("cam_03") or [1920, 1080]
    acts = []
    for i, e in enumerate(chosen, 1):
        aid = f"A{i:04d}"
        s0, s1 = float(e.get("start_ms") or 0.0), float(e.get("end_ms") or e.get("start_ms") or 0.0)
        c0, c1 = max(0.0, s0 / 1000.0 - pad_s), s1 / 1000.0 + pad_s
        ev = evaluate(cat, e)
        # the box follows one person: the track that carried the student id longest during the action
        main, carried = main_track(boxes, e.get("student_id"), s0, s1, times, at_ms=e.get("release_ms"))
        track = (track_boxes(boxes, main, c0 * 1000.0, c1 * 1000.0, times) if main is not None
                 else actor_track(boxes, e.get("student_id"), c0 * 1000.0, c1 * 1000.0, times))
        acts.append({
            "id": aid, "eventId": e.get("action_id"), "type": e.get("action_type"),
            "startS": round(s0 / 1000.0, 2), "endS": round(s1 / 1000.0, 2),
            "releaseS": None if e.get("release_ms") is None else round(e["release_ms"] / 1000.0, 2),
            "conf": e.get("confidence"), "sid": e.get("student_id"),
            "identity": (e.get("identity") or {}).get("confidence"),
            "mainTrack": main,
            "tracks": sorted(carried),  # people (cam_03 tracks) the id was on during the action; >1 = mixed
            "phases": [{"name": p.get("name"), "label": PHASES.get(p.get("name"), p.get("name")),
                        "s": None if p.get("start_ms") is None else round(p["start_ms"] / 1000.0, 2),
                        "e": None if p.get("end_ms") is None else round(p["end_ms"] / 1000.0, 2)}
                       for p in e.get("phases") or []],
            "cues": [{**c, "phaseLabel": PHASES.get(c["phase"], c["phase"])} for c in ev["cues"]],
            "rules": has_rules(cat, e.get("action_type")),
            "anglePhases": ev["phasesWithAngles"],
            "clipWant": [round(c0, 2), round(c1, 2)],
            "box": [[round(b["t"] / 1000.0, 3), *_norm_box(b["bbox"], W, H)] for b in track],
        })
    clips_dir = out / "clips"
    video = (run_meta.get("files") or {}).get("cam_03")
    clip_meta_path = out / "clips.json"
    clip_meta = json.loads(clip_meta_path.read_text(encoding="utf-8")) if clip_meta_path.is_file() and not force else {}

    def reusable(a: dict[str, Any]) -> bool:  # same id can be another action after a rebuild
        cm = clip_meta.get(a["id"]) or {}
        return (cm.get("want") == a["clipWant"] and cm.get("video") == str(video)
                and (clips_dir / f"{a['id']}.mp4").is_file())

    want = [{"id": a["id"], "t0": a["clipWant"][0], "t1": a["clipWant"][1]} for a in acts if not reusable(a)]
    for w in want:
        clip_meta.pop(w["id"], None)
    if want and video and ffmpeg:
        log(f"截取 {len(want)} 个片段（{Path(video).name}，从头顺序读）…")
        cut = cut_clips(video, want, clips_dir, ffmpeg=ffmpeg, progress=log)
        for w in want:
            if w["id"] in cut:
                cut[w["id"]].update(want=[w["t0"], w["t1"]], video=str(video))
        clip_meta.update(cut)
    if want:
        clip_meta_path.write_text(json.dumps(clip_meta, ensure_ascii=False), encoding="utf-8")
    elif want and not ffmpeg:
        log("找不到 ffmpeg（--ffmpeg 指定路径），先不截片段；页面上这些动作没有视频")
    elif want:
        log("run.json 里没有 cam_03 录像路径，不截片段")
    for a in acts:
        cm = clip_meta.get(a["id"])
        if cm and cm.get("ok", True) and (clips_dir / cm["file"]).is_file():
            a["clip"] = f"clips/{cm['file']}"
            a["clipT0"] = round(float(cm["t0"]), 3)
            a["clipDur"] = round(float(cm.get("frames", 0)) / float(cm.get("fps") or 15.0), 3)
        else:
            a["clip"], a["clipT0"], a["clipDur"] = None, a["clipWant"][0], a["clipWant"][1] - a["clipWant"][0]
    doc = {"lesson": info, "checkpoints": cat["source"], "calibDir": str(calib_dir) if calib_dir else None,
           "counts": dict(Counter(e.get("action_type") or "unknown" for e in events)),
           "perType": per_type, "actions": acts}
    (out / "actions.json").write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    rep = json.loads(rep_path.read_text(encoding="utf-8")) if rep_path.is_file() else {}
    return {"actions": len(acts), "events": len(events), "counts": doc["counts"],
            "actionTypes": rep.get("action_types"), "hops": rep.get("hops"), "staff": rep.get("staff_ids"),
            "withClip": sum(1 for a in acts if a["clip"]), "withCues": sum(1 for a in acts if a["cues"])}


def build_cards_dir(ddir: Path, out: Path, run_meta: dict[str, Any], *, thr: float, min_card_s: float,
                    link_thr: float | None = 0.5,
                    log: Callable[[str], None]) -> dict[str, Any]:
    from src.review.cards import build_cards
    from src.review.store import load_pieces

    if not (ddir / "pieces.npz").is_file():
        log(f"没有 {ddir / 'pieces.npz'}（诊断时要加 --save-pieces），跳过人物卡片")
        return {"cards": 0}
    pieces = load_pieces(ddir)
    frame_s = float(run_meta.get("stride") or 1) / float(run_meta.get("fps") or 15.0)
    res = build_cards(pieces, frame_s=frame_s, thr=thr, min_card_s=min_card_s, link_thr=link_thr)
    img = out / "img"
    img.mkdir(parents=True, exist_ok=True)
    used = set()
    for n in res["nodes"].values():
        used.add(n["img"])
        used.update(t["img"] for t in n["thumbs"])
    for old in img.iterdir():  # names repeat across diag runs (cam_track_index): copy afresh
        if old.is_file() and old.name not in used:
            old.unlink()
    for name in used:
        shutil.copy2(ddir / "pieces" / name, img / name)
    piece_rows = [{k: p[k] for k in ("cam", "track_id", "t0", "t1", "n", "sid")} for p in pieces]
    (out / "cards.json").write_text(json.dumps({"stats": res["stats"], "cards": res["cards"], "nodes": res["nodes"],
                                                "pieces": piece_rows, "frameS": frame_s},
                                               ensure_ascii=False), encoding="utf-8")
    st = res["stats"]
    share = st["cardPersonCamS"] / st["personCamS"] if st["personCamS"] else 0.0
    log(f"人物卡片：{st['cards']} 张（{st['usedPieces']}/{st['pieces']} 段参与聚类，卡片覆盖出场 {share:.0%}）")
    return {"cards": st["cards"], "coverage": round(share, 3)}


def _load(p: Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def page_keys(out: Path) -> dict[str, str]:
    """Identify what bindings / ratings refer to: the cards' pieces, the sampled actions."""
    cards, acts = _load(out / "cards.json") or {}, _load(out / "actions.json") or {}
    return {"cardsKey": _key({"pieces": cards.get("pieces"),
                              "nodes": {k: n.get("pieces") for k, n in (cards.get("nodes") or {}).items()}}),
            "actionsKey": _key([(a.get("id"), a.get("eventId"), a.get("startS"), a.get("type"))
                                for a in acts.get("actions") or []])}


def retire_stale(out: Path, keys: dict[str, str], log: Callable[[str], None] = print) -> list[str]:
    """Move bindings.json / ratings.json made on other cards / actions aside (never delete)."""
    moved = []
    stamp = time.strftime("%Y%m%d-%H%M%S")
    for kind, key in (("bindings", keys["cardsKey"]), ("ratings", keys["actionsKey"])):
        p = out / f"{kind}.json"
        doc = _load(p) if p.is_file() else None
        if p.is_file() and (not isinstance(doc, dict) or doc.get("key") != key):
            dst = out / f"{kind}.old-{stamp}.json"
            p.replace(dst)
            moved.append(dst.name)
            what = "人物卡片" if kind == "bindings" else "抽到的动作"
            log(f"注意：{what}和上次生成时不同，原来的 {p.name} 已改名为 {dst.name}（不会再显示在页面上）")
    return moved


def write_page(out: Path, info: dict[str, Any], keys: dict[str, str] | None = None) -> None:
    cards, acts = _load(out / "cards.json"), _load(out / "actions.json")
    nodes = {}
    for nid, n in ((cards or {}).get("nodes") or {}).items():
        nodes[nid] = {k: n[k] for k in ("id", "durS", "firstS", "camS", "imgCam", "imgT", "kids")}
        nodes[nid]["img"] = f"img/{n['img']}"
        nodes[nid]["thumbs"] = [{**t, "img": f"img/{t['img']}"} for t in n["thumbs"]]
    actions = []
    for a in (acts or {}).get("actions") or []:
        actions.append({k: a.get(k) for k in ("id", "type", "startS", "endS", "releaseS", "phases", "cues", "rules",
                                              "anglePhases", "clip", "clipT0", "clipDur", "box", "sid")})
    data = {"v": 1, "lesson": info, "types": TYPES, "cards": (cards or {}).get("cards") or [], "nodes": nodes,
            "actions": actions, "built": time.strftime("%Y-%m-%d %H:%M"), **(keys or page_keys(out))}
    (out / "data.js").write_text("window.REVIEW = " + json.dumps(data, ensure_ascii=False, separators=(",", ":"))
                                 + ";\n", encoding="utf-8")
    shutil.copy2(ASSETS / "review.html", out / "index.html")
    write_root_index(out.parent)


def write_root_index(root: Path) -> None:
    """data/outputs/review/index.html: one link per class."""
    rows = []
    for d in sorted(p for p in root.iterdir() if p.is_dir() and (p / "build.json").is_file()):
        b = json.loads((d / "build.json").read_text(encoding="utf-8"))
        les = b.get("lesson") or {}
        rows.append({"dir": d.name, "date": les.get("date"), "start": les.get("start"), "short": les.get("short"),
                     "cards": (b.get("result") or {}).get("cards", 0),
                     "actions": (b.get("result") or {}).get("actions", 0)})
    data = json.dumps(rows, ensure_ascii=False)
    html = (ASSETS / "home.html").read_text(encoding="utf-8").replace("/*LESSONS*/[]", data)
    (root / "index.html").write_text(html, encoding="utf-8")
    if not (root / "roster.js").is_file():  # the pages load ../roster.js; keep it present
        (root / "roster.js").write_text("window.REVIEW_ROSTER = null;\n", encoding="utf-8")


def build(run: str, *, name: str | None = None, calib: str | None = "auto", sync_json: str | None = None,
          checkpoints: str | None = None, per_type: int = 40, pad_s: float = 1.5, card_thr: float = 0.7,
          min_card_s: float = 15.0, link_thr: float | None = 0.5, ffmpeg: str | None = None,
          force: bool = False, round_ms: float = 600.0, action_types: Any = None,
          skip_actions: bool = False, skip_cards: bool = False, log: Callable[[str], None] = print) -> Path:
    from src.review.clips import find_ffmpeg

    ddir = diag_dir(run)
    meta_p = ddir / "run.json"
    if not meta_p.is_file():
        raise SystemExit(f"找不到 {meta_p}：诊断还没跑完（diag_identity.py --name {run}）")
    run_meta = json.loads(meta_p.read_text(encoding="utf-8"))
    info = lesson_info(run_meta, run)
    out = review_root() / (name or default_name(info))
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    result: dict[str, Any] = {}
    offsets = None
    if sync_json:
        from src.streaming.live_engine import load_offsets_file

        offsets = load_offsets_file(Path(sync_json))
    calib_dir = find_calib_dir(calib)
    if calib_dir is not None and not (calib_dir / "cameras.json").is_file() and not list(calib_dir.glob("cam_*.json")):
        log(f"注意：{calib_dir} 里没有 cameras.json / cam_*.json，角度会是空的")
    ff = find_ffmpeg(ffmpeg)
    if not skip_cards:
        result.update(build_cards_dir(ddir, out, run_meta, thr=card_thr, min_card_s=min_card_s,
                                      link_thr=link_thr, log=log))
    if not skip_actions:
        result.update(build_actions(ddir, out, info, run_meta, calib_dir=calib_dir, offsets=offsets,
                                    checkpoints=checkpoints, per_type=per_type, pad_s=pad_s, ffmpeg=ff,
                                    force=force, round_ms=round_ms, log=log, action_types=action_types))
    keys = page_keys(out)
    moved = retire_stale(out, keys, log)
    (out / "build.json").write_text(json.dumps({
        "lesson": info, "diag": run, "builtAt": time.strftime("%Y-%m-%d %H:%M:%S"), **keys, "retired": moved,
        "seconds": round(time.time() - t0, 1), "calibDir": str(calib_dir) if calib_dir else None,
        "syncJson": sync_json, "ffmpeg": ff, "params": {"perType": per_type, "padS": pad_s, "cardThr": card_thr,
                                                         "minCardS": min_card_s, "linkThr": link_thr,
                                                         "roundMs": round_ms, "actionTypes": action_types},
        "result": result}, ensure_ascii=False, indent=1), encoding="utf-8")
    write_page(out, info, keys)
    log(f"完成 → {out / 'index.html'}（{time.time() - t0:.0f}s）")
    return out
