"""scripts/label_tracks.py: grouping with cannot-link, diag-identical frame timing, labels → accuracy."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

import src.config as config
import src.identity.embedders as embedders
from src.identity.embedders import BodyEmbedder

ROOT = Path(__file__).resolve().parents[1]
COLORS = {"red": (40, 40, 220), "blue": (220, 60, 40)}


def _load(name="label_tracks"):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _rec(cam, t, tid, bbox, sid=None, conf=None):
    return {"cam": cam, "t": t, "track_id": tid, "bbox": bbox, "student_id": sid, "confidence": conf,
            "candidates": []}


def test_group_tracklets_merges_by_appearance_but_not_simultaneous_tracks():
    m = _load()
    recs = []
    for tid, (cam, t0) in enumerate([("cam_01", 0), ("cam_01", 10), ("cam_02", 0), ("cam_01", 0.5)], start=1):
        recs += [_rec(cam, t0 + i, tid, [0, 0, 10, 20]) for i in range(3)]
    tl = m.tracklets_from(recs)
    a, b = np.zeros(8), np.zeros(8)
    a[0], b[1] = 1, 1
    feats = {"cam_01#1": a, "cam_01#2": a, "cam_02#3": a, "cam_01#4": a.copy(), }
    feats["cam_01#4"] = a  # same look as #1 but on screen at the same time → must stay apart
    g = m.group_tracklets(sorted(tl), feats, tl, 0.7)
    assert g["cam_01#2"] == g["cam_02#3"]
    assert g["cam_01#1"] != g["cam_01#4"]
    feats["cam_01#2"] = b
    g = m.group_tracklets(sorted(tl), feats, tl, 0.7)
    assert g["cam_01#2"] not in {g["cam_01#1"], g["cam_01#4"]}


def _video(path: Path, n: int = 30, fps: float = 10.0) -> None:
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (320, 240))
    for i in range(n):
        img = np.full((240, 320, 3), 90, np.uint8)
        cv2.rectangle(img, (20, 40), (80, 200), COLORS["red"], -1)
        cv2.rectangle(img, (200, 40), (260, 200), COLORS["blue"], -1)
        cv2.putText(img, str(i), (140, 120), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        w.write(img)
    w.release()


class _ColorBody(BodyEmbedder):
    def embed(self, image_bgr, bbox):
        x1, y1, x2, y2 = [int(v) for v in bbox]
        m = image_bgr[y1:y2, x1:x2].reshape(-1, 3).mean(axis=0)
        v = np.zeros(512, np.float32)
        v[:3] = m
        return v / (np.linalg.norm(v) + 1e-8)


RED, BLUE = [20, 40, 80, 200], [200, 40, 260, 200]


def _diag_run(tmp_path: Path, start: float, fps: float = 10.0) -> Path:
    """Records shaped like diag_identity output: t = start + k/fps, red split into two tracks."""
    run = tmp_path / "outputs" / "diag" / "r1"
    run.mkdir(parents=True)
    rows = []
    for k in range(20):
        t = round(start + k / fps, 2)
        rows.append(_rec("cam_01", t, 1 if k < 10 else 3, RED, "stu_A" if k < 15 else "stu_B", "medium"))
        rows.append(_rec("cam_01", t, 2, BLUE, "stu_A" if k < 4 else "stu_B", "sticky"))
    (run / "tracks.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return run


def test_prepare_groups_label_and_eval(tmp_path, monkeypatch):
    m = _load()
    monkeypatch.setattr(config, "DATA", tmp_path)
    monkeypatch.setattr(m, "DATA", tmp_path)
    monkeypatch.setattr(embedders, "create_body_embedder", lambda: _ColorBody())
    video = tmp_path / "c1.avi"
    _video(video)
    run = _diag_run(tmp_path, start=0.5)
    ns = argparse.Namespace(run="r1", cam_01=str(video), cam_02=None, cam_03=None, start="0.5", stride=1,
                            thr=0.9, gallery=None, force=False)
    m.cmd_prepare(ns)
    out = tmp_path / "outputs" / "label" / "r1"
    with (out / "groups.csv").open(encoding="utf-8-sig") as f:
        groups = list(csv.DictReader(f))
    with (out / "tracks.csv").open(encoding="utf-8-sig") as f:
        tracks = {r["track"]: r for r in csv.DictReader(f)}
    # the two red tracks (1 and 3, one after the other) form one group, blue its own
    assert len(groups) == 2
    assert tracks["cam_01#1"]["group"] == tracks["cam_01#3"]["group"] != tracks["cam_01#2"]["group"]
    assert (out / "groups" / f"{tracks['cam_01#1']['group']}.jpg").is_file()
    assert len(list((out / "crops").glob("*.jpg"))) == 6 + 6 + 6
    z = np.load(out / "features.npz")
    assert z["s_feats"].shape == (18, 512) and set(z["s_keys"]) == {"cam_01#1", "cam_01#2", "cam_01#3"}
    assert float(z["s_h"][0]) == 160.0

    red_g = tracks["cam_01#1"]["group"]
    for g in groups:
        g["truth"] = "stu_A" if g["group"] == red_g else "stu_B"
    with (out / "groups.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(groups[0]))
        w.writeheader()
        w.writerows(groups)

    with pytest.raises(SystemExit):  # labels present → prepare/regroup refuse without --force
        m.cmd_regroup(argparse.Namespace(run="r1", thr=0.5, force=False))

    r = m.evaluate(m.load_truth(out), m.load_records(run / "tracks.jsonl"))
    # red: 15/20 correct (stu_A), blue: 16/20 correct (stu_B)
    assert r["counts"]["student"] == 40 and r["counts"]["correct"] == 31 and r["counts"]["wrong"] == 9
    assert r["accuracy"] == pytest.approx(31 / 40)
    assert r["recall_by_student"] == {"stu_A": 0.75, "stu_B": 0.8}
    assert r["purity_by_sid"]["stu_A"] == pytest.approx(15 / 19)
    assert r["switches"] == 2  # track 3 A→B, track 2 A→B
    text = m.eval_report(out, [run / "tracks.jsonl"])
    assert "| **正确率**（正确 / 学生帧） | 78% |" in text


def test_extract_uses_diag_frame_timing(tmp_path):
    m = _load()
    video = tmp_path / "c1.avi"
    _video(video, n=30)
    start = 1.0
    tl = m.tracklets_from([_rec("cam_01", round(start + k / 10.0, 2), 1, [130, 80, 200, 140]) for k in range(10)])

    class Probe(BodyEmbedder):
        def embed(self, image_bgr, bbox):
            return np.ones(4, np.float32)

    feats, crops = m.extract(tl, {"cam_01": str(video)}, start, 1, Probe())
    ts = [t for t, _ in crops["cam_01#1"]]
    assert ts == [round(start + k / 10.0, 2) for k in (0, 2, 4, 5, 7, 9)]
    assert set(feats) == {"cam_01#1"}


def test_evaluate_none_mixed_override_and_iou(tmp_path):
    m = _load()
    out = tmp_path
    (out / "tracklets.json").write_text(json.dumps({"tracklets": {
        "cam_01#1": [[0.0, [0, 0, 10, 20]], [0.1, [0, 0, 10, 20]]],
        "cam_01#2": [[0.0, [50, 0, 60, 20]]],
        "cam_01#3": [[0.0, [100, 0, 110, 20]]],
    }}), encoding="utf-8")
    (out / "groups.csv").write_text("group,truth\ng_000,mixed\ng_001,none\n", encoding="utf-8-sig")
    (out / "tracks.csv").write_text(
        "track,group,truth\ncam_01#1,g_000,stu_A\ncam_01#2,g_001,\ncam_01#3,g_000,\n", encoding="utf-8-sig")
    truth = m.load_truth(out)
    assert sorted(lab for v in truth.values() for _, lab in v) == ["none", "stu_A", "stu_A"]
    recs = [_rec("cam_01", 0.0, 7, [1, 1, 10, 20], "stu_A", "high"),
            _rec("cam_01", 0.0, 8, [50, 0, 60, 20], "stu_C", "medium"),
            _rec("cam_01", 0.1, 7, [30, 0, 40, 20], "stu_A", "high")]  # no overlap → detection miss
    r = m.evaluate(truth, recs)
    assert r["counts"]["correct"] == 1 and r["counts"]["missed_detection"] == 1
    assert r["nonstudent_assigned_rate"] == 1.0 and r["absorbed"]["stu_C"] == {"none": 1}


def test_green_box_ignores_green_clothes(tmp_path):
    v = _load("verify_day_enroll")
    img = np.full((360, 640, 3), 90, np.uint8)
    cv2.rectangle(img, (40, 100), (120, 250), (0, 255, 0), -1)  # green shirt (filled)
    cv2.putText(img, "stu_09", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)
    assert v._green_box(img) is None
    cv2.rectangle(img, (400, 60), (480, 330), (0, 255, 0), 3)
    x1, y1, x2, y2 = v._green_box(img)
    assert abs(x1 - 399) <= 2 and abs(y2 - 331) <= 2


def _reference_grouping(keys, feats, tl, thr):
    """The original O(n^3) greedy average linkage, kept as the reference for the fast version."""
    keys = [k for k in keys if k in feats]
    n = len(keys)
    X = np.stack([feats[k] for k in keys])
    S = X @ X.T
    cannot = np.zeros((n, n), bool)
    for i in range(n):
        for j in range(i + 1, n):
            a, b = tl[keys[i]], tl[keys[j]]
            if a["cam"] == b["cam"] and min(a["t1"], b["t1"]) - max(a["t0"], b["t0"]) > 0.3:
                cannot[i, j] = cannot[j, i] = True
    size, alive, members = np.ones(n), np.ones(n, bool), {i: [i] for i in range(n)}
    np.fill_diagonal(S, -np.inf)
    while True:
        M = np.where(cannot | ~alive[None, :] | ~alive[:, None], -np.inf, S)
        i, j = np.unravel_index(int(np.argmax(M)), M.shape)
        if not np.isfinite(M[i, j]) or M[i, j] < thr:
            break
        S[i, :] = (size[i] * S[i, :] + size[j] * S[j, :]) / (size[i] + size[j])
        S[:, i] = S[i, :]
        S[i, i] = -np.inf
        cannot[i, :] |= cannot[j, :]
        cannot[:, i] = cannot[i, :]
        size[i] += size[j]
        alive[j] = False
        members[i] += members.pop(j)
    order = sorted(members.values(), key=lambda m: -sum(len(tl[keys[x]]["obs"]) for x in m))
    return {keys[x]: g for g, m in enumerate(order) for x in m}


def test_fast_grouping_matches_reference_at_every_threshold():
    m = _load()
    rng = np.random.default_rng(0)
    thrs = [0.60, 0.65, 0.70, 0.72, 0.75, 0.80, 0.85]
    for trial in range(25):
        n = int(rng.integers(2, 120))
        C = rng.normal(size=(max(2, n // 6), 16))
        X = C[rng.integers(0, len(C), n)] + rng.normal(scale=rng.uniform(0.3, 1.5), size=(n, 16))
        X = (X / np.linalg.norm(X, axis=1, keepdims=True)).astype(np.float32)
        if trial % 5 == 0:
            X[1] = X[0]  # exact ties
        keys = [f"cam_0{1 + i % 3}#{i}" for i in range(n)]
        tl = {}
        for k in keys:
            a = float(rng.uniform(0, 100))
            tl[k] = {"cam": k[:6], "t0": a, "t1": a + float(rng.uniform(0, 15)),
                     "obs": [(a, None)] * int(rng.integers(1, 30))}
        feats = dict(zip(keys, X))
        multi = m.group_tracklets_multi(sorted(keys), feats, tl, thrs)
        for thr in thrs:
            assert multi[thr] == _reference_grouping(sorted(keys), feats, tl, thr), (trial, thr)
