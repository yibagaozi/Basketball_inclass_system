"""scripts/reid_eval.py: ReID verification / retrieval / clustering metrics and identity-stability IDF1."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

import src.config as config

ROOT = Path(__file__).resolve().parents[1]
RNG = np.random.default_rng(3)


def _load():
    spec = importlib.util.spec_from_file_location("reid_eval", ROOT / "scripts" / "reid_eval.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _unit(v):
    return v / np.linalg.norm(v)


def _write_run(out: Path, tracks: dict[str, tuple[str, np.ndarray, float, float]]):
    """tracks: key → (label, feature, t0, t1)."""
    out.mkdir(parents=True, exist_ok=True)
    keys = list(tracks)
    s_keys, s_t, s_h, s_f = [], [], [], []
    for k, (_lab, f, t0, t1) in tracks.items():
        for i, t in enumerate(np.linspace(t0, t1, 3)):
            s_keys.append(k)
            s_t.append(t)
            s_h.append(150.0 if i == 0 else 320.0)
            s_f.append(_unit(f + 0.05 * RNG.standard_normal(f.shape)))
    np.savez(out / "features.npz", keys=np.array(keys), feats=np.stack([_unit(tracks[k][1]) for k in keys]),
             s_keys=np.array(s_keys), s_t=np.array(s_t), s_h=np.array(s_h), s_feats=np.stack(s_f))
    doc = {"tracklets": {k: [[round(t, 2), [0, 0, 10, 20]] for t in np.arange(t0, t1 + 0.01, 1.0)]
                         for k, (_l, _f, t0, t1) in tracks.items()}}
    (out / "tracklets.json").write_text(json.dumps(doc), encoding="utf-8")
    (out / "groups.csv").write_text("group,truth\n", encoding="utf-8-sig")
    rows = "".join(f"{k},,{lab}\n" for k, (lab, *_r) in tracks.items())
    (out / "tracks.csv").write_text("track,group,truth\n" + rows, encoding="utf-8-sig")


def test_auc_and_verification():
    m = _load()
    assert m.auc(np.array([0.9, 0.8]), np.array([0.1, 0.2])) == 1.0
    assert m.auc(np.array([0.5]), np.array([0.5])) == 0.5
    v = m.verification(np.array([0.9, 0.8, 0.7, 0.4]), np.array([0.1, 0.3, 0.5, 0.6]))
    assert v["auc"] == pytest.approx(14 / 16)
    assert v["tar_far1"] == 0.75 and v["neg_max"] == 0.6


def test_model_metrics_retrieval_gap_crosscam_and_clustering(tmp_path):
    m = _load()
    a, b, c = (RNG.standard_normal(64) for _ in range(3))
    tracks = {
        "cam_01#1": ("A", a, 0, 5), "cam_01#2": ("A", a + 0.1 * RNG.standard_normal(64), 30, 40),
        "cam_02#3": ("A", a + 0.1 * RNG.standard_normal(64), 2, 8),
        "cam_01#4": ("B", b, 0, 5), "cam_02#5": ("B", b + 0.1 * RNG.standard_normal(64), 50, 60),
        "cam_01#6": ("C", c, 0, 4),  # only one track: never a query
        # a B track that looks like A: retrieval for it fails
        "cam_02#7": ("B", a + 0.05 * RNG.standard_normal(64), 70, 80),
        "cam_01#8": ("none", c, 10, 12),  # non-student: excluded
    }
    out = tmp_path / "run"
    _write_run(out, tracks)
    r = m.model_metrics(out)
    assert r["people"] == 3 and r["tracklets"] == 7
    assert r["retrieval"]["all"]["n_query"] == 6
    assert r["retrieval"]["all"]["rank1"] == pytest.approx(4 / 6)  # #7 (B, looks like A) and #1 (A, nearest is #7)
    # cross-camera: cam_01#1, #2 ↔ cam_02#3 (A); cam_01#4 ↔ cam_02#5/#7 (B); #5/#7 ↔ cam_01#4
    assert r["retrieval"]["cross_cam"]["n_query"] == 6
    # ≥10 s apart: #3 (2–8) vs #2 (30–40) is a valid pair, #1 (0–5) vs #3 (2–8) is not
    assert r["retrieval"]["gap"]["n_query"] == 6
    assert r["verification"]["all"]["auc"] < 1.0
    assert r["single_frame"]["全部"]["n"] == 18 and "0-200" in r["single_frame"]
    assert r["confusions"][0][:2] == ("A", "B") and r["confusions"][0][3] >= 1
    best = max(r["clustering"], key=lambda x: x["f"])
    assert best["people"] == 3 and (best["precision"] < 1.0 or best["recall"] < 1.0)
    text = m.model_report([r])
    assert "跨机位 rank-1" in text and "只靠重识别自动分人" in text


def test_bcubed_perfect_and_merged():
    m = _load()
    lab = {"a": "A", "b": "A", "c": "B"}
    w = {"a": 1.0, "b": 1.0, "c": 2.0}
    assert m.bcubed({"a": 0, "b": 0, "c": 1}, lab, w) == (1.0, 1.0)
    p, r = m.bcubed({"a": 0, "b": 0, "c": 0}, lab, w)
    assert r == 1.0 and p == pytest.approx((1 * 0.5 + 1 * 0.5 + 2 * 0.5) / 4)


def test_idf1_and_per_person():
    m = _load()
    pairs = [("A", "x")] * 8 + [("A", "y")] * 2 + [("B", "y")] * 10 + [("B", None)] * 0
    r = m.idf1(pairs)
    assert r["idf1"] == pytest.approx(0.9)
    assert r["per_person"]["A"]["ids"] == 2 and r["per_person"]["A"]["dominant"] == 0.8
    assert r["per_id"]["y"]["people"] == 2
    r = m.idf1([("A", "x")] * 5 + [("A", None)] * 5)
    assert r["idp"] == 1.0 and r["idr"] == 0.5


def test_system_report_end_to_end(tmp_path, monkeypatch):
    m = _load()
    monkeypatch.setattr(config, "DATA", tmp_path)
    monkeypatch.setattr(m, "DATA", tmp_path)
    out = tmp_path / "outputs" / "label" / "r"
    out.mkdir(parents=True)
    (out / "tracklets.json").write_text(json.dumps({"tracklets": {
        "cam_01#1": [[float(t), [0, 0, 10, 20]] for t in range(10)],
        "cam_01#2": [[float(t), [50, 0, 60, 20]] for t in range(10)],
    }}), encoding="utf-8")
    (out / "groups.csv").write_text("group,truth\n", encoding="utf-8-sig")
    (out / "tracks.csv").write_text("track,group,truth\ncam_01#1,,P1\ncam_01#2,,P2\n", encoding="utf-8-sig")
    recs = []
    for t in range(10):
        recs.append({"cam": "cam_01", "t": float(t), "track_id": 1 if t < 5 else 9, "bbox": [0, 0, 10, 20],
                     "student_id": "stu_03"})
        recs.append({"cam": "cam_01", "t": float(t), "track_id": 2, "bbox": [50, 0, 60, 20],
                     "student_id": "stu_03" if t < 2 else "stu_07"})
    p = tmp_path / "outputs" / "diag" / "r" / "tracks.jsonl"
    p.parent.mkdir(parents=True)
    p.write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    m.cmd_system(argparse.Namespace(run="r", tracks=[str(p)]))
    res = json.loads((out / "reid_system.json").read_text(encoding="utf-8"))[0]
    assert res["sys"]["idf1"] == pytest.approx(18 / 20)
    assert res["trk"]["idf1"] == pytest.approx(15 / 20)  # P1's track breaks at t=5
    assert set(res["trk"]["by_cam"]) == {"cam_01"}
    assert "只靠跟踪器 IDF1" in (out / "reid_system.md").read_text(encoding="utf-8")
