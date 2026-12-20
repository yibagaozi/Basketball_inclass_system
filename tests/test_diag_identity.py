"""scripts/diag_identity.py: real tracker + gallery on synthetic videos (detector/embedders stubbed)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import cv2
import numpy as np

import src.streaming.live_perception as lp
from src.identity.embedders import BodyEmbedder
from src.identity.enrollment import EnrollmentGallery

ROOT = Path(__file__).resolve().parents[1]
COLORS = {"red": (40, 40, 220), "blue": (220, 60, 40)}


def _load():
    spec = importlib.util.spec_from_file_location("diag_identity", ROOT / "scripts" / "diag_identity.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _video(path: Path, n: int = 45, swap_at: int | None = None) -> None:
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 15.0, (640, 360))
    for i in range(n):
        img = np.full((360, 640, 3), 90, np.uint8)
        xs = (60 + 2 * i, 400 - 2 * i)
        cols = ("red", "blue") if swap_at is None or i < swap_at else ("blue", "red")
        for x, c in zip(xs, cols):
            cv2.rectangle(img, (x, 80), (x + 70, 300), COLORS[c], -1)
        w.write(img)
    w.release()


class _ColorBody(BodyEmbedder):
    def embed(self, image_bgr, bbox):
        x1, y1, x2, y2 = [int(v) for v in bbox]
        m = image_bgr[y1 + 20:y2 - 20, x1 + 10:x2 - 10].reshape(-1, 3).mean(axis=0)
        v = np.concatenate([m, 255 - m]).astype(np.float32)
        return v / np.linalg.norm(v)


class _NoFace:
    def embed(self, image_bgr, bbox=None):
        return None


def _detect(frame, thr, **kw):
    out = []
    for bgr in COLORS.values():
        mask = cv2.inRange(frame, np.array(bgr) - 30, np.array(bgr) + 30)
        ys, xs = np.nonzero(mask)
        if len(xs) > 500:
            out.append({"bbox": [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())],
                        "score": 0.9, "keypoints": None})
    return out


def test_diag_identity_end_to_end(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("src.config.DATA", tmp_path)
    diag = _load()
    monkeypatch.setattr(diag, "DATA", tmp_path)
    monkeypatch.setattr(lp, "_detect_persons", _detect)
    monkeypatch.setattr(lp, "create_face_embedder", lambda *a, **k: _NoFace())
    monkeypatch.setattr(lp, "create_body_embedder", lambda *a, **k: _ColorBody())
    monkeypatch.setattr(lp.LivePerception, "preload", lambda self, ball=True: [])

    # gallery: stu_00 = red, stu_01 = blue (body + colour samples from a clean frame)
    g = EnrollmentGallery("lesson1", face_embedder=_NoFace(), body_embedder=_ColorBody())
    img = np.full((360, 640, 3), 90, np.uint8)
    for sid, (name, bgr), x in zip(("stu_00", "stu_01"), COLORS.items(), (100, 300)):
        cv2.rectangle(img, (x, 80), (x + 70, 300), bgr, -1)
        for _ in range(3):
            g.add_body_sample(sid, img, [x, 80, x + 70, 300])
            g.add_clothing_color_sample(sid, img, [x, 80, x + 70, 300])
        g.save_meta(sid, f"学生{name}")
    prev = tmp_path / "outputs" / "live" / "lesson1" / "enroll_preview"
    prev.mkdir(parents=True)
    cv2.imwrite(str(prev / "stu_00.jpg"), np.full((200, 100, 3), 40, np.uint8))

    vids = {}
    for cam in ("cam_01", "cam_03"):
        vids[cam] = tmp_path / f"{cam}.avi"
        _video(vids[cam])
    monkeypatch.setattr(sys, "argv", ["diag", "--gallery-session", "lesson1", "--name", "t1",
                                      "--cam_01", str(vids["cam_01"]), "--cam_03", str(vids["cam_03"]),
                                      "--duration", "3"])
    diag.main()
    out = tmp_path / "outputs" / "diag" / "t1"
    report = (out / "report.md").read_text(encoding="utf-8")
    assert "stu_00（学生red）" in report and "stu_01（学生blue）" in report
    rows = [json.loads(line) for line in (out / "tracks.jsonl").read_text(encoding="utf-8").splitlines()]
    assert {r["cam"] for r in rows} == {"cam_01", "cam_03"}
    assert {r["student_id"] for r in rows} == {"stu_00", "stu_01"}
    first = rows[0]
    assert first["candidates"] and first["candidates"][0]["sid"] == first["student_id"]
    assert (out / "sheets" / "stu_00.jpg").exists() and (out / "sheets" / "stu_01.jpg").exists()
    assert (out / "cam_01.mp4").stat().st_size > 0 and (out / "cam_03.mp4").stat().st_size > 0
    assert "完成" in capsys.readouterr().out
    meta = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert meta["duration"] == 3.0 and meta["to_end"] is False

    # --duration 0: read to the end of the recordings (45 frames at 15 fps), from a later start
    monkeypatch.setattr(sys, "argv", ["diag", "--gallery-session", "lesson1", "--name", "t2", "--no-video",
                                      "--cam_01", str(vids["cam_01"]), "--cam_03", str(vids["cam_03"]),
                                      "--start", "1", "--duration", "0"])
    diag.main()
    out2 = tmp_path / "outputs" / "diag" / "t2"
    meta = json.loads((out2 / "run.json").read_text(encoding="utf-8"))
    assert meta["to_end"] is True and abs(meta["duration"] - 2.0) < 1e-6
    ts = [json.loads(line)["t"] for line in (out2 / "tracks.jsonl").read_text(encoding="utf-8").splitlines()]
    assert min(ts) == 1.0 and abs(max(ts) - (3.0 - 1 / 15)) < 0.01


def test_handoff_and_switch_counting(tmp_path):
    diag = _load()
    d = diag.Diagnosis(tmp_path / "o", "g", {}, write_video=False)
    img = np.zeros((360, 640, 3), np.uint8)

    def rec(tid, sid, x):
        return {"track_id": tid, "bbox": [x, 50, x + 60, 250], "student_id": sid, "confidence": "high" if sid else None,
                "face_sim": 0.0, "body_sim": 0.8, "cost": 0.3, "hits": 5,
                "candidates": [{"sid": "stu_00", "score": 0.80}, {"sid": "stu_01", "score": 0.79}]}

    d.add_frame("cam_03", 0.0, img, [rec(1, "stu_00", 10), rec(2, None, 300)])
    # stu_00 jumps to track 2 while track 1 is still in view → handoff; track 1 becomes stu_01 → switch
    d.add_frame("cam_03", 0.1, img, [rec(1, "stu_01", 12), rec(2, "stu_00", 300)])
    report = d.close(["stu_00", "stu_01", "stu_02"], {}).read_text(encoding="utf-8")
    assert d.handoffs["stu_00"] == 1
    assert d.switch_pairs[("stu_00", "stu_01")] == 1
    assert d.ambiguous == 3
    assert "| stu_00 | 2 | 2 | 1 |" in report
    assert "从未被认出的学生（1/3）" in report and "cam_03 轨迹 #1：stu_00 → stu_01" in report
