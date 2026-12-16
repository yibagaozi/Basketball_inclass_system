import numpy as np
import pytest

from src.pose.angles import compute_frame_angles
from src.streaming import live_angles
from src.streaming.fast_path import TimestampRingBuffer


def skeleton():
    xyz = np.full((133, 3), [0., 0., 5.])
    xyz[[7, 8], 0] = -1
    xyz[100, 1] = 1
    xyz[121, 0] = 1
    return xyz


def test_wholebody_wrist_angles():
    xyz = skeleton()
    assert compute_frame_angles(xyz, "left")["shooting_wrist"] == pytest.approx(90)
    assert compute_frame_angles(xyz, "right")["shooting_wrist"] == pytest.approx(180)
    xyz[121, :2] = [1, 1]
    assert compute_frame_angles(xyz, "right")["shooting_wrist"] == pytest.approx(135)


@pytest.mark.parametrize("hand,count,confidence,expected", [
    ("left", 133, 1, 90), ("right", 133, 1, 180),
    ("left", 133, 0, None), ("right", 17, 1, None),
])
def test_live_wrist_from_two_views(monkeypatch, hand, count, confidence, expected):
    cameras, rings = {}, {}
    xyz = skeleton()[:count]
    for i, cam in enumerate(("cam_01", "cam_03")):
        t = np.array([float(i), 0., 0.])
        cameras[cam] = dict(K=np.eye(3), D=np.zeros(5), R=np.eye(3), t=t)
        projected = xyz + t
        uv = projected[:, :2] / projected[:, 2:]
        points = np.column_stack((uv, np.ones(count)))
        if count == 133 and i == 1:
            points[100, 2] = confidence
        rings[cam] = TimestampRingBuffer()
        rings[cam].push(0, 0, {"persons": [{"student_id": "s", "keypoints": points}]})
    # live.1 起无标定目录时不算角度（D5），这里直接给出已加载的相机
    monkeypatch.setattr(live_angles, "_calibration", lambda _: cameras)
    row, = live_angles.angles_for_window(rings, 0, 0, student_id="s", calib_dir=None, shooting_hand=hand)
    if expected is None:
        assert row["shooting_wrist"] is None
    else:
        assert row["shooting_wrist"] == pytest.approx(expected)


def test_offline_dashboard_reads_measured_wrist():
    from scripts.build_group_dashboard import _angles_from_skeleton3d

    frame = {"t_ms": 0, "joints": skeleton()[:17].tolist()}
    document = {"frames": [frame]}
    legacy = _angles_from_skeleton3d(document, 0, shooting_hand="left")
    assert "shooting_wrist" not in (legacy or {})
    frame["wrist_angles"] = {"left_wrist": 90., "right_wrist": 135.}
    assert _angles_from_skeleton3d(document, 0, shooting_hand="left")["shooting_wrist"] == 90.
    assert _angles_from_skeleton3d(document, 0, shooting_hand="right")["shooting_wrist"] == 135.
