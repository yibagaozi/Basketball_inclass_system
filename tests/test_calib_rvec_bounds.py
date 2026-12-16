"""solve: rotation vectors with norm > π (weak PnP cameras) must not break the pose-prior refinement."""

from __future__ import annotations

import copy

import cv2
import numpy as np
import pytest

pytest.importorskip("scipy")

from src.calibration.court_model import landmark_xyz, load_court_model
from src.calibration.solve import canonical_rvec, refine_poses_with_priors, solve_all_cameras

W, H = 1920, 1080
K = np.array([[1400.0, 0, 960], [0, 1400.0, 540], [0, 0, 1]])


def _look_at(C, target):
    C = np.asarray(C, float)
    f = np.asarray(target, float) - C
    f /= np.linalg.norm(f)
    r = np.cross(f, [0, 0, 1.0])
    r /= np.linalg.norm(r)
    return np.stack([r, np.cross(f, r), f]), C


def _annotations(model):
    poses = {"cam_01": ([-8.6, 6.0, 2.6], [0, 7, 0]), "cam_02": ([8.6, 6.0, 2.6], [0, 7, 0]),
             "cam_03": ([-6.4, -0.15, 2.6], [0, 7, 0])}
    pts = {}
    for cam, (C, T) in poses.items():
        R, C = _look_at(C, T)
        t = -R @ C
        obs = {}
        for pid in model["landmarks"]:
            xc = R @ landmark_xyz(model, pid) + t
            if xc[2] <= 0.5:
                continue
            u, v, w = K @ xc
            if 0 <= u / w < W and 0 <= v / w < H:
                obs[pid] = [float(u / w), float(H - v / w)]  # the solver works on v-flipped annotations
        pts[cam] = obs
    return {"points": pts, "image_size": {c: [W, H] for c in pts}}


@pytest.mark.parametrize("theta", [0.1, 2.0, np.pi - 1e-3, 4.0, 6.0, 9.0])
def test_canonical_rvec_is_the_same_rotation(theta):
    axis = np.array([0.3, -0.5, 0.81])
    rv = axis / np.linalg.norm(axis) * theta
    can = canonical_rvec(rv)
    assert np.linalg.norm(can) <= np.pi + 1e-9 and np.all(np.abs(can) <= np.pi)
    assert np.allclose(cv2.Rodrigues(rv)[0], cv2.Rodrigues(can)[0], atol=1e-9)


def test_refinement_accepts_equivalent_rvec_outside_bounds():
    model = load_court_model()
    ann = _annotations(model)
    solved = solve_all_cameras(ann, model)
    assert all(r["status"] == "ok" for r in solved["cameras"].values())
    # A weak-camera PnP can hand back the same rotation written with |rvec| > π
    # (components beyond ±π): the refinement used to raise "Initial guess is outside of provided bounds".
    broken = copy.deepcopy(solved)
    rv = np.asarray(broken["cameras"]["cam_02"]["rvec"])
    theta = np.linalg.norm(rv)
    broken["cameras"]["cam_02"]["rvec"] = (rv / theta * (theta + 2 * np.pi)).tolist()
    assert np.max(np.abs(broken["cameras"]["cam_02"]["rvec"])) > np.pi
    out = refine_poses_with_priors(broken, ann, model)
    for c in ("cam_01", "cam_02", "cam_03"):
        assert out["cameras"][c]["reproj_error_px"]["mean"] < 2.0
        assert np.all(np.abs(out["cameras"][c]["rvec"]) <= np.pi + 1e-9)
    assert np.allclose(out["cameras"]["cam_02"]["camera_center_world"],
                       solved["cameras"]["cam_02"]["camera_center_world"], atol=0.05)
