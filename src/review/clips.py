"""Cut short browser-playable clips out of one camera recording.

The recording is read once from the first frame, and time is frame number / fps —
the same clock diag_identity uses — so clips land right even on recordings whose
index or timestamps are broken (ffmpeg killed mid-recording), where seeking can
land somewhere else entirely. Frames go to one ffmpeg (H.264, yuv420p, faststart)
per clip; clips that overlap are written at the same time.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

import cv2


def find_ffmpeg(explicit: str | None = None) -> str | None:
    if explicit:
        return explicit if Path(explicit).exists() or shutil.which(explicit) else None
    for name in (os.environ.get("FFMPEG_BINARY"), "ffmpeg"):
        if name and (shutil.which(name) or Path(name).exists()):
            return shutil.which(name) or name
    try:
        import imageio_ffmpeg  # type: ignore

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        pass
    for cand in (r"C:\ffmpeg\bin\ffmpeg.exe", r"C:\Program Files\ffmpeg\bin\ffmpeg.exe"):
        if Path(cand).exists():
            return cand
    return None


class _Writer:
    def __init__(self, ffmpeg: str, path: Path, fps: float, size: tuple[int, int], crf: int):
        self.path = path
        w, h = size
        self.proc = subprocess.Popen(
            [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
             "-r", f"{fps:.3f}", "-i", "-", "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        )
        self.frames = 0

    def write(self, frame: Any) -> None:
        self.proc.stdin.write(frame.tobytes())
        self.frames += 1

    def close(self) -> bool:
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        err = self.proc.stderr.read().decode("utf-8", "replace") if self.proc.stderr else ""
        ok = self.proc.wait() == 0 and self.path.exists() and self.path.stat().st_size > 0
        if not ok and err:
            print(f"  [clips] ffmpeg: {err.strip()[:300]}", flush=True)
        return ok


def cut_clips(video: str | Path, clips: list[dict[str, Any]], out_dir: Path, *, ffmpeg: str,
              width: int = 960, crf: int = 26, fps: float | None = None,
              progress: Callable[[str], None] | None = None) -> dict[str, dict[str, Any]]:
    """clips: [{id, t0, t1}] in recording seconds → {id: {file, t0, frames, fps, size}}.

    ``t0`` of the result is the time of the clip's first frame (frame number / fps).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"打不开 {video}")
    vfps = float(fps or cap.get(cv2.CAP_PROP_FPS) or 15.0)
    todo = sorted(({**c, "f0": max(0, int(round(c["t0"] * vfps))), "f1": int(round(c["t1"] * vfps))}
                   for c in clips), key=lambda c: c["f0"])
    results: dict[str, dict[str, Any]] = {}
    active: list[tuple[dict[str, Any], _Writer]] = []
    nxt = 0
    j = 0
    size = None
    last_f = todo[-1]["f1"] if todo else -1
    t_note = time.time()
    try:
        while j <= last_f:
            need = active or (nxt < len(todo) and todo[nxt]["f0"] <= j)
            if not need:
                if not cap.grab():
                    break
                j += 1
                continue
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if size is None:
                h, w = frame.shape[:2]
                sw = min(width, w) // 2 * 2
                size = (sw, int(round(h * sw / w)) // 2 * 2)
            small = cv2.resize(frame, size, interpolation=cv2.INTER_AREA) if size != frame.shape[1::-1] else frame
            while nxt < len(todo) and todo[nxt]["f0"] <= j:
                c = todo[nxt]
                nxt += 1
                path = out_dir / f"{c['id']}.mp4"
                active.append((c, _Writer(ffmpeg, path, vfps, size, crf)))
                results[c["id"]] = {"file": path.name, "t0": j / vfps, "fps": vfps, "size": list(size),
                                    "src": [int(frame.shape[1]), int(frame.shape[0])]}
            still = []
            for c, wr in active:
                wr.write(small)
                if j >= c["f1"]:
                    results[c["id"]]["frames"] = wr.frames
                    results[c["id"]]["ok"] = wr.close()
                else:
                    still.append((c, wr))
            active = still
            j += 1
            if progress and time.time() - t_note > 30:
                t_note = time.time()
                progress(f"片段：读到 {j / vfps / 60:.1f} 分钟，已完成 {len(results) - len(active)}/{len(todo)}")
    finally:
        for c, wr in active:  # the recording ended inside a clip
            results[c["id"]]["frames"] = wr.frames
            results[c["id"]]["ok"] = wr.close()
        cap.release()
    return results
