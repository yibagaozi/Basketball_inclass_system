"""Enrollment gallery management."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np

from src import config
from src.config import data_path
from src.identity.embedders import BodyEmbedder, FaceEmbedder, create_body_embedder, create_face_embedder


_UNSET = object()

# Staff (teacher, coach...) enrolled with the class: next to the stu_XX/ dirs of the gallery.
# They stay in the gallery so the tracker matches them to themselves instead of to the
# nearest student, but no actions are detected for them. ASCII JSON: {"staff_ids": [...]}.
STAFF_FILE = "staff.json"


def read_staff_ids(gallery_root: Path) -> frozenset[str]:
    """Ids marked as staff in this gallery (empty when there is no staff.json).

    Raises ValueError for a file that is not {"staff_ids": [...]} (or a bare list)."""
    p = Path(gallery_root) / STAFF_FILE
    try:
        raw = p.read_bytes()
    except FileNotFoundError:
        return frozenset()
    try:
        doc = json.loads(raw.decode("utf-8-sig"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise ValueError(f"{p}: {exc}") from exc
    ids = doc.get("staff_ids") if isinstance(doc, dict) else doc
    if ids is None:
        ids = []
    if not isinstance(ids, list):
        raise ValueError(f"{p}: staff_ids should be a list of ids")
    return frozenset(str(s) for s in ids if s)


def write_staff_ids(gallery_root: Path, ids) -> Path:
    """Replace the staff list (sorted, ASCII). An empty list removes the file."""
    p = Path(gallery_root) / STAFF_FILE
    ids = sorted({str(s) for s in ids if s})
    if not ids:
        p.unlink(missing_ok=True)
        return p
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")  # the live engine may read it at any moment
    tmp.write_text(json.dumps({"staff_ids": ids}, indent=2) + "\n", encoding="ascii")
    tmp.replace(p)
    return p


_RECORDING_RE = re.compile(r"(?:^|[\\/])(20\d\d)(\d\d)(\d\d)\d{6}_cam_\d", re.I)


def recording_date(path) -> str | None:
    """"2026-10-09" from .../20261009083705_cam_03.mkv; None for any other name."""
    m = _RECORDING_RE.search(str(path or ""))
    return "-".join(m.groups()) if m else None


def staff_sample_date(gallery_root: Path, staff_id: str) -> str | None:
    """The day a staff entry's samples show (what the teacher wore that day): its
    ``meta.json`` (``lesson_date``, the recording it came from, or the diagnosis its
    review cards came from), else the day the sample files were written."""
    d = Path(gallery_root) / staff_id
    try:
        meta = json.loads((d / "meta.json").read_bytes().decode("utf-8-sig"))
    except (OSError, ValueError):
        meta = {}
    if not isinstance(meta, dict):
        meta = {}
    day = str(meta.get("lesson_date") or "") or recording_date(meta.get("source"))
    if not day and meta.get("diag"):
        try:
            run = json.loads((config.DATA / "outputs" / "diag" / str(meta["diag"]) / "run.json").read_text(encoding="utf-8"))
            day = next(filter(None, map(recording_date, (run.get("files") or {}).values())), None)
        except (OSError, ValueError, AttributeError):
            day = None
    if not day:
        try:
            day = time.strftime("%Y-%m-%d", time.localtime(max(p.stat().st_mtime for p in d.glob("body_*.npy"))))
        except (OSError, ValueError):
            return None
    return day


def staff_enrollment_doc(doc: dict, gallery_root: Path, staff) -> dict:
    """enrollment.json for the edge binding page: ``staff_ids`` marks the staff, who are
    listed in ``student_ids`` too (the page shows everyone enrolled)."""
    ids = list(doc.get("student_ids") or [])
    ids += [s for s in sorted(staff) if s not in ids and (Path(gallery_root) / s).is_dir()]
    return {**doc, "student_ids": ids, "staff_ids": sorted(staff)}


class EnrollmentGallery:
    """Per-session gallery (npy samples on disk).

    The embedders are only needed to *add* samples; matching (live tracker,
    offline perception) only reads npy files. They are therefore created on
    first use: before, every gallery opened for matching loaded its own
    InsightFace + OSNet that nobody used, on top of the caller's own copies.
    """

    def __init__(
        self,
        session_id: str,
        face_embedder: FaceEmbedder | None = None,
        body_embedder: BodyEmbedder | None = None,
    ):
        self.session_id = session_id
        self.root = data_path("enrollment", session_id)
        self._face_embedder = face_embedder if face_embedder is not None else _UNSET
        self._body_embedder = body_embedder if body_embedder is not None else _UNSET
        self._cache: dict[str, dict] = {}

    # Galleries built via __new__ (global_registry.create_face_lazy_gallery) assign
    # these attributes directly; an explicit None stays None, as before.
    @property
    def face_embedder(self) -> FaceEmbedder:
        fe = getattr(self, "_face_embedder", _UNSET)
        if fe is _UNSET:
            fe = self._face_embedder = create_face_embedder()
        return fe

    @face_embedder.setter
    def face_embedder(self, value: FaceEmbedder | None) -> None:
        self._face_embedder = value

    @property
    def body_embedder(self) -> BodyEmbedder:
        be = getattr(self, "_body_embedder", _UNSET)
        if be is _UNSET:
            be = self._body_embedder = create_body_embedder()
        return be

    @body_embedder.setter
    def body_embedder(self, value: BodyEmbedder | None) -> None:
        self._body_embedder = value

    def student_dir(self, student_id: str) -> Path:
        d = self.root / student_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def add_face_sample(self, student_id: str, image_bgr, face_bbox: list[float]) -> bool:
        emb = self.face_embedder.embed(image_bgr, face_bbox)
        if emb is None:
            return False
        d = self.student_dir(student_id)
        idx = len(list(d.glob("face_*.npy")))
        np.save(d / f"face_{idx:03d}.npy", emb)
        self._cache.pop(student_id, None)
        return True

    def add_body_sample(self, student_id: str, image_bgr, body_bbox: list[float]) -> bool:
        emb = self.body_embedder.embed(image_bgr, body_bbox)
        d = self.student_dir(student_id)
        idx = len(list(d.glob("body_*.npy")))
        np.save(d / f"body_{idx:03d}.npy", emb)
        self._cache.pop(student_id, None)
        return True

    def add_clothing_color_sample(
        self,
        student_id: str,
        image_bgr,
        body_bbox: list[float],
        keypoints=None,
    ) -> bool:
        from src.identity.clothing_color import extract_clothing_color

        desc = extract_clothing_color(image_bgr, body_bbox, keypoints=keypoints)
        d = self.student_dir(student_id)
        idx = len(list(d.glob("color_*.npy")))
        np.save(d / f"color_{idx:03d}.npy", desc)
        self._cache.pop(student_id, None)
        return True

    def load_student(self, student_id: str) -> dict:
        if student_id in self._cache:
            return self._cache[student_id]
        d = self.root / student_id
        faces = [np.load(p) for p in sorted(d.glob("face_*.npy"))]
        bodies = [np.load(p) for p in sorted(d.glob("body_*.npy"))]
        colors = [np.load(p) for p in sorted(d.glob("color_*.npy"))]
        meta_path = d / "meta.json"
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        data = {"face": faces, "body": bodies, "color": colors, "meta": meta}
        self._cache[student_id] = data
        return data

    def list_students(self) -> list[str]:
        if not self.root.exists():
            return []
        return sorted(p.name for p in self.root.iterdir() if p.is_dir())

    def staff_ids(self) -> frozenset[str]:
        """Enrolled people marked as staff (``staff.json``): matched, never given actions."""
        return read_staff_ids(self.root)

    def save_meta(self, student_id: str, display_name: str, extra: dict | None = None) -> None:
        d = self.student_dir(student_id)
        meta = {"display_name": display_name, **(extra or {})}
        (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
