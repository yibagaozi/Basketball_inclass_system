"""Local server for the review pages (standard library only).

Serves data/outputs/review/ and saves what the pages send:
  GET  /api/state/<class dir>          → {bindings, ratings, roster}
  POST /api/save/<class dir>/bindings  → <class dir>/bindings.json
  POST /api/save/<class dir>/ratings   → <class dir>/ratings.json
  GET  /api/roster, POST /api/roster   → roster.json (+ roster.js for opening pages from disk)
  POST /api/roster/parse?name=<file>   → roster rows parsed from an uploaded .xlsx / .csv
  GET  /api/progress                   → per class: bound cards / rated actions
Static files support HTTP Range (video seeking).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import time
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from src.review.collect import pick_doc
from src.review.roster import parse_roster, read_rows

DIR_RE = re.compile(r"^[\w.\-]+$")


def save_json(path: Path, doc: Any) -> None:
    """Write via a temp file; keep the previous version as .bak."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    if path.exists():
        shutil.copy2(path, path.with_suffix(path.suffix + ".bak"))
    os.replace(tmp, path)


def save_roster(root: Path, students: list[dict[str, str]], source: str | None = None) -> None:
    doc = {"students": students, "source": source, "savedAt": time.strftime("%Y-%m-%d %H:%M:%S")}
    save_json(Path(root) / "roster.json", doc)
    (Path(root) / "roster.js").write_text("window.REVIEW_ROSTER = " + json.dumps(doc, ensure_ascii=False) + ";\n",
                                          encoding="utf-8")


def _read(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def progress(root: Path) -> dict[str, dict[str, int]]:
    out = {}
    for d in Path(root).iterdir():
        if not d.is_dir():
            continue
        b, r = pick_doc(d, "bindings"), pick_doc(d, "ratings")
        out[d.name] = {
            "bound": sum(1 for x in (b or {}).get("bindings") or [] if x.get("status") != "open") if b else None,
            "rated": len((r or {}).get("ratings") or []) if r else None,
        }
    return out


def make_handler(root: Path):
    root = Path(root).resolve()

    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *a, **k):
            super().__init__(*a, directory=str(root), **k)

        def log_message(self, fmt: str, *args: Any) -> None:  # quiet: only API calls and errors
            if self.path.startswith("/api/") or (args and str(args[1])[:1] in "45"):
                super().log_message(fmt, *args)

        def end_headers(self) -> None:
            self.send_header("Cache-Control", "no-cache")
            super().end_headers()

        def _json(self, obj: Any, status: int = 200) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _err(self, status: int, msg: str) -> None:
            body = msg.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _body(self) -> bytes:
            n = int(self.headers.get("Content-Length") or 0)
            if n > 20 * 1024 * 1024:
                raise ValueError("太大")
            return self.rfile.read(n) if n else b""

        def _lesson(self, name: str) -> Path | None:
            name = unquote(name)
            if not DIR_RE.match(name) or set(name) <= {"."}:
                return None
            d = root / name
            return d if d.is_dir() and d.resolve().parent == root else None

        def do_GET(self) -> None:  # noqa: N802
            u = urlparse(self.path)
            parts = [p for p in u.path.split("/") if p]
            if parts[:1] == ["api"]:
                if parts[1:2] == ["state"] and len(parts) == 3:
                    d = self._lesson(parts[2])
                    if d is None:
                        return self._err(404, "没有这节课")
                    return self._json({"bindings": pick_doc(d, "bindings"), "ratings": pick_doc(d, "ratings"),
                                       "roster": _read(root / "roster.json")})
                if parts[1:] == ["roster"]:
                    return self._json(_read(root / "roster.json") or {"students": []})
                if parts[1:] == ["progress"]:
                    return self._json(progress(root))
                return self._err(404, "未知接口")
            rng = self.headers.get("Range")
            if rng and rng.startswith("bytes="):
                return self._range(rng)
            return super().do_GET()

        def _range(self, rng: str) -> None:
            path = Path(self.translate_path(self.path))
            if not path.is_file():
                return super().do_GET()
            size = path.stat().st_size
            m = re.match(r"bytes=(\d*)-(\d*)", rng)
            if not m or (not m.group(1) and not m.group(2)):
                return super().do_GET()
            if m.group(1):
                a = int(m.group(1))
                b = int(m.group(2)) if m.group(2) else size - 1
            else:
                a, b = max(0, size - int(m.group(2))), size - 1
            if a >= size:
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
            b = min(b, size - 1)
            self.send_response(HTTPStatus.PARTIAL_CONTENT)
            self.send_header("Content-Type", self.guess_type(str(path)))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Range", f"bytes {a}-{b}/{size}")
            self.send_header("Content-Length", str(b - a + 1))
            self.end_headers()
            with path.open("rb") as f:
                f.seek(a)
                left = b - a + 1
                while left > 0:
                    chunk = f.read(min(65536, left))
                    if not chunk:
                        break
                    try:
                        self.wfile.write(chunk)
                    except (BrokenPipeError, ConnectionResetError):
                        return
                    left -= len(chunk)

        def do_POST(self) -> None:  # noqa: N802
            u = urlparse(self.path)
            parts = [p for p in u.path.split("/") if p]
            try:
                if parts[:2] == ["api", "save"] and len(parts) == 4 and parts[3] in ("bindings", "ratings"):
                    d = self._lesson(parts[2])
                    if d is None:
                        return self._err(404, "没有这节课")
                    doc = json.loads(self._body().decode("utf-8"))
                    if not isinstance(doc, dict) or not isinstance(doc.get(parts[3]), list):
                        return self._err(400, "格式不对")
                    save_json(d / f"{parts[3]}.json", doc)
                    return self._json({"ok": True})
                if parts == ["api", "roster", "parse"]:
                    name = (parse_qs(u.query).get("name") or ["roster.xlsx"])[0]
                    return self._json(parse_roster(read_rows(self._body(), name)))
                if parts == ["api", "roster"]:
                    doc = json.loads(self._body().decode("utf-8"))
                    st = [s for s in doc.get("students") or [] if re.match(r"^\d{10}$", str(s.get("no", "")))
                          and str(s.get("name", "")).strip()]
                    save_roster(root, [{"no": str(s["no"]), "name": str(s["name"]).strip()} for s in st],
                                doc.get("source"))
                    return self._json({"ok": True, "students": len(st)})
            except (ValueError, KeyError, json.JSONDecodeError) as exc:
                return self._err(400, str(exc))
            return self._err(404, "未知接口")

    return Handler


def serve(root: Path, host: str = "127.0.0.1", port: int = 8770) -> None:
    httpd = ThreadingHTTPServer((host, port), make_handler(root))
    shown = "127.0.0.1" if host in ("0.0.0.0", "") else host
    print(f"[review] 打开 http://{shown}:{port}/ （Ctrl+C 停止；目录 {root}）", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
