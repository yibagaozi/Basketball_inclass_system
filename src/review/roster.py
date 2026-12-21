"""Class roster (10-digit student number + name) from .xlsx or .csv, standard library only.

The same rules as the page: a header row with 学号 and 姓名/名字 picks the columns;
without one the column holding 10-digit numbers is the number and the first column
with letters/Chinese the name. Rows without a 10-digit number or a name are skipped,
repeated numbers counted once.
"""

from __future__ import annotations

import csv
import io
import re
import zipfile
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
RNS = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
NO_RE = re.compile(r"^\d{10}$")
NAME_RE = re.compile(r"[\u4e00-\u9fa5A-Za-z]")


def _col(ref: str) -> int:
    n = 0
    for ch in ref:
        if not ch.isalpha():
            break
        n = n * 26 + (ord(ch.upper()) - 64)
    return n - 1


def _num_text(v: str) -> str:
    """Numbers as Excel stores them: 2024210301, 2024210301.0 or 2.024210301E9 → '2024210301'."""
    try:
        d = Decimal(v)
    except InvalidOperation:
        return v
    if d == d.to_integral_value():
        return str(int(d))
    return v


def read_xlsx(data: bytes) -> list[list[str]]:
    z = zipfile.ZipFile(io.BytesIO(data))
    shared: list[str] = []
    if "xl/sharedStrings.xml" in z.namelist():
        root = ET.fromstring(z.read("xl/sharedStrings.xml"))
        for si in root.findall("m:si", NS):
            shared.append("".join(t.text or "" for t in si.iter(f"{{{NS['m']}}}t")))
    sheet = None
    try:  # first sheet in workbook order
        wb = ET.fromstring(z.read("xl/workbook.xml"))
        first = wb.find("m:sheets/m:sheet", NS)
        rid = first.get(RNS) if first is not None else None
        rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
        for rel in rels:
            if rel.get("Id") == rid:
                target = rel.get("Target", "").lstrip("/")
                sheet = target if target.startswith("xl/") else f"xl/{target}"
    except (KeyError, ET.ParseError):
        sheet = None
    if sheet is None or sheet not in z.namelist():
        sheets = sorted(n for n in z.namelist() if n.startswith("xl/worksheets/sheet") and n.endswith(".xml"))
        if not sheets:
            raise ValueError("xlsx 里没有工作表")
        sheet = sheets[0]
    root = ET.fromstring(z.read(sheet))
    rows: list[list[str]] = []
    for r in root.iter(f"{{{NS['m']}}}row"):
        vals: dict[int, str] = {}
        for c in r.findall("m:c", NS):
            t = c.get("t")
            v = c.find("m:v", NS)
            if t == "s" and v is not None:
                text = shared[int(v.text)] if v.text and int(v.text) < len(shared) else ""
            elif t == "inlineStr":
                text = "".join(x.text or "" for x in c.iter(f"{{{NS['m']}}}t"))
            elif v is not None and v.text is not None:
                text = v.text if t in ("str", "b", "e") else _num_text(v.text)
            else:
                text = ""
            vals[_col(c.get("r") or "A")] = text
        rows.append([vals.get(i, "") for i in range(max(vals) + 1)] if vals else [])
    return rows


def read_csv(data: bytes) -> list[list[str]]:
    for enc in ("utf-8-sig", "gbk", "gb18030"):
        try:
            text = data.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    else:
        text = data.decode("utf-8", "replace")
    text = text.replace("，", ",")
    return [list(r) for r in csv.reader(io.StringIO(text), delimiter="\t" if "\t" in text and "," not in text else ",")]


def read_rows(data: bytes, filename: str) -> list[list[str]]:
    name = filename.lower()
    if name.endswith(".csv") or name.endswith(".txt"):
        return read_csv(data)
    if name.endswith(".xls"):
        raise ValueError("旧版 .xls 读不了，请在 Excel 里另存为 .xlsx 或 .csv")
    return read_xlsx(data)


def parse_roster(rows: list[list[Any]]) -> dict[str, Any]:
    rows = [[str(c if c is not None else "").strip() for c in r] for r in rows]
    hi = next((i for i, r in enumerate(rows)
               if any("学号" in c for c in r) and any(re.search("姓名|名字", c) for c in r)), -1)
    if hi >= 0:
        ci = next(j for j, c in enumerate(rows[hi]) if "学号" in c)
        ni = next(j for j, c in enumerate(rows[hi]) if re.search("姓名|名字", c))
        body = rows[hi + 1:]
    else:
        sample = [r for r in rows if any(r)][:30]
        w = max((len(r) for r in sample), default=0)
        score = lambda j: sum(1 for r in sample if NO_RE.match((r[j] if j < len(r) else "").replace(" ", "")))  # noqa: E731
        ci = max(range(w), key=score) if w else 0
        ni = next((j for j in range(w) if j != ci and any(NAME_RE.search(r[j] if j < len(r) else "")
                                                         for r in sample)), None)
        body = rows
    ok, bad, dup, seen = [], 0, 0, set()
    for r in body:
        if not any(r):
            continue
        no = (r[ci] if ci < len(r) else "").replace(" ", "")
        name = (r[ni] if ni is not None and ni < len(r) else "").strip()
        if not NO_RE.match(no) or not name:
            bad += 1
            continue
        if no in seen:
            dup += 1
            continue
        seen.add(no)
        ok.append({"no": no, "name": name})
    return {"students": ok, "skipped": bad, "duplicates": dup}


def load_roster_file(path: Path) -> dict[str, Any]:
    p = Path(path)
    return parse_roster(read_rows(p.read_bytes(), p.name))
