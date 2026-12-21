"""Person cards for one class: track pieces grouped by appearance (clothing).

Pieces (≤ 3 s of one track, see store.PieceCollector) are first chained along their
track: consecutive pieces of one track that still look alike (cosine ≥ ``link_thr``)
are one person seen from another side, so they start in one group (a tracker id swap
shows up as an appearance jump and is not chained). Groups are then merged greedily,
most similar pairs first, under two rules:

- average linkage: two groups merge only if the mean cosine similarity over all
  their piece pairs is ≥ ``thr`` (strict by default: a card should hold one person);
- cannot-link: two pieces seen at the same time on the same camera are two people,
  so their groups never merge.

Groups with at least ``min_card_s`` seconds on screen become cards. Every card
also carries a precomputed split (2-means on appearance, up to ``split_depth``
levels) that the page shows when the teacher marks it "混杂" (mixed).
"""

from __future__ import annotations

import heapq
from typing import Any

import numpy as np


def _overlaps(a: list[tuple[float, float]], b: list[tuple[float, float]], tol: float) -> bool:
    """Any interval of sorted list a overlapping one of sorted list b by more than tol seconds."""
    i = j = 0
    while i < len(a) and j < len(b):
        lo = max(a[i][0], b[j][0])
        hi = min(a[i][1], b[j][1])
        if hi - lo > tol:
            return True
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return False


def union_seconds(intervals: list[tuple[float, float]]) -> float:
    total, cur0, cur1 = 0.0, None, None
    for a, b in sorted(intervals):
        if cur1 is None or a > cur1:
            if cur1 is not None:
                total += cur1 - cur0
            cur0, cur1 = a, b
        else:
            cur1 = max(cur1, b)
    if cur1 is not None:
        total += cur1 - cur0
    return total


def track_links(feats: np.ndarray, cams: list[str], tracks: list[Any], spans: list[tuple[float, float]], *,
                link_thr: float, max_gap_s: float = 2.0) -> list[tuple[int, int]]:
    """Pairs of consecutive pieces of one track (same camera, gap ≤ max_gap_s) with cosine ≥ link_thr."""
    F = np.asarray(feats, np.float32)
    F = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-8)
    by_track: dict[tuple[str, Any], list[int]] = {}
    for i, (c, t) in enumerate(zip(cams, tracks)):
        if t is not None and t >= 0:
            by_track.setdefault((c, t), []).append(i)
    out = []
    for idx in by_track.values():
        idx.sort(key=lambda i: spans[i][0])
        for a, b in zip(idx, idx[1:]):
            if spans[b][0] - spans[a][1] <= max_gap_s and float(F[a] @ F[b]) >= link_thr:
                out.append((a, b))
    return out


def cluster_pieces(feats: np.ndarray, cams: list[str], spans: list[tuple[float, float]], *,
                   thr: float = 0.7, k: int = 30, overlap_tol: float = 0.2,
                   links: list[tuple[int, int]] | None = None) -> list[list[int]]:
    """Greedy average-linkage clustering with same-camera cannot-link; ``links`` (same person, e.g.
    consecutive pieces of a track) are joined first. Returns member lists."""
    n = len(feats)
    if n == 0:
        return []
    F = np.asarray(feats, np.float32)
    F = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-8)
    edges: list[tuple[float, int, int]] = []
    kk = min(k + 1, n)
    for s in range(0, n, 1024):
        S = F[s:s + 1024] @ F.T
        for r in range(S.shape[0]):
            i = s + r
            row = S[r]
            idx = np.argpartition(-row, kk - 1)[:kk] if kk < n else np.arange(n)
            for j in idx:
                j = int(j)
                if j > i and row[j] >= thr:
                    edges.append((-float(row[j]), i, j))
                elif j < i and row[j] >= thr:
                    edges.append((-float(row[j]), j, i))
    edges = sorted(set(edges))
    parent = list(range(n))
    members: dict[int, list[int]] = {i: [i] for i in range(n)}
    sums: dict[int, np.ndarray] = {i: F[i].astype(np.float64) for i in range(n)}
    ivs: dict[int, dict[str, list[tuple[float, float]]]] = {i: {cams[i]: [spans[i]]} for i in range(n)}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def join(a: int, b: int) -> None:
        if len(members[a]) < len(members[b]):
            a, b = b, a
        parent[b] = a
        members[a].extend(members.pop(b))
        sums[a] = sums[a] + sums.pop(b)
        for c, lst in ivs.pop(b).items():
            ivs[a][c] = list(heapq.merge(ivs[a].get(c, []), lst))

    def clash(a: int, b: int) -> bool:
        return any(_overlaps(ivs[a][c], ivs[b][c], overlap_tol) for c in ivs[a] if c in ivs[b])

    for i, j in links or []:
        a, b = find(i), find(j)
        if a != b and not clash(a, b):
            join(a, b)
    for _neg, i, j in edges:
        a, b = find(i), find(j)
        if a == b:
            continue
        if float(sums[a] @ sums[b]) / (len(members[a]) * len(members[b])) < thr or clash(a, b):
            continue
        join(a, b)
    return [sorted(m) for m in members.values()]


def two_means(F: np.ndarray, iters: int = 12) -> tuple[list[int], list[int]] | None:
    """Split rows of unit vectors F into two groups (cosine 2-means); None if it cannot."""
    m = len(F)
    if m < 2:
        return None
    c = F.mean(axis=0)
    a = int(np.argmin(F @ c))  # the piece least like the whole group
    b = int(np.argmin(F @ F[a]))  # and the one least like that
    if a == b:
        return None
    ca, cb = F[a].copy(), F[b].copy()
    lab = None
    for _ in range(iters):
        new = (F @ ca) < (F @ cb)  # True → group b
        if new.all() or (~new).all():
            new = np.zeros(m, bool)
            new[b] = True
        if lab is not None and (new == lab).all():
            break
        lab = new
        ca, cb = F[~lab].mean(axis=0), F[lab].mean(axis=0)
        ca /= np.linalg.norm(ca) + 1e-8
        cb /= np.linalg.norm(cb) + 1e-8
    ga = [i for i in range(m) if not lab[i]]
    gb = [i for i in range(m) if lab[i]]
    return (ga, gb) if ga and gb else None


def _pick_images(pieces: list[dict[str, Any]], idx: list[int], n_thumbs: int = 3) -> tuple[int, list[int]]:
    """Main image = best piece; thumbs = best of other cameras first, then far-apart times."""
    order = sorted(idx, key=lambda i: -pieces[i]["quality"])
    main = order[0]
    thumbs: list[int] = []
    used_cams = {pieces[main]["cam"]}
    for i in order[1:]:
        if len(thumbs) >= n_thumbs:
            break
        if pieces[i]["cam"] not in used_cams:
            thumbs.append(i)
            used_cams.add(pieces[i]["cam"])
    rest = [i for i in order[1:] if i not in thumbs]
    while len(thumbs) < n_thumbs and rest:
        chosen = [main] + thumbs
        far = max(rest[:40], key=lambda i: min(abs(pieces[i]["best_t"] - pieces[c]["best_t"]) for c in chosen))
        thumbs.append(far)
        rest.remove(far)
    return main, thumbs


def build_cards(pieces: list[dict[str, Any]], *, frame_s: float, thr: float = 0.7, min_card_s: float = 15.0,
                min_box_h: float = 70.0, min_frames: int = 3, split_depth: int = 3,
                link_thr: float | None = 0.5) -> dict[str, Any]:
    """Cards from pieces. ``frame_s`` = seconds per processed frame (stride / fps).

    Returns {cards: [top-level ids, similar ones adjacent], nodes: {id: node},
    stats: {...}}; a node has piece indices (``pieces``), images and its split (``kids``).
    """
    use = [i for i, p in enumerate(pieces)
           if p["feat"] is not None and p["n"] >= min_frames and (p["bbox"][3] - p["bbox"][1]) >= min_box_h]
    spans = [(pieces[i]["t0"], pieces[i]["t1"] + frame_s) for i in use]
    feats = np.stack([pieces[i]["feat"] for i in use]) if use else np.zeros((0, 1))
    cams = [pieces[i]["cam"] for i in use]
    links = (track_links(feats, cams, [pieces[i]["track_id"] for i in use], spans, link_thr=link_thr)
             if link_thr is not None and use else [])
    groups = cluster_pieces(feats, cams, spans, thr=thr, links=links)
    groups = [[use[j] for j in g] for g in groups]
    F = {i: pieces[i]["feat"] for i in use}
    piece_s = [p["t1"] - p["t0"] + frame_s for p in pieces]  # person-camera seconds
    total_s = float(sum(piece_s))

    def node_for(idx: list[int], nid: str, depth: int, nodes: dict[str, Any]) -> dict[str, Any]:
        main, thumbs = _pick_images(pieces, idx)
        cam_s: dict[str, float] = {}
        for c in sorted({pieces[i]["cam"] for i in idx}):
            cam_s[c] = round(union_seconds([(pieces[i]["t0"], pieces[i]["t1"] + frame_s)
                                            for i in idx if pieces[i]["cam"] == c]), 1)
        node = {
            "id": nid,
            "durS": round(union_seconds([(pieces[i]["t0"], pieces[i]["t1"] + frame_s) for i in idx]), 1),
            "firstS": round(min(pieces[i]["t0"] for i in idx), 1),
            "camS": cam_s,
            "img": pieces[main]["img"], "imgCam": pieces[main]["cam"], "imgT": round(pieces[main]["best_t"], 1),
            "thumbs": [{"img": pieces[i]["img"], "cam": pieces[i]["cam"], "t": round(pieces[i]["best_t"], 1)}
                       for i in thumbs],
            "pieces": sorted(idx),
            "kids": None,
        }
        nodes[nid] = node
        if depth < split_depth and len(idx) >= 2:
            sp = two_means(np.stack([F[i] for i in idx]))
            if sp is not None:
                kids = []
                for suffix, part in zip("ab", sp):
                    kid = node_for([idx[j] for j in part], f"{nid}{suffix}" if depth else f"{nid}-{suffix}",
                                   depth + 1, nodes)
                    kids.append(kid["id"])
                node["kids"] = kids
        return node

    big = [g for g in groups
           if union_seconds([(pieces[i]["t0"], pieces[i]["t1"] + frame_s) for i in g]) >= min_card_s]
    big.sort(key=lambda g: -len(g))
    # similar cards next to each other: greedy chain from the largest card
    cents = []
    for g in big:
        c = np.mean([F[i] for i in g], axis=0)
        cents.append(c / (np.linalg.norm(c) + 1e-8))
    order: list[int] = []
    left = set(range(len(big)))
    while left:
        if not order:
            cur = min(left)
        else:
            last = cents[order[-1]]
            cur = max(left, key=lambda j: float(cents[j] @ last))
        order.append(cur)
        left.remove(cur)
    nodes: dict[str, Any] = {}
    top = []
    for rank, gi in enumerate(order, 1):
        top.append(node_for(big[gi], f"P{rank:02d}", 0, nodes)["id"])
    shown_s = float(sum(piece_s[i] for gi in order for i in big[gi]))
    return {"cards": top, "nodes": nodes, "stats": {
        "pieces": len(pieces), "usedPieces": len(use), "groups": len(groups), "cards": len(top),
        "personCamS": round(total_s, 1), "cardPersonCamS": round(shown_s, 1), "thr": thr, "minCardS": min_card_s,
        "linkThr": link_thr, "links": len(links),
    }}
