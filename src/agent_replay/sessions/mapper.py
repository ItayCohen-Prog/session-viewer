"""Build the semantic map: layout, nested topic hierarchy, labels, turn layout, edges.

* Sessions are laid out with UMAP on their digest embeddings. Each rebuild starts from
  the previous layout, so the map stays recognisable as it grows.
* Topics are cuts of one Ward dendrogram over the 2D layout at several levels, so every
  level is nested inside the one above and each topic is a compact region of the map.
* Turns ("individual topics") sit in a small disc around their session's dot, arranged
  by their own embeddings; sessions with many turns also get sub-topics.
"""

from __future__ import annotations

import logging
import math
import sqlite3
import time

import numpy as np
import orjson

from .config import Config
from .labeler import Labeler, ctfidf_keywords

log = logging.getLogger(__name__)

WORLD = 1000.0


def _session_vectors(conn: sqlite3.Connection, tag: str):
    from .titler import EFFECTIVE_TITLE

    rows = conn.execute(
        f"""SELECT g.session_id, g.text, e.dim, e.vec, {EFFECTIVE_TITLE} FROM segments g
           JOIN embeddings e ON e.segment_id = g.id AND e.model = ?
           JOIN sessions s ON s.id = g.session_id
           WHERE g.idx = -1 AND s.hidden = 0 AND s.n_messages > 0""",
        (tag,),
    ).fetchall()
    if not rows:
        return [], np.zeros((0, 0), np.float32), [], []
    sids = [r[0] for r in rows]
    dim = rows[0][2]
    mat = np.frombuffer(b"".join(r[3] for r in rows), dtype=np.float16).reshape(len(rows), dim).astype(np.float32)
    texts = [r[1] or "" for r in rows]
    titles = [r[4] or "" for r in rows]
    return sids, mat, texts, titles


def _levels(n: int) -> list[int]:
    k = int(min(16, max(6, round(math.sqrt(n) / 4))))
    ks = []
    while k < n / 3 and len(ks) < 6:
        ks.append(k)
        k = int(round(k * 3.2))
    return ks or [max(1, min(n, 4))]


def _knn_init(vecs: np.ndarray, known_idx: np.ndarray, known_xy: np.ndarray, rows: np.ndarray, k: int = 5):
    sims = vecs[rows] @ vecs[known_idx].T
    top = np.argsort(-sims, axis=1)[:, :k]
    out = np.zeros((len(rows), 2), np.float32)
    for i, nb in enumerate(top):
        w = np.maximum(sims[i, nb], 1e-3) ** 4
        out[i] = (known_xy[nb] * w[:, None]).sum(0) / w.sum()
    return out


def _layout(sids: list[str], vecs: np.ndarray, prev: dict[str, tuple[float, float]]) -> np.ndarray:
    import warnings

    import umap

    warnings.filterwarnings("ignore", message="n_jobs value")

    n = len(sids)
    init = "spectral"
    known = np.array([i for i, s in enumerate(sids) if s in prev], dtype=int)
    if len(known) >= max(10, n // 3):
        arr = np.zeros((n, 2), np.float32)
        known_xy = np.array([prev[sids[i]] for i in known], np.float32)
        arr[known] = known_xy
        unknown = np.array([i for i in range(n) if sids[i] not in prev], dtype=int)
        if len(unknown):
            rng = np.random.default_rng(0)
            arr[unknown] = _knn_init(vecs, known, known_xy, unknown) + rng.normal(0, 0.05, (len(unknown), 2))
        init = arr
    reducer = umap.UMAP(
        n_neighbors=min(15, n - 1), min_dist=0.1, spread=1.2, metric="cosine",
        random_state=42, init=init, n_epochs=300 if isinstance(init, np.ndarray) else None,
    )
    return reducer.fit_transform(vecs).astype(np.float32)


def _to_world(u: np.ndarray) -> np.ndarray:
    lo = u.min(0)
    hi = u.max(0)
    span = float(max(hi - lo)) or 1.0
    centre = (lo + hi) / 2
    return ((u - centre) / span * (WORLD * 0.92) + WORLD / 2).astype(np.float32)


def _segment_layout(centre: np.ndarray, radius: float, vecs: np.ndarray) -> np.ndarray:
    """Spread a session's turns evenly in a disc, keeping similar turns at similar angles."""
    m = len(vecs)
    if m == 1:
        return centre[None, :] + np.array([[radius * 0.55, 0]], np.float32)
    c = vecs - vecs.mean(0)
    try:
        u, s, _ = np.linalg.svd(c, full_matrices=False)
        pc = u[:, :2] * s[:2]
    except np.linalg.LinAlgError:
        pc = np.zeros((m, 2))
    if pc.shape[1] < 2:
        pc = np.pad(pc, ((0, 0), (0, 2 - pc.shape[1])))
    ang = np.arctan2(pc[:, 1], pc[:, 0])
    dist = np.linalg.norm(pc, axis=1)
    order = np.argsort(dist)
    r = np.empty(m)
    r[order] = np.sqrt((np.arange(m) + 0.6) / m)
    pos = np.stack([np.cos(ang) * r, np.sin(ang) * r], axis=1) * radius
    return (centre[None, :] + pos).astype(np.float32)


def build_map(conn: sqlite3.Connection, cfg: Config) -> bool:
    from .embedder import embedding_tag

    t0 = time.time()
    tag = embedding_tag(cfg)
    sids, vecs, texts, titles = _session_vectors(conn, tag)
    n = len(sids)
    if n < 12:
        log.info("map: only %d embedded sessions; skipping", n)
        return False
    prev = {r[0]: (r[1], r[2]) for r in conn.execute(
        "SELECT session_id, ux, uy FROM map_sessions WHERE ux IS NOT NULL")}
    u = _layout(sids, vecs, prev)
    xy = _to_world(u)
    log.info("map: layout of %d sessions in %.1fs", n, time.time() - t0)

    # -- nested topics -----------------------------------------------------------------
    from scipy.cluster.hierarchy import fcluster, linkage

    z = linkage(xy.astype(np.float64), method="ward")
    ks = _levels(n)
    cuts = [fcluster(z, k, criterion="maxclust") for k in ks]
    topics: list[dict] = []
    tid_of: list[dict[int, int]] = []
    next_id = 1
    for level, cut in enumerate(cuts):
        mapping: dict[int, int] = {}
        for c in sorted(set(cut.tolist())):
            members = np.where(cut == c)[0]
            centre = xy[members].mean(0)
            d = np.linalg.norm(xy[members] - centre, axis=1)
            radius = float(max(np.percentile(d, 90) * 1.15, 3.0 + 6.0 / (level + 1)))
            parent = None
            if level > 0:
                parent = tid_of[level - 1][int(cuts[level - 1][members[0]])]
            mean_vec = vecs[members].mean(0)
            rep = members[np.argsort(-(vecs[members] @ mean_vec))]
            topics.append({"id": next_id, "level": level, "parent_id": parent, "members": members,
                           "x": float(centre[0]), "y": float(centre[1]), "radius": radius,
                           "size": int(len(members)), "rep": rep})
            mapping[int(c)] = next_id
            next_id += 1
        tid_of.append(mapping)
    by_id = {t["id"]: t for t in topics}

    # Keywords per level (c-TF-IDF across the clusters of that level), then names.
    docs_all = [f"{titles[i]}\n{texts[i][:900]}" for i in range(n)]
    for level in range(len(cuts)):
        lvl = [t for t in topics if t["level"] == level]
        kws = ctfidf_keywords(["\n".join(docs_all[i] for i in t["members"]) for t in lvl])
        for t, kw in zip(lvl, kws):
            t["keywords"] = kw
    labeler = Labeler(cfg, conn)
    try:
        # Name bottom-up: the finest topics from their sessions, every broader topic from
        # the names of the topics it contains.
        children: dict[int, list[dict]] = {}
        for t in topics:
            if t["parent_id"]:
                children.setdefault(t["parent_id"], []).append(t)
        deepest = len(cuts) - 1
        for level in range(deepest, -1, -1):
            groups = []
            for t in (t for t in topics if t["level"] == level):
                kids = children.get(t["id"], [])
                if len(kids) == 1 and kids[0]["size"] == t["size"]:
                    continue  # same members as its only child; reuse that name below
                seen, rep_titles = set(), []
                for i in t["rep"]:
                    tt = titles[i].strip()
                    if tt and tt.lower() not in seen:
                        seen.add(tt.lower())
                        rep_titles.append(tt)
                    if len(rep_titles) >= (10 if not kids else 5):
                        break
                groups.append({
                    "id": t["id"], "sig": Labeler.signature(level, [sids[i] for i in t["members"]]),
                    "titles": rep_titles, "keywords": t["keywords"], "level": level,
                    "children": [(k["label"], k["size"]) for k in sorted(kids, key=lambda k: -k["size"])][:12],
                })
            names = labeler.label_groups(groups, "topic")
            for t in (t for t in topics if t["level"] == level):
                if t["id"] in names:
                    t["label"] = names[t["id"]]
                else:
                    t["label"] = children[t["id"]][0]["label"]
        _disambiguate(topics, titles, sids, labeler)
        _narrow_children(topics, by_id, titles, sids, labeler)
        _disambiguate(topics, titles, sids, labeler)  # narrowing can create new repeats
        _dedupe_by_keyword(topics)
        log.info("map: %d topics over %d levels (%d label calls)", len(topics), len(cuts), labeler.calls)

        # -- turns around each session ---------------------------------------------------
        seg_rows = conn.execute(
            """SELECT g.id, g.session_id, g.label, e.dim, e.vec FROM segments g
               JOIN embeddings e ON e.segment_id = g.id AND e.model = ?
               JOIN sessions s ON s.id = g.session_id
               WHERE g.idx >= 0 AND s.hidden = 0 ORDER BY g.session_id, g.idx""",
            (tag,),
        ).fetchall()
        index_of = {s: i for i, s in enumerate(sids)}
        nn_dist = _nearest_distances(xy)
        per_session: dict[str, list] = {}
        for r in seg_rows:
            if r[1] in index_of:
                per_session.setdefault(r[1], []).append(r)
        seg_out, sub_out, sub_groups = [], [], []
        from sklearn.cluster import KMeans

        for sid, rows in per_session.items():
            i = index_of[sid]
            sv = np.frombuffer(b"".join(r[4] for r in rows), dtype=np.float16).reshape(len(rows), rows[0][3]).astype(np.float32)
            radius = float(np.clip(nn_dist[i] * 0.42, 1.2, 14.0))
            pos = _segment_layout(xy[i], radius, sv)
            sub = np.zeros(len(rows), dtype=int)
            if len(rows) >= 6:
                k = int(min(8, max(2, round(math.sqrt(len(rows) / 2)))))
                sub = KMeans(n_clusters=k, n_init=3, random_state=0).fit_predict(sv)
                for c in range(k):
                    mem = np.where(sub == c)[0]
                    if not len(mem):
                        continue
                    centre = pos[mem].mean(0)
                    mean = sv[mem].mean(0)
                    rep = mem[np.argsort(-(sv[mem] @ mean))]
                    sub_out.append({"session_id": sid, "idx": c, "x": float(centre[0]), "y": float(centre[1]),
                                    "size": int(len(mem)), "label": rows[rep[0]][2] or ""})
                    sub_groups.append({"id": len(sub_out) - 1,
                                       "sig": Labeler.signature(100, [sid] + [str(rows[j][0]) for j in mem]),
                                       "titles": [rows[j][2] for j in rep[:8] if rows[j][2]], "keywords": [],
                                       "parent": titles[i][:80]})
            for j, r in enumerate(rows):
                seg_out.append((r[0], sid, float(pos[j][0]), float(pos[j][1]), int(sub[j])))
        if sub_groups:
            names = labeler.label_groups(sub_groups, "subtopic")
            for g in sub_groups:
                if names.get(g["id"]):
                    sub_out[g["id"]]["label"] = names[g["id"]]
    finally:
        labeler.close()

    # -- edges ----------------------------------------------------------------------------
    edges = []
    on_map = set(sids)
    for r in conn.execute(
        "SELECT id, parent_id, relation FROM sessions WHERE parent_id IS NOT NULL AND hidden=0"
    ):
        if r[0] in on_map and r[1] in on_map:
            edges.append((r[1], r[0], r[2] or "subagent", 1.0))
    sims = vecs @ vecs.T
    np.fill_diagonal(sims, -1)
    k = min(3, n - 1)
    top = np.argpartition(-sims, k, axis=1)[:, :k]
    tops = [set(row.tolist()) for row in top]
    for i in range(n):
        for j in tops[i]:
            if i < j and i in tops[j]:
                edges.append((sids[i], sids[j], "similar", float(sims[i, j])))

    # -- write ------------------------------------------------------------------------------
    path_of = []
    for i in range(n):
        path_of.append([tid_of[level][int(cuts[level][i])] for level in range(len(cuts))])
    conn.execute("BEGIN IMMEDIATE")
    try:
        conn.execute("DELETE FROM map_sessions")
        conn.executemany(
            "INSERT INTO map_sessions(session_id, x, y, ux, uy, topic_path) VALUES (?,?,?,?,?,?)",
            [(sids[i], float(xy[i][0]), float(xy[i][1]), float(u[i][0]), float(u[i][1]),
              orjson.dumps(path_of[i]).decode()) for i in range(n)],
        )
        conn.execute("DELETE FROM topics")
        conn.executemany(
            "INSERT INTO topics(id, level, parent_id, label, keywords, x, y, radius, size, same_as_parent) "
            "VALUES (?,?,?,?,?,?,?,?,?,?)",
            [(t["id"], t["level"], t["parent_id"], t.get("label"), orjson.dumps(t.get("keywords", [])).decode(),
              t["x"], t["y"], t["radius"], t["size"], 1 if t.get("same_as_parent") else 0) for t in topics],
        )
        conn.execute("DELETE FROM map_segments")
        conn.executemany("INSERT INTO map_segments(segment_id, session_id, x, y, subtopic) VALUES (?,?,?,?,?)", seg_out)
        conn.execute("DELETE FROM session_subtopics")
        conn.executemany(
            "INSERT INTO session_subtopics(session_id, idx, label, x, y, size) VALUES (?,?,?,?,?,?)",
            [(s["session_id"], s["idx"], s["label"], s["x"], s["y"], s["size"]) for s in sub_out],
        )
        conn.execute("DELETE FROM map_edges")
        conn.executemany("INSERT OR IGNORE INTO map_edges(src, dst, kind, weight) VALUES (?,?,?,?)", edges)
        conn.execute("INSERT INTO meta(key, value) VALUES ('map_tag', ?) "
                     "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (tag,))
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    log.info("map: built in %.1fs (%d sessions, %d topics, %d turns, %d edges)",
             time.time() - t0, n, len(topics), len(seg_out), len(edges))
    return True


def _disambiguate(topics: list[dict], titles: list[str], sids: list[str], labeler: Labeler) -> None:
    """Give topics that ended up with the same name at the same level distinct names."""
    from collections import defaultdict

    dupes: dict[tuple[int, str], list[dict]] = defaultdict(list)
    for t in topics:
        if t.get("same_as_parent"):
            continue  # carries its parent's name on purpose and is never shown
        dupes[(t["level"], (t.get("label") or "").strip().lower())].append(t)
    sets = [ts for ts in dupes.values() if len(ts) > 1]
    for ts in sets:
        groups = []
        for t in ts:
            seen, rep = set(), []
            for i in t["rep"]:
                tt = titles[i].strip()
                if tt and tt.lower() not in seen:
                    seen.add(tt.lower())
                    rep.append(tt)
                if len(rep) >= 6:
                    break
            groups.append({"id": t["id"], "sig": "d:" + Labeler.signature(t["level"], [sids[i] for i in t["members"]]),
                           "titles": rep, "keywords": t.get("keywords") or [], "shared": t["label"]})
        names = labeler.label_groups(groups, "distinct")
        used = set()
        for t in ts:
            name = names.get(t["id"])
            if name and name.lower() not in used:
                t["label"] = name
                used.add(name.lower())


def _dedupe_by_keyword(topics: list[dict]) -> None:
    """Last resort for names still repeated within a level: add a distinctive keyword."""
    from collections import defaultdict

    seen: dict[tuple[int, str], list[dict]] = defaultdict(list)
    for t in topics:
        if not t.get("same_as_parent"):
            seen[(t["level"], (t.get("label") or "").strip().lower())].append(t)
    for ts in seen.values():
        for t in sorted(ts, key=lambda t: -t["size"])[1:]:
            name = (t.get("label") or "").lower()
            kw = next((k for k in t.get("keywords") or []
                       if all(len(w) >= 3 and w.lower() not in name for w in k.split())), None)
            t["label"] = f"{t['label']} ({kw})" if kw else f"{t['label']} ({t['size']} sessions)"


def _narrow_children(topics: list[dict], by_id: dict, titles: list[str], sids: list[str],
                     labeler: Labeler) -> None:
    """Deal with sub-topics that carry their parent's name.

    A sub-topic with exactly the parent's sessions is the same cluster one level down
    (it doesn't split further); it is flagged so the UI shows no new label for it. Any other
    sub-topic that ended up with its parent's name is renamed to something narrower.
    """
    rename = []
    for t in sorted(topics, key=lambda t: t["level"]):
        p = by_id.get(t["parent_id"]) if t["parent_id"] else None
        if p is None:
            continue
        if t["size"] == p["size"]:
            t["same_as_parent"] = True
            t["label"] = p["label"]
        elif (t.get("label") or "").strip().lower() == (p.get("label") or "").strip().lower():
            rename.append((t, p))
    if not rename:
        return
    groups = []
    for t, p in rename:
        seen, rep = set(), []
        for i in t["rep"]:
            tt = titles[i].strip()
            if tt and tt.lower() not in seen:
                seen.add(tt.lower())
                rep.append(tt)
            if len(rep) >= 6:
                break
        groups.append({"id": t["id"], "sig": "n:" + Labeler.signature(t["level"], [sids[i] for i in t["members"]]),
                       "titles": rep, "keywords": t.get("keywords") or [], "parent": p["label"]})
    names = labeler.label_groups(groups, "narrower")
    for t, p in rename:
        name = names.get(t["id"])
        if name and name.strip().lower() != p["label"].strip().lower():
            t["label"] = name
        else:
            # Still the parent's name: add the sub-topic's most distinctive keyword.
            extra = next((k for k in t.get("keywords") or [] if k.lower() not in p["label"].lower()), None)
            if extra:
                t["label"] = f"{p['label']}: {extra}"


def _nearest_distances(xy: np.ndarray) -> np.ndarray:
    from sklearn.neighbors import NearestNeighbors

    nn = NearestNeighbors(n_neighbors=2).fit(xy)
    d, _ = nn.kneighbors(xy)
    return d[:, 1]


def place_new_sessions(conn: sqlite3.Connection, cfg: Config) -> int:
    """Put sessions embedded since the last rebuild next to their nearest mapped neighbours."""
    from .embedder import embedding_tag

    tag = embedding_tag(cfg)
    sids, vecs, _, _ = _session_vectors(conn, tag)
    if not sids:
        return 0
    mapped = {r[0]: (r[1], r[2], r[3], r[4], r[5]) for r in conn.execute(
        "SELECT session_id, x, y, ux, uy, topic_path FROM map_sessions")}
    known = np.array([i for i, s in enumerate(sids) if s in mapped], dtype=int)
    new = np.array([i for i, s in enumerate(sids) if s not in mapped], dtype=int)
    if not len(new) or len(known) < 5:
        return 0
    known_xy = np.array([mapped[sids[i]][:2] for i in known], np.float32)
    known_u = np.array([mapped[sids[i]][2:4] for i in known], np.float32)
    rng = np.random.default_rng(len(mapped))
    xy = _knn_init(vecs, known, known_xy, new) + rng.normal(0, 2.0, (len(new), 2)).astype(np.float32)
    uu = _knn_init(vecs, known, known_u, new)
    nearest = known[np.argmax(vecs[new] @ vecs[known].T, axis=1)]
    conn.execute("BEGIN IMMEDIATE")
    try:
        for j, i in enumerate(new):
            conn.execute(
                "INSERT OR REPLACE INTO map_sessions(session_id, x, y, ux, uy, topic_path) VALUES (?,?,?,?,?,?)",
                (sids[i], float(xy[j][0]), float(xy[j][1]), float(uu[j][0]), float(uu[j][1]),
                 mapped[sids[nearest[j]]][4]),
            )
            rows = conn.execute(
                "SELECT g.id, e.dim, e.vec FROM segments g JOIN embeddings e ON e.segment_id=g.id AND e.model=? "
                "WHERE g.session_id=? AND g.idx>=0 ORDER BY g.idx", (tag, sids[i])).fetchall()
            if rows:
                sv = np.frombuffer(b"".join(r[2] for r in rows), dtype=np.float16).reshape(len(rows), rows[0][1]).astype(np.float32)
                pos = _segment_layout(xy[j], 4.0, sv)
                for r, p in zip(rows, pos):
                    conn.execute("INSERT OR REPLACE INTO map_segments(segment_id, session_id, x, y, subtopic) "
                                 "VALUES (?,?,?,?,0)", (r[0], sids[i], float(p[0]), float(p[1])))
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    return len(new)
