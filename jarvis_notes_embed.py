"""JOB 3: Local semantic notes sidecar + Reciprocal Rank Fusion hybrid search.

- Reads knowledge.db strictly READ-ONLY (?mode=ro). Never modifies knowledge.db.
- Stores embeddings in a separate SQLite sidecar (notes_vectors.sqlite).
- Uses local Ollama /api/embed (nomic-embed-text, keep_alive='30s'), 1 request at a time.
- Enforces >= 1200 MiB free VRAM via nvidia-smi between batches / before query embed.
- Never prints or logs note text. Falls back silently to keyword BM25 on error/staleness/VRAM.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sqlite3
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

import jarvis_notes

logger = logging.getLogger("jarvis_notes_embed")

DEFAULT_EMBED_MODEL = "nomic-embed-text"
DEFAULT_KEEP_ALIVE = "30s"
DEFAULT_SIDECAR_PATH = Path.home() / ".openjarvis" / "notes_vectors.sqlite"
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
MIN_FREE_VRAM_MIB = 1200
DEFAULT_BATCH_SIZE = 8
MAX_EMBED_CHARS = 2000

_BUILD_LOCK = threading.Lock()


def free_vram_mb() -> Optional[int]:
    """Return free GPU VRAM in MiB via read-only nvidia-smi, or None if unavailable."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            text=True,
            timeout=4,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).strip()
        return int(round(float(out.splitlines()[0].strip())))
    except Exception:
        return None


def _ro_connect(path: Path) -> sqlite3.Connection:
    uri = f"file:///{path.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def _init_sidecar(sidecar_path: Path) -> sqlite3.Connection:
    sidecar_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(sidecar_path), check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS chunk_vectors (
            chunk_id TEXT PRIMARY KEY,
            doc_id TEXT NOT NULL,
            title TEXT NOT NULL,
            content_hash TEXT NOT NULL,
            dim INTEGER NOT NULL,
            vec BLOB NOT NULL,
            updated_at REAL NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        )
        """
    )
    conn.commit()
    return conn


def _hash_text(text: str) -> str:
    return hashlib.sha256(str(text or "").encode("utf-8", errors="replace")).hexdigest()


def _resolve_title(raw_title: Any, metadata_raw: Any, source_id: Any, doc_id: Any) -> str:
    title = str(raw_title or "").strip()
    if title:
        return title
    if metadata_raw:
        try:
            meta = json.loads(str(metadata_raw))
            if isinstance(meta, dict) and meta.get("title"):
                return str(meta["title"]).strip()
        except Exception:
            pass
    src = str(source_id or doc_id or "")
    return Path(src.split(":", 1)[-1]).stem or "Untitled note"


def _embed_ollama(
    texts: Sequence[str],
    *,
    model: str = DEFAULT_EMBED_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    keep_alive: str = DEFAULT_KEEP_ALIVE,
    timeout: int = 45,
) -> List[List[float]]:
    payload = {
        "model": model,
        "input": [str(t)[:MAX_EMBED_CHARS] for t in texts],
        "keep_alive": keep_alive,
    }
    req = urllib.request.Request(
        ollama_url.rstrip("/") + "/api/embed",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    embs = data.get("embeddings")
    if not isinstance(embs, list) or len(embs) != len(texts):
        raise RuntimeError("Unexpected Ollama /api/embed response shape")
    return embs


def build_sidecar(
    db_path: Path = jarvis_notes.KNOWLEDGE_DB_PATH,
    sidecar_path: Path = DEFAULT_SIDECAR_PATH,
    *,
    model: str = DEFAULT_EMBED_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    keep_alive: str = DEFAULT_KEEP_ALIVE,
    batch_size: int = DEFAULT_BATCH_SIZE,
    min_free_vram_mb: int = MIN_FREE_VRAM_MIB,
    source: str = "obsidian",
    embed_fn: Optional[Callable[[Sequence[str]], List[List[float]]]] = None,
    vram_fn: Optional[Callable[[], Optional[int]]] = None,
) -> Dict[str, Any]:
    """Read chunks read-only from knowledge.db and write vectors to separate sidecar SQLite."""
    db_p = Path(db_path).expanduser()
    sc_p = Path(sidecar_path).expanduser()
    if not db_p.is_file():
        return {"ok": False, "reason": "no_db", "message": f"Knowledge DB not found: {db_p}"}

    if not _BUILD_LOCK.acquire(blocking=False):
        return {"ok": False, "reason": "busy", "message": "A vector build is already running."}

    started = time.perf_counter()
    vram_probe = vram_fn or free_vram_mb
    embedder = embed_fn or (
        lambda batch: _embed_ollama(
            batch, model=model, ollama_url=ollama_url, keep_alive=keep_alive
        )
    )
    min_vram = int(min_free_vram_mb)
    vram_samples: List[int] = []

    try:
        # 1. Read active chunks read-only (never log or print text)
        kb_conn = _ro_connect(db_p)
        try:
            where = "WHERE deleted_at IS NULL AND source = ?" if source else "WHERE deleted_at IS NULL"
            params = (source,) if source else ()
            rows = kb_conn.execute(
                f"SELECT id, doc_id, title, source_id, content, metadata FROM knowledge_chunks {where}",
                params,
            ).fetchall()
        finally:
            kb_conn.close()

        chunks: List[Dict[str, str]] = []
        active_ids: set[str] = set()
        for r in rows:
            txt = str(r["content"] or "").strip()
            if not txt:
                continue
            cid = str(r["id"])
            active_ids.add(cid)
            chunks.append(
                {
                    "id": cid,
                    "doc_id": str(r["doc_id"]),
                    "title": _resolve_title(r["title"], r["metadata"], r["source_id"], r["doc_id"]),
                    "content": txt,
                    "hash": _hash_text(txt),
                }
            )

        sc_conn = _init_sidecar(sc_p)
        try:
            existing = {
                row[0]: row[1]
                for row in sc_conn.execute("SELECT chunk_id, content_hash FROM chunk_vectors").fetchall()
            }
            # Prune removed chunks from sidecar
            stale_ids = [cid for cid in existing if cid not in active_ids]
            if stale_ids:
                sc_conn.executemany(
                    "DELETE FROM chunk_vectors WHERE chunk_id = ?",
                    [(cid,) for cid in stale_ids],
                )
                sc_conn.commit()

            to_embed = [c for c in chunks if existing.get(c["id"]) != c["hash"]]
            embedded_count = 0
            dim = 0
            bs = max(1, min(16, int(batch_size)))

            for i in range(0, len(to_embed), bs):
                # Enforce VRAM guard between every batch (pause & retry before giving up)
                v_now = vram_probe()
                if v_now is not None:
                    vram_samples.append(v_now)
                    retries = 0
                    while v_now is not None and v_now < min_vram and retries < 3:
                        time.sleep(1.5)
                        v_now = vram_probe()
                        retries += 1
                    if v_now is not None and v_now < min_vram:
                        return {
                            "ok": False,
                            "reason": "low_vram",
                            "embedded": embedded_count,
                            "total": len(chunks),
                            "min_free_vram_mb": min(vram_samples) if vram_samples else v_now,
                            "message": f"Stopped embedding: free VRAM ({v_now} MiB) below {min_vram} MiB guard.",
                        }

                batch = to_embed[i : i + bs]
                vecs = embedder([c["content"] for c in batch])
                v_after = vram_probe()
                if v_after is not None:
                    vram_samples.append(v_after)

                now_ts = time.time()
                up_rows = []
                for c, raw_vec in zip(batch, vecs):
                    arr = np.asarray(raw_vec, dtype=np.float32)
                    norm = float(np.linalg.norm(arr))
                    if norm > 0.0:
                        arr = arr / norm
                    dim = int(arr.size)
                    up_rows.append(
                        (
                            c["id"],
                            c["doc_id"],
                            c["title"],
                            c["hash"],
                            dim,
                            arr.tobytes(),
                            now_ts,
                        )
                    )
                sc_conn.executemany(
                    """
                    INSERT INTO chunk_vectors (chunk_id, doc_id, title, content_hash, dim, vec, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(chunk_id) DO UPDATE SET
                        doc_id=excluded.doc_id,
                        title=excluded.title,
                        content_hash=excluded.content_hash,
                        dim=excluded.dim,
                        vec=excluded.vec,
                        updated_at=excluded.updated_at
                    """,
                    up_rows,
                )
                sc_conn.commit()
                embedded_count += len(up_rows)

            if dim == 0:
                row_dim = sc_conn.execute("SELECT dim FROM chunk_vectors LIMIT 1").fetchone()
                if row_dim:
                    dim = int(row_dim[0])
            meta_items = [
                ("model", str(model)),
                ("source_count", str(len(chunks))),
                ("dim", str(dim)),
                ("built_at", str(time.time())),
                ("source_db_mtime", str(db_p.stat().st_mtime)),
            ]
            sc_conn.executemany(
                "INSERT INTO meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                meta_items,
            )
            sc_conn.commit()
        finally:
            sc_conn.close()

        elapsed_s = round(time.perf_counter() - started, 3)
        min_vram_seen = min(vram_samples) if vram_samples else vram_probe()
        return {
            "ok": True,
            "total_chunks": len(chunks),
            "embedded": embedded_count,
            "reused": len(chunks) - embedded_count,
            "removed": len(stale_ids),
            "dim": dim,
            "elapsed_s": elapsed_s,
            "min_free_vram_mb": min_vram_seen,
            "sidecar": str(sc_p),
            "message": f"Sidecar ready: {len(chunks)} chunks ({embedded_count} embedded) in {elapsed_s:.2f}s.",
        }
    except Exception as exc:
        logger.warning("Semantic notes sidecar build failed (%s).", exc)
        return {"ok": False, "reason": "error", "message": f"Build failed: {exc}"}
    finally:
        _BUILD_LOCK.release()


def sidecar_status(
    db_path: Path = jarvis_notes.KNOWLEDGE_DB_PATH,
    sidecar_path: Path = DEFAULT_SIDECAR_PATH,
    *,
    source: str = "obsidian",
) -> Dict[str, Any]:
    db_p = Path(db_path).expanduser()
    sc_p = Path(sidecar_path).expanduser()
    kb = jarvis_notes.knowledge_stats(db_p, source=source) if db_p.is_file() else {"exists": 0, "notes": 0, "chunks": 0}
    if not sc_p.is_file():
        return {
            "exists": False,
            "stale": True,
            "vector_count": 0,
            "kb_chunks": int(kb.get("chunks", 0)),
            "model": "",
            "dim": 0,
            "free_vram_mb": free_vram_mb(),
            "sidecar": str(sc_p),
        }
    try:
        conn = _ro_connect(sc_p)
        try:
            cnt = int(conn.execute("SELECT count(*) FROM chunk_vectors").fetchone()[0])
            meta_rows = {r["key"]: r["value"] for r in conn.execute("SELECT key, value FROM meta").fetchall()}
        finally:
            conn.close()
        stale = (cnt == 0) or (int(kb.get("chunks", 0)) != cnt)
        return {
            "exists": True,
            "stale": stale,
            "vector_count": cnt,
            "kb_chunks": int(kb.get("chunks", 0)),
            "model": meta_rows.get("model", ""),
            "dim": int(meta_rows.get("dim", 0) or 0),
            "free_vram_mb": free_vram_mb(),
            "sidecar": str(sc_p),
        }
    except Exception as exc:
        return {
            "exists": True,
            "stale": True,
            "error": str(exc),
            "vector_count": 0,
            "kb_chunks": int(kb.get("chunks", 0)),
            "free_vram_mb": free_vram_mb(),
            "sidecar": str(sc_p),
        }


def search_notes_hybrid(
    query: str,
    config: Dict[str, Any],
    *,
    db_path: Optional[Path] = None,
    sidecar_path: Optional[Path] = None,
    source: str = "obsidian",
    embed_fn: Optional[Callable[[Sequence[str]], List[List[float]]]] = None,
    vram_fn: Optional[Callable[[], Optional[int]]] = None,
) -> Dict[str, Any]:
    """Hybrid BM25 + semantic vector RRF search with silent keyword fallback."""
    started = time.perf_counter()
    db_p = Path(db_path or config.get("notes_db_path") or jarvis_notes.KNOWLEDGE_DB_PATH).expanduser()
    sc_p = Path(sidecar_path or config.get("notes_vectors_path") or DEFAULT_SIDECAR_PATH).expanduser()
    max_chunks = max(1, int(config.get("notes_max_chunks", 4) or 4))
    max_chars = max(200, int(config.get("notes_max_chars", 3000) or 3000))
    model = str(config.get("notes_embed_model") or DEFAULT_EMBED_MODEL)
    ollama_url = str(config.get("ollama_url") or DEFAULT_OLLAMA_URL)

    # Always obtain keyword BM25 baseline first
    kw_res = jarvis_notes.search_notes(
        query, db_p, max_chunks=max_chunks, max_chars=max_chars, source=source
    )

    if not config.get("notes_semantic", True):
        out = dict(kw_res)
        out["mode"] = "keyword"
        out["fallback_reason"] = "disabled"
        return out

    if not sc_p.is_file() or not db_p.is_file():
        out = dict(kw_res)
        out["mode"] = "keyword (fallback)"
        out["fallback_reason"] = "sidecar_missing"
        return out

    st = sidecar_status(db_p, sc_p, source=source)
    if st.get("stale") or st.get("vector_count", 0) == 0:
        out = dict(kw_res)
        out["mode"] = "keyword (fallback)"
        out["fallback_reason"] = "sidecar_stale"
        return out

    v_probe = vram_fn or free_vram_mb
    v_free = v_probe()
    min_vram = int(config.get("notes_semantic_min_free_vram_mb", MIN_FREE_VRAM_MIB) or MIN_FREE_VRAM_MIB)
    if v_free is not None and v_free < min_vram:
        out = dict(kw_res)
        out["mode"] = "keyword (fallback)"
        out["fallback_reason"] = "low_vram"
        return out

    embedder = embed_fn or (
        lambda batch: _embed_ollama(
            batch, model=model, ollama_url=ollama_url, keep_alive=DEFAULT_KEEP_ALIVE
        )
    )

    try:
        q_vecs = embedder([query])
        q_arr = np.asarray(q_vecs[0], dtype=np.float32)
        q_norm = float(np.linalg.norm(q_arr))
        if q_norm <= 0.0:
            raise ValueError("Zero norm query embedding")
        q_arr = q_arr / q_norm

        sc_conn = _ro_connect(sc_p)
        try:
            v_rows = sc_conn.execute(
                "SELECT chunk_id, doc_id, title, dim, vec FROM chunk_vectors"
            ).fetchall()
        finally:
            sc_conn.close()

        valid_ids: List[str] = []
        valid_titles: List[str] = []
        valid_docs: List[str] = []
        vecs_list: List[np.ndarray] = []
        for vr in v_rows:
            if int(vr["dim"]) != q_arr.size:
                continue
            arr = np.frombuffer(vr["vec"], dtype=np.float32)
            if arr.size != q_arr.size:
                continue
            valid_ids.append(str(vr["chunk_id"]))
            valid_titles.append(str(vr["title"]))
            valid_docs.append(str(vr["doc_id"]))
            vecs_list.append(arr)

        if not vecs_list:
            raise ValueError("No compatible vectors in sidecar")

        mat = np.vstack(vecs_list)
        sims = mat @ q_arr
        top_k = min(len(valid_ids), max(max_chunks * 3, 12))
        top_idx = np.argsort(-sims)[:top_k]

        # Cosine threshold to avoid returning random chunks when nothing relates at all
        vec_ranks: Dict[str, int] = {}
        vec_sims: Dict[str, float] = {}
        for rank_i, row_idx in enumerate(top_idx, 1):
            sim_val = float(sims[int(row_idx)])
            cid = valid_ids[int(row_idx)]
            if sim_val >= 0.40:
                vec_ranks[cid] = rank_i
                vec_sims[cid] = sim_val

        # Also gather broader keyword candidates for RRF
        kw_broad = jarvis_notes.search_notes(
            query, db_p, max_chunks=max(max_chunks * 3, 12), max_chars=max_chars * 2, source=source
        )
        kw_chunks_map: Dict[str, Dict[str, Any]] = {}
        kw_ranks: Dict[str, int] = {}
        for r_k, ch in enumerate(kw_broad.get("chunks", []), 1):
            cid = str(ch["id"])
            kw_ranks[cid] = r_k
            kw_chunks_map[cid] = ch

        all_cids = set(kw_ranks) | set(vec_ranks)
        if not all_cids:
            elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
            return {
                "found": False,
                "chunks": [],
                "titles": [],
                "elapsed_ms": elapsed_ms,
                "reason": "no_match",
                "mode": "hybrid",
                "fallback_reason": "",
            }

        rrf_scores: List[Tuple[float, str]] = []
        k_const = 60.0
        for cid in all_cids:
            s = 0.0
            if cid in kw_ranks:
                s += 1.0 / (k_const + kw_ranks[cid])
            if cid in vec_ranks:
                s += 1.0 / (k_const + vec_ranks[cid])
            rrf_scores.append((s, cid))
        rrf_scores.sort(key=lambda t: t[0], reverse=True)

        # Fetch missing chunk text read-only from knowledge.db
        need_cids = [cid for _, cid in rrf_scores[: max_chunks * 2] if cid not in kw_chunks_map]
        if need_cids:
            kb_conn = _ro_connect(db_p)
            try:
                placeholders = ",".join("?" for _ in need_cids)
                f_rows = kb_conn.execute(
                    f"SELECT id, doc_id, title, source_id, content, metadata, chunk_index "
                    f"FROM knowledge_chunks WHERE deleted_at IS NULL AND id IN ({placeholders})",
                    need_cids,
                ).fetchall()
                for r in f_rows:
                    cid = str(r["id"])
                    kw_chunks_map[cid] = {
                        "id": cid,
                        "doc_id": str(r["doc_id"]),
                        "title": _resolve_title(r["title"], r["metadata"], r["source_id"], r["doc_id"]),
                        "content": str(r["content"] or "").strip(),
                        "chunk_index": int(r["chunk_index"] or 0),
                        "score": vec_sims.get(cid, 0.0),
                    }
            finally:
                kb_conn.close()

        selected: List[Dict[str, Any]] = []
        titles: List[str] = []
        seen_titles: set[str] = set()
        used_chars = 0
        for rrf_s, cid in rrf_scores:
            if len(selected) >= max_chunks:
                break
            item = kw_chunks_map.get(cid)
            if not item or not item.get("content"):
                continue
            remaining = max_chars - used_chars
            if remaining <= 40:
                break
            snippet = item["content"]
            if len(snippet) > remaining:
                snippet = snippet[:remaining].rstrip() + "..."
            copy_item = dict(item)
            copy_item["content"] = snippet
            copy_item["rrf_score"] = round(rrf_s, 6)
            selected.append(copy_item)
            used_chars += len(snippet)
            tk = copy_item["title"].lower()
            if tk not in seen_titles:
                seen_titles.add(tk)
                titles.append(copy_item["title"])

        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        return {
            "found": bool(selected),
            "chunks": selected,
            "titles": titles,
            "elapsed_ms": elapsed_ms,
            "reason": "ok" if selected else "no_match",
            "mode": "hybrid",
            "fallback_reason": "",
        }
    except Exception as exc:
        logger.debug("Semantic notes fallback to keyword (%s).", exc)
        out = dict(kw_res)
        out["mode"] = "keyword (fallback)"
        out["fallback_reason"] = f"error:{type(exc).__name__}"
        return out


def _cli(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Build or inspect Jarvis semantic notes sidecar.")
    ap.add_argument("--build", action="store_true", help="Embed knowledge.db chunks read-only into sidecar.")
    ap.add_argument("--status", action="store_true", help="Print non-sensitive sidecar status.")
    ap.add_argument("--db", default=str(jarvis_notes.KNOWLEDGE_DB_PATH), help="Path to knowledge.db")
    ap.add_argument("--sidecar", default=str(DEFAULT_SIDECAR_PATH), help="Path to notes_vectors.sqlite")
    ap.add_argument("--model", default=DEFAULT_EMBED_MODEL, help="Ollama embedding model")
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="Chunks per batch (1-16)")
    args = ap.parse_args(argv)

    if args.status:
        st = sidecar_status(Path(args.db), Path(args.sidecar))
        print(json.dumps(st, indent=2))
        return 0
    if args.build:
        res = build_sidecar(
            Path(args.db),
            Path(args.sidecar),
            model=args.model,
            batch_size=args.batch_size,
        )
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
