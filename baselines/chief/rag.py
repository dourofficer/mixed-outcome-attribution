"""Self-contained Stage-1 RAG retriever for CHIEF (lexical TF-IDF default, optional FAISS, or off).

Inputs
    rag_mode    'lexical' (default, zero heavy deps, TF-IDF cosine over bundled GAIA+AB KBs),
                'faiss' (optional faiss-cpu + sentence-transformers if installed and indices provided),
                'precomputed' (reads a precomputed {trace_id: rag_text} JSON file),
                or 'off' (returns None, omitting the retrieved-example block)
    rag_root    optional directory override for KB / FAISS index files
    kbs         tuple of KB names ('gaia', 'assistantbench')

Outputs
    build_retriever   returns retriever object with .retrieve_text(query, top_k=2) -> str | None
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

from .stages import format_rag_blocks

DEFAULT_ASSETS_DIR = Path(__file__).resolve().parent / "rag_assets"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_KB_FILES = {
    "gaia": ("gaia.index", "gaia_kb.json", "GAIA"),
    "assistantbench": ("assistantbench.index", "assistantbench_kb.json", "AssistantBench"),
}


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(str(text or "").lower())


class LexicalChiefRetriever:
    """Zero-dependency TF-IDF cosine retriever over the bundled GAIA + AssistantBench KBs.

    Preserves the vendored `[1:top_k]` runner-up slice so exact-match questions in the
    GAIA/AssistantBench KB are excluded as a built-in self-contamination guard.
    """

    def __init__(
        self,
        kb_dir: str | Path = DEFAULT_ASSETS_DIR,
        kbs: tuple[str, ...] = ("gaia", "assistantbench"),
    ) -> None:
        root = Path(kb_dir)
        self.docs: list[dict[str, Any]] = []
        self._tf: list[Counter[str]] = []
        df: Counter[str] = Counter()

        for kb in kbs:
            if kb not in _KB_FILES:
                continue
            _idx_name, kb_name, source = _KB_FILES[kb]
            p = root / kb_name
            if not p.is_file():
                p = root / "kb" / kb_name
            if not p.is_file():
                continue
            rows = json.loads(p.read_text(encoding="utf-8"))
            for rec in rows:
                if source == "GAIA":
                    doc_text = f"{rec.get('question', '')}\n{rec.get('steps', '')}"
                    entry = {
                        "source": "GAIA",
                        "question": rec.get("question", ""),
                        "steps": rec.get("steps", ""),
                    }
                else:
                    doc_text = str(rec.get("text", ""))
                    entry = {
                        "source": "AssistantBench",
                        "text": doc_text,
                    }
                toks = _tokenize(doc_text)
                tf = Counter(toks)
                self.docs.append(entry)
                self._tf.append(tf)
                for tok in tf:
                    df[tok] += 1

        n_docs = max(1, len(self.docs))
        self._idf: dict[str, float] = {
            tok: math.log((1.0 + n_docs) / (1.0 + freq)) + 1.0 for tok, freq in df.items()
        }
        self._norms: list[float] = []
        for tf in self._tf:
            sq = sum((cnt * self._idf.get(tok, 1.0)) ** 2 for tok, cnt in tf.items())
            self._norms.append(math.sqrt(sq) if sq > 0.0 else 1.0)

    def search(self, query: str, top_k: int = 2) -> list[dict[str, Any]]:
        if not self.docs:
            return []
        q_tf = Counter(_tokenize(query))
        if not q_tf:
            return self.docs[1:top_k] if len(self.docs) > 1 else self.docs[:top_k]
        q_weights = {tok: cnt * self._idf.get(tok, 1.0) for tok, cnt in q_tf.items()}
        q_norm = math.sqrt(sum(w * w for w in q_weights.values())) or 1.0

        scored: list[tuple[float, int]] = []
        for idx, (tf, d_norm) in enumerate(zip(self._tf, self._norms)):
            dot = 0.0
            for tok, qw in q_weights.items():
                if tok in tf:
                    dot += qw * (tf[tok] * self._idf.get(tok, 1.0))
            scored.append((dot / (q_norm * d_norm), idx))

        scored.sort(key=lambda x: x[0], reverse=True)
        # Preserve vendored [1:top_k] slice (drops top-1 self-match on GAIA/AssistantBench).
        chosen = scored[1:top_k] if len(scored) > 1 and top_k > 1 else scored[:top_k]
        return [{**self.docs[idx], "score": float(sc)} for sc, idx in chosen]

    def retrieve_text(self, query: str, top_k: int = 2) -> str | None:
        hits = self.search(query, top_k=top_k)
        return format_rag_blocks(hits) if hits else None


class FaissChiefRetriever:
    """Optional FAISS + sentence-transformers retriever matching vendored CHIEF exactly."""

    def __init__(
        self,
        rag_root: str | Path,
        kbs: tuple[str, ...] = ("gaia", "assistantbench"),
        embed_model: str = EMBED_MODEL,
    ) -> None:
        import faiss  # type: ignore[import-not-found]
        from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]

        self._faiss = faiss
        root = Path(rag_root)
        self.model = SentenceTransformer(embed_model)
        self.indices: dict[str, Any] = {}
        self.records: dict[str, list[dict[str, Any]]] = {}
        self.sources: dict[str, str] = {}

        for kb in kbs:
            if kb not in _KB_FILES:
                continue
            idx_name, kb_name, source = _KB_FILES[kb]
            idx_path = root / "index" / idx_name
            kb_path = root / "kb" / kb_name
            if not idx_path.is_file() or not kb_path.is_file():
                raise FileNotFoundError(f"Missing FAISS RAG artifacts: {idx_path} / {kb_path}")
            self.indices[kb] = faiss.read_index(str(idx_path))
            self.records[kb] = json.loads(kb_path.read_text(encoding="utf-8"))
            self.sources[kb] = source

    def search(self, query: str, top_k: int = 2) -> list[dict[str, Any]]:
        vec = self.model.encode([query], convert_to_numpy=True)
        self._faiss.normalize_L2(vec)
        combined = []
        for kb, index in self.indices.items():
            source = self.sources[kb]
            D, I = index.search(vec, top_k)
            recs = self.records[kb]
            for j in range(len(I[0])):
                rec = recs[I[0][j]]
                hit: dict[str, Any] = {"source": source, "score": float(D[0][j])}
                if source == "GAIA":
                    hit["question"] = rec["question"]
                    hit["steps"] = rec["steps"]
                else:
                    hit["text"] = rec["text"]
                combined.append(hit)
        combined.sort(key=lambda x: x["score"], reverse=True)
        return combined[1:top_k]

    def retrieve_text(self, query: str, top_k: int = 2) -> str | None:
        hits = self.search(query, top_k=top_k)
        return format_rag_blocks(hits) if hits else None


def build_retriever(
    rag_mode: str = "lexical",
    *,
    rag_root: str | Path | None = None,
    kbs: tuple[str, ...] = ("gaia", "assistantbench"),
    embed_model: str = EMBED_MODEL,
) -> LexicalChiefRetriever | FaissChiefRetriever | None:
    """Build a Stage-1 RAG retriever for CHIEF, or None when rag_mode='off'."""
    mode = str(rag_mode or "off").strip().lower()
    if mode in ("off", "none", "false"):
        return None
    if mode == "lexical":
        return LexicalChiefRetriever(kb_dir=rag_root or DEFAULT_ASSETS_DIR, kbs=kbs)
    if mode == "faiss":
        if not rag_root:
            raise ValueError("rag_mode='faiss' requires --rag-root pointing to FAISS index/kb directory")
        return FaissChiefRetriever(rag_root=rag_root, kbs=kbs, embed_model=embed_model)
    raise ValueError(f"Unknown CHIEF rag_mode {rag_mode!r} (expected 'lexical', 'faiss', or 'off')")
