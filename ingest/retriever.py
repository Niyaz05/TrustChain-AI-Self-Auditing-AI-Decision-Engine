"""Pure-Python BM25 retriever with recency tie-break and version-family preservation."""

import math
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple


_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> List[str]:
    """Lowercase alphanumeric tokenizer for BM25."""
    return _TOKEN_RE.findall((text or "").lower())


def document_family_stem(filename_or_source: str) -> str:
    """Strip page suffix, extension, and version/date tags to group document families."""
    base = filename_or_source.split("#", 1)[0]
    stem = re.sub(r"\.[^.]+$", "", base).strip().lower()
    # Repeatedly strip trailing version/date markers like _v1, -v2.1, _2022, -2025-02-15
    prev = None
    while prev != stem:
        prev = stem
        stem = re.sub(r"([_-]v?\d+(?:\.\d+)?|[_-]\d{4}(?:-\d{2}-\d{2})?)$", "", stem)
        stem = stem.strip("_- ")
    return stem


def _date_sort_key(date_str: Optional[str]) -> str:
    """Convert date string into a sortable key (empty string if missing)."""
    return str(date_str).strip() if date_str else ""


class BM25Retriever:
    """Pure-Python Okapi BM25 retriever over ingested document chunks."""

    def __init__(
        self,
        chunks: List[Dict[str, Any]],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.chunks = list(chunks)
        self.k1 = k1
        self.b = b
        self._doc_tokens: List[List[str]] = [
            tokenize(c.get("text", "")) for c in self.chunks
        ]
        self._doc_freqs: List[Counter] = [Counter(toks) for toks in self._doc_tokens]
        self._doc_lens: List[int] = [len(toks) for toks in self._doc_tokens]
        self._avgdl: float = (
            sum(self._doc_lens) / len(self._doc_lens) if self._doc_lens else 1.0
        )

        # Document frequency for IDF
        df: Counter = Counter()
        for freq_map in self._doc_freqs:
            for term in freq_map:
                df[term] += 1
        n_docs = len(self.chunks)
        self._idf: Dict[str, float] = {
            term: math.log(1.0 + (n_docs - count + 0.5) / (count + 0.5))
            for term, count in df.items()
        }

    def score_all(self, query: str) -> List[Tuple[int, float]]:
        """Return list of (chunk_index, bm25_score) for all indexed chunks."""
        q_tokens = tokenize(query)
        scores: List[Tuple[int, float]] = []
        for idx in range(len(self.chunks)):
            doc_len = self._doc_lens[idx]
            freq_map = self._doc_freqs[idx]
            s = 0.0
            for term in q_tokens:
                tf = freq_map.get(term, 0)
                if tf == 0:
                    continue
                idf = self._idf.get(term, 0.0)
                denom = tf + self.k1 * (1.0 - self.b + self.b * (doc_len / max(1.0, self._avgdl)))
                s += idf * ((tf * (self.k1 + 1.0)) / max(1e-9, denom))
            scores.append((idx, s))
        return scores

    def retrieve(self, query: str, k: int = 6) -> List[Dict[str, Any]]:
        """Retrieve top-k chunks with recency tie-break and newest/oldest family coverage."""
        if not self.chunks or k <= 0:
            return []

        raw_scores = self.score_all(query)
        score_map = {idx: sc for idx, sc in raw_scores}

        # Sort by rounded BM25 score desc, then newer date desc, then reliability desc
        ranked_indices = sorted(
            range(len(self.chunks)),
            key=lambda idx: (
                round(score_map[idx], 4),
                _date_sort_key(self.chunks[idx].get("date")),
                float(self.chunks[idx].get("reliability", 0.5)),
            ),
            reverse=True,
        )

        selected: List[int] = ranked_indices[:k]
        selected_set = set(selected)

        # Group chunks by document family stem to ensure oldest & newest versions aren't dropped
        families: Dict[str, List[int]] = {}
        for idx, chunk in enumerate(self.chunks):
            fam = document_family_stem(str(chunk.get("filename") or chunk.get("source") or ""))
            if fam:
                families.setdefault(fam, []).append(idx)

        for fam, idxs in families.items():
            # Check whether this family actually spans multiple versions/files/dates
            distinct_versions = {
                (
                    str(self.chunks[i].get("filename") or self.chunks[i].get("source")),
                    _date_sort_key(self.chunks[i].get("date")),
                )
                for i in idxs
            }
            if len(distinct_versions) < 2:
                continue

            # Only enforce family preservation if the query touched this family
            if not any(i in selected_set or score_map[i] > 0 for i in idxs):
                continue

            # Pick best-scoring chunk from oldest version and best-scoring chunk from newest version
            oldest_key = min(
                (
                    _date_sort_key(self.chunks[i].get("date")),
                    str(self.chunks[i].get("filename") or ""),
                )
                for i in idxs
            )
            newest_key = max(
                (
                    _date_sort_key(self.chunks[i].get("date")),
                    str(self.chunks[i].get("filename") or ""),
                )
                for i in idxs
            )

            oldest_candidates = [
                i
                for i in idxs
                if (
                    _date_sort_key(self.chunks[i].get("date")),
                    str(self.chunks[i].get("filename") or ""),
                )
                == oldest_key
            ]
            newest_candidates = [
                i
                for i in idxs
                if (
                    _date_sort_key(self.chunks[i].get("date")),
                    str(self.chunks[i].get("filename") or ""),
                )
                == newest_key
            ]

            best_oldest = max(oldest_candidates, key=lambda i: score_map[i])
            best_newest = max(newest_candidates, key=lambda i: score_map[i])

            protected = {best_oldest, best_newest}
            for must_idx in (best_newest, best_oldest):
                if must_idx in selected_set:
                    continue
                if len(selected) < k:
                    selected.append(must_idx)
                    selected_set.add(must_idx)
                else:
                    # Replace the lowest-ranked non-protected item
                    for pos in range(len(selected) - 1, -1, -1):
                        cand = selected[pos]
                        if cand not in protected:
                            selected_set.remove(cand)
                            selected[pos] = must_idx
                            selected_set.add(must_idx)
                            break

        results: List[Dict[str, Any]] = []
        for idx in selected:
            item = dict(self.chunks[idx])
            item["bm25_score"] = round(score_map[idx], 4)
            results.append(item)
        return results


def chunks_to_context(chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Convert retrieved chunk dicts into E1..Ek evidence items for run_decision."""
    context: List[Dict[str, Any]] = []
    for idx, chunk in enumerate(chunks, start=1):
        context.append(
            {
                "id": f"E{idx}",
                "source": chunk.get("source") or chunk.get("filename") or "uploaded_doc",
                "date": chunk.get("date"),
                "reliability": float(chunk.get("reliability", 0.7)),
                "text": chunk.get("text", ""),
            }
        )
    return context
