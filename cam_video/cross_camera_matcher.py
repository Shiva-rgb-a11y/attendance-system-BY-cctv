"""Tracklet-level cross-camera candidate matching.

Compares L2-normalized embeddings with cosine similarity, prunes impossible
pairs with timestamp / camera-transition / quality constraints, then solves
a global one-to-one assignment (Hungarian algorithm) with an explicit
'unmatched' outcome for scores below threshold.

A high similarity score NEVER guarantees identity — it is matching evidence
that global_id_manager.py turns into a provisional hypothesis.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class RejectedPair:
    """A pair discarded before scoring, with the reason (for diagnostics)."""
    tracklet_a: str
    tracklet_b: str
    reason: str


@dataclass
class MatchCandidate:
    tracklet_a: str  # local_key in camera A
    tracklet_b: str  # local_key in camera B
    similarity: float
    evidence: dict
    temporal_compatible: bool = True
    decision: str = "pending"  # filled by match(): 'confirmed' | 'rejected'
    reject_reason: str = ""  # e.g. 'below-threshold' when not confirmed


@dataclass
class MatchResult:
    candidate: MatchCandidate
    confirmed: bool  # similarity >= threshold AND passed constraints


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-9:
        return 0.0
    return float(np.dot(a, b) / denom)


def intervals_overlap_or_within(
    a_start: float, a_end: float, b_start: float, b_end: float, window_sec: float
) -> bool:
    """True if intervals overlap or the gap between them is within window."""
    if a_start <= b_end and b_start <= a_end:
        return True  # overlapping (synchronized views)
    gap = min(abs(a_start - b_end), abs(b_start - a_end))
    return gap <= window_sec


class CrossCameraMatcher:
    def __init__(
        self,
        similarity_threshold: float = 0.55,
        temporal_window_sec: float = 600.0,
        min_tracklet_length: int = 5,
        allowed_transitions: set[tuple[str, str]] | None = None,
    ) -> None:
        self.threshold = similarity_threshold
        self.window_sec = temporal_window_sec
        self.min_len = min_tracklet_length
        self.allowed = allowed_transitions

    def _plausible(self, ta, tb) -> tuple[bool, str]:
        """Apply cheap constraints before any embedding comparison."""
        if ta.camera_id == tb.camera_id:
            return False, "same-camera"
        if self.allowed is not None and (ta.camera_id, tb.camera_id) not in self.allowed:
            return False, "camera-transition-not-allowed"
        if ta.observation_count < self.min_len or tb.observation_count < self.min_len:
            return False, f"tracklet-too-short(min={self.min_len})"
        if not intervals_overlap_or_within(
            ta.first_timestamp_sec, ta.last_timestamp_sec,
            tb.first_timestamp_sec, tb.last_timestamp_sec, self.window_sec,
        ):
            return False, f"temporal-gap>{self.window_sec}s"
        return True, "ok"

    def candidate_scores(self, tracklets_a, tracklets_b) -> list[MatchCandidate]:
        """Score plausible cross-camera pairs (no assignment yet)."""
        cands, _ = self.candidates_detailed(tracklets_a, tracklets_b)
        return cands

    def candidates_detailed(
        self, tracklets_a, tracklets_b
    ) -> tuple[list[MatchCandidate], list[RejectedPair]]:
        """Score plausible pairs AND record every gated-out pair with reasons.

        The rejected list is what makes matching_candidates.csv a useful
        diagnostic: it shows which pairs never stood a chance and why.
        """
        out: list[MatchCandidate] = []
        rejected: list[RejectedPair] = []
        for ta in tracklets_a:
            for tb in tracklets_b:
                ok, reason = self._plausible(ta, tb)
                if not ok:
                    rejected.append(RejectedPair(ta.local_key, tb.local_key, reason))
                    continue
                sim = cosine_similarity(ta.embedding, tb.embedding)
                out.append(
                    MatchCandidate(
                        tracklet_a=ta.local_key,
                        tracklet_b=tb.local_key,
                        similarity=sim,
                        evidence={
                            "quality_a": ta.quality,
                            "quality_b": tb.quality,
                            "obs_a": ta.observation_count,
                            "obs_b": tb.observation_count,
                            "interval_a": (ta.first_timestamp_sec, ta.last_timestamp_sec),
                            "interval_b": (tb.first_timestamp_sec, tb.last_timestamp_sec),
                            "gate": reason,
                        },
                        temporal_compatible=True,
                    )
                )
        out.sort(key=lambda c: c.similarity, reverse=True)
        return out, rejected

    def match(
        self, tracklets_a, tracklets_b
    ) -> tuple[list[MatchResult], list[MatchCandidate], list[str], list[RejectedPair]]:
        """Global one-to-one matching with dummy/unmatched assignments.

        Returns (results, all_candidates, unmatched_keys, rejected_pairs).
        results contains one entry per Hungarian-assigned pair; confirmed=True
        only when the pair's similarity >= threshold. Each candidate's
        decision/reject_reason fields are filled accordingly.
        """
        from scipy.optimize import linear_sum_assignment

        candidates, rejected = self.candidates_detailed(tracklets_a, tracklets_b)
        keys_a = [t.local_key for t in tracklets_a]
        keys_b = [t.local_key for t in tracklets_b]
        if not keys_a or not keys_b or not candidates:
            for c in candidates:
                c.decision = "rejected"
                c.reject_reason = "no-assignment-possible"
            return [], candidates, keys_a + keys_b, rejected
        sim_map = {(c.tracklet_a, c.tracklet_b): c for c in candidates}
        n, m = len(keys_a), len(keys_b)
        cost = np.full((n, m), 1.0, dtype=np.float64)  # 1 - (-1) for gated pairs
        for i, ka in enumerate(keys_a):
            for j, kb in enumerate(keys_b):
                c = sim_map.get((ka, kb))
                cost[i, j] = 1.0 - c.similarity if c is not None else 2.0
        row, col = linear_sum_assignment(cost)
        results: list[MatchResult] = []
        matched_a, matched_b = set(), set()
        assigned = set()
        for i, j in zip(row.tolist(), col.tolist()):
            cand = sim_map.get((keys_a[i], keys_b[j]))
            if cand is None:
                continue  # gated pair: treat as unmatched
            confirmed = cand.similarity >= self.threshold
            cand.decision = "confirmed" if confirmed else "rejected"
            cand.reject_reason = "" if confirmed else (
                f"below-threshold({self.threshold})")
            assigned.add((keys_a[i], keys_b[j]))
            results.append(MatchResult(candidate=cand, confirmed=confirmed))
            if confirmed:
                matched_a.add(keys_a[i])
                matched_b.add(keys_b[j])
        for c in candidates:
            if (c.tracklet_a, c.tracklet_b) not in assigned:
                c.decision = "rejected"
                c.reject_reason = "not-selected-by-assignment"
        unmatched = [k for k in keys_a + keys_b
                     if k not in matched_a and k not in matched_b]
        # Pairs assigned but below threshold are effectively unmatched too.
        for r in results:
            if not r.confirmed:
                for k in (r.candidate.tracklet_a, r.candidate.tracklet_b):
                    if k not in unmatched:
                        unmatched.append(k)
        return results, candidates, unmatched, rejected
