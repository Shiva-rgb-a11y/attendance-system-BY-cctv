"""Provisional Global ID management, independent of YOLO / OSNet.

A Global ID (``G0001`` …) is a *hypothesis* about physical identity, never an
employee identity. Associations are only created from sufficiently reliable
matches, conflicting assignments are rejected, and every decision is kept in
an append-only audit trail so later evidence can update history without
deleting it.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Association:
    global_id: str
    local_key: str  # e.g. 'cam1_T003'
    camera_id: str
    confidence: float  # appearance similarity that justified the link
    evidence: dict = field(default_factory=dict)
    provisional: bool = False
    match_status: str = "CONFIRMED"  # 'CONFIRMED' | 'PROVISIONAL' | 'CORRECTED'
    method: str = "hungarian-cosine"  # assignment method used
    matched_track_key: str = ""  # the counterpart track in the pair
    supersedes: str = ""  # previous global_id if this entry corrects history


class GlobalIDManager:
    def __init__(self) -> None:
        self._counter = 0
        self._local_to_global: dict[str, str] = {}
        self._global_to_locals: dict[str, list[str]] = {}
        self._global_intervals: dict[str, list[tuple[float, float, str]]] = {}
        self.audit: list[Association] = []
        self.unmatched: set[str] = set()

    # -- id creation ----------------------------------------------------
    def new_global_id(self) -> str:
        self._counter += 1
        gid = f"G{self._counter:04d}"
        self._global_to_locals[gid] = []
        self._global_intervals[gid] = []
        return gid

    # -- association ----------------------------------------------------
    def associate(
        self,
        local_key: str,
        camera_id: str,
        global_id: str,
        confidence: float,
        evidence: dict | None = None,
        provisional: bool = False,
        interval: tuple[float, float] | None = None,
        method: str = "hungarian-cosine",
        matched_track_key: str = "",
    ) -> bool:
        """Attach a local tracklet to a Global ID.

        Returns False (and records nothing) when the request conflicts with
        existing assignments:
          * local_key already belongs to a DIFFERENT global id, or
          * another track from the SAME camera with an OVERLAPPING time
            interval already belongs to this global id (a person cannot be
            in two tracks at once).
        Updating the same (local_key, global_id) pair is allowed and
        appends to the audit trail (history update, not a conflict).
        """
        evidence = dict(evidence or {})
        status = "PROVISIONAL" if provisional else "CONFIRMED"
        existing = self._local_to_global.get(local_key)
        if existing is not None and existing != global_id:
            return False  # local track already claimed elsewhere
        if interval is not None:
            for (s, e, owner) in self._global_intervals.get(global_id, []):
                if owner.split("_T")[0] == camera_id and not (
                    interval[1] < s or e < interval[0]
                ) and owner != local_key:
                    return False  # incompatible simultaneous track
        if existing == global_id:
            self.audit.append(
                Association(global_id, local_key, camera_id, confidence,
                            evidence, provisional, status, method,
                            matched_track_key)
            )
            return True  # history update
        self._local_to_global[local_key] = global_id
        self._global_to_locals.setdefault(global_id, []).append(local_key)
        if interval is not None:
            self._global_intervals.setdefault(global_id, []).append(
                (interval[0], interval[1], local_key)
            )
        self.unmatched.discard(local_key)
        self.audit.append(
            Association(global_id, local_key, camera_id, confidence,
                        evidence, provisional, status, method,
                        matched_track_key)
        )
        return True

    def correct(
        self,
        local_key: str,
        camera_id: str,
        new_global_id: str,
        confidence: float,
        evidence: dict | None = None,
        interval: tuple[float, float] | None = None,
    ) -> bool:
        """Move a tracklet to a different Global ID, preserving history.

        The old association stays in the audit trail; the new entry records
        what it supersedes. Used when later evidence resolves a provisional
        identity. Returns False if the move conflicts.
        """
        old = self._local_to_global.get(local_key)
        if old == new_global_id:
            return True
        if old is not None:
            if local_key in self._global_to_locals.get(old, []):
                self._global_to_locals[old].remove(local_key)
            self._global_intervals[old] = [
                (s, e, o) for (s, e, o) in self._global_intervals.get(old, [])
                if o != local_key
            ]
            del self._local_to_global[local_key]
        ok = self.associate(local_key, camera_id, new_global_id, confidence,
                            evidence, provisional=False, interval=interval)
        if ok and self.audit:
            self.audit[-1].match_status = "CORRECTED"
            self.audit[-1].supersedes = old or ""
        return ok

    def mark_unmatched(self, local_key: str) -> None:
        if local_key not in self._local_to_global:
            self.unmatched.add(local_key)

    # -- queries ---------------------------------------------------------
    def global_id_of(self, local_key: str) -> str | None:
        return self._local_to_global.get(local_key)

    def locals_of(self, global_id: str) -> list[str]:
        return list(self._global_to_locals.get(global_id, []))

    def summary(self) -> dict:
        return {
            "num_global_ids": len(self._global_to_locals),
            "num_associated": len(self._local_to_global),
            "num_unmatched": len(self.unmatched),
            "associations": [
                {
                    "global_id": a.global_id,
                    "local_key": a.local_key,
                    "confidence": round(a.confidence, 4),
                    "provisional": a.provisional,
                    "match_status": a.match_status,
                    "method": a.method,
                    "matched_track_key": a.matched_track_key,
                    "supersedes": a.supersedes,
                }
                for a in self.audit
            ],
        }
