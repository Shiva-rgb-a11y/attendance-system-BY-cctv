"""Orchestrate the multi-camera person tracking pipeline.

Pass 1 (per camera, independent): YOLO + ByteTrack tracking, line-crossing
detection, zone tracking, online ReID embedding accumulation, frame-level
observation logging. Each camera is processed on its own timestamps
(frame_index / fps) — equal frame indices across cameras NEVER imply equal
wall-clock time. If one video ends first, the other continues on its own.

Then: tracklet aggregation -> cross-camera Hungarian matching -> Global ID
assignment (CONFIRMED / PROVISIONAL / unresolved per policy) -> event
reconciliation (crossing/zone events linked to resolved Global IDs without
duplication) -> Pass 2 annotated videos -> CSV/JSON/log exports.

Global IDs are hypotheses about physical identity, NOT employee identities.
"""
from __future__ import annotations

import csv
import json
import logging
import os
import sys
import time

import numpy as np

import config as CFG
from video_processor import VideoReader
from local_tracker import LocalTracker, Track as LocalTrack, parse_track_id
from line_crossing import LineCrossingCounter
from zone_manager import ZoneManager
from feature_extractor import FeatureExtractor, TrackletData
from cross_camera_matcher import CrossCameraMatcher
from global_id_manager import GlobalIDManager
from visualize import VideoAnnotator, OutputWriter

LOG = logging.getLogger("cam_tracker")


def setup_logging() -> None:
    os.makedirs(CFG.OUTPUT_DIR, exist_ok=True)
    LOG.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    fh = logging.FileHandler(CFG.OUTPUT_RUN_LOG, mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    LOG.handlers = [fh, sh]


def _get_cam_cfg(camera_id: str) -> dict:
    for c in CFG.CAMERAS:
        if c["camera_id"] == camera_id:
            return c
    raise KeyError(f"Camera '{camera_id}' not found in config.py CAMERAS.")


# ---------------------------------------------------------------------------
# Pass 1
# ---------------------------------------------------------------------------
def process_camera_pass1(camera_id: str, extractor: FeatureExtractor) -> dict:
    cam = _get_cam_cfg(camera_id)
    if not os.path.exists(cam["video"]):
        raise IOError(f"[{camera_id}] Missing video file: {cam['video']}. "
                      f"Check the unified_dataset video path in config.py.")
    reader = VideoReader(cam["video"], camera_id)
    try:
        meta = reader.metadata()
        LOG.info("%s", reader.report())
        print(f"[info] [{camera_id}] {meta.width}x{meta.height} @ "
              f"{meta.fps:.2f}fps frames={meta.frame_count}", flush=True)
        CFG.validate_lines_for_frame(
            camera_id, cam["line1"], cam["line2"], meta.width, meta.height)
        zones = CFG.ZONES.get(camera_id, [])
        CFG.validate_zones_for_frame(camera_id, zones, meta.width, meta.height)
        LOG.info("[%s] lines OK: %s=%s %s=%s; zones=%s", camera_id,
                 CFG.LINE_NAMES[0], cam["line1"], CFG.LINE_NAMES[1], cam["line2"],
                 [z["zone_id"] for z in zones])
        print(f"[info] [{camera_id}] lines OK, zones: "
              f"{[z['zone_id'] for z in zones] or 'none configured'}", flush=True)

        tracker = LocalTracker(
            camera_id=camera_id, model_path=CFG.YOLO_MODEL_PATH,
            tracker_config=CFG.TRACKER_CONFIG,
            conf_threshold=CFG.PERSON_CONF_THRESHOLD, device=CFG.DEVICE)
        counter = LineCrossingCounter(
            camera_id, cam["line1"], cam["line2"],
            cooldown_sec=CFG.LINE_CROSSING_COOLDOWN_SEC)
        zoner = ZoneManager(
            camera_id, zones, confirm_frames=CFG.ZONE_CONFIRM_FRAMES,
            exit_confirm_frames=CFG.ZONE_EXIT_CONFIRM_FRAMES,
            exit_events=CFG.ZONE_EXIT_EVENTS)

        accum: dict[str, list[tuple]] = {}  # key -> [(emb, qual, ts, frame)]
        track_tid: dict[str, int] = {}
        track_seen_count: dict[str, int] = {}
        track_frames: dict[str, list[int]] = {}
        track_zones: dict[str, set[str]] = {}
        emb_seen: dict[str, int] = {}
        frame_rows: list[dict] = []  # gid/identity_status filled post-match
        frames: list[tuple] = []  # (idx, ts, [(key, bbox, conf)]) for rendering
        detections_total = 0

        processed = 0
        while True:
            ok, frame, idx, ts = reader.read()
            if not ok:
                break
            if CFG.FRAME_STRIDE > 1 and (idx % CFG.FRAME_STRIDE != 0):
                continue
            if (CFG.MAX_FRAMES_PER_CAMERA is not None
                    and processed >= CFG.MAX_FRAMES_PER_CAMERA):
                break
            tracks = tracker.update(frame, idx)
            detections_total += len(tracks)
            snap: list[tuple] = []
            for t in tracks:
                key = t.local_key
                track_seen_count[key] = track_seen_count.get(key, 0) + 1
                track_tid[key] = t.track_id
                track_frames.setdefault(key, []).append(idx)
                status = "new" if track_seen_count[key] == 1 else "tracked"
                counter.update(key, t.bbox, ts, idx, t.confidence)
                z_events = zoner.update(key, t.bbox, ts, idx, t.confidence)
                zone_now = zoner.current_zone_of(key)
                if zone_now:
                    track_zones.setdefault(key, set()).add(zone_now)
                # embedding sampling: at most every Nth observation per track
                emb_seen[key] = emb_seen.get(key, 0) + 1
                if emb_seen[key] % CFG.EMBEDDING_SAMPLE_STRIDE == 1:
                    emb, q = extractor.extract_single(frame, t.bbox)
                    if emb is not None and q > 0:
                        accum.setdefault(key, []).append((emb, q, ts, idx))
                x1, y1, x2, y2 = (float(v) for v in t.bbox)
                frame_rows.append({
                    "camera_id": camera_id, "frame_index": idx,
                    "timestamp_seconds": round(ts, 3),
                    "local_track_id": t.track_id, "track_key": key,
                    "bbox_x1": round(x1, 1), "bbox_y1": round(y1, 1),
                    "bbox_x2": round(x2, 1), "bbox_y2": round(y2, 1),
                    "detection_confidence": round(float(t.confidence), 4),
                    "track_status": status, "zone_id": zone_now,
                })
                snap.append((key, t.bbox, float(t.confidence)))
            frames.append((idx, ts, snap))
            processed += 1
            if processed % 500 == 0:
                LOG.info("[%s] %d frames, %d tracks", camera_id, processed,
                         len(track_seen_count))
            if CFG.SHOW_PREVIEW:
                import cv2
                cv2.imshow(camera_id, frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        if CFG.SHOW_PREVIEW:
            import cv2
            cv2.destroyAllWindows()
        LOG.info("[%s] pass1 done: %d frames, %d local tracks, %d crossings, "
                 "%d zone events", camera_id, processed, len(track_seen_count),
                 len(counter.all_events()), len(zoner.all_events()))
        return {
            "camera_id": camera_id, "meta": meta, "tracker": tracker,
            "counter": counter, "zoner": zoner, "accum": accum,
            "track_tid": track_tid, "track_frames": track_frames,
            "track_zones": track_zones, "frame_rows": frame_rows,
            "frames": frames, "processed": processed,
            "detections": detections_total,
        }
    finally:
        reader.release()


def build_tracklets(pass1: dict, extractor: FeatureExtractor) -> list[TrackletData]:
    out: list[TrackletData] = []
    for key, obs in pass1["accum"].items():
        if len(obs) < CFG.MIN_VALID_TRACKLET_LENGTH:
            continue
        embs = np.stack([e for e, _, _, _ in obs[:CFG.MAX_FRAMES_PER_TRACKLET]], axis=0)
        mean = embs.mean(axis=0)
        norm = float(np.linalg.norm(mean))
        if norm <= 1e-9 or not np.all(np.isfinite(mean)):
            continue
        mean = (mean / norm).astype(np.float32)
        stamps = [t for _, _, t, _ in obs]
        frms = [f for _, _, _, f in obs]
        quals = [q for _, q, _, _ in obs]
        out.append(TrackletData(
            camera_id=pass1["camera_id"], local_key=key,
            local_track_id=pass1["track_tid"].get(key, -1),
            embedding=mean, quality=float(np.mean(quals)),
            observation_count=len(obs),
            total_observations=len(pass1["track_frames"].get(key, [])),
            first_timestamp_sec=float(min(stamps)),
            last_timestamp_sec=float(max(stamps)),
            model=extractor.active_model,
            start_frame=int(min(frms)), end_frame=int(max(frms))))
    return out


# ---------------------------------------------------------------------------
# Pass 2 rendering
# ---------------------------------------------------------------------------
def render_camera_output(camera_id: str, pass1: dict,
                         gid_of: dict[str, str],
                         status_of: dict[str, str]) -> str:
    cam = _get_cam_cfg(camera_id)
    meta = pass1["meta"]
    zones = CFG.ZONES.get(camera_id, [])
    annotator = VideoAnnotator(
        cam["line1"], cam["line2"], line_names=CFG.LINE_NAMES,
        line_colors=CFG.LINE_COLORS, line_thickness=CFG.LINE_THICKNESS,
        zones=zones, zone_colors=CFG.ZONE_COLORS)
    ev_by_frame: dict[int, list] = {}
    for ev in pass1["counter"].all_events():
        ev_by_frame.setdefault(ev.frame_index, []).append(ev)
    zev_by_frame: dict[int, list] = {}
    for ev in pass1["zoner"].all_events():
        zev_by_frame.setdefault(ev.frame_index, []).append(ev)
    snap_by_idx = {idx: (ts, snap) for idx, ts, snap in pass1["frames"]}
    zone_by_key_frame: dict[tuple[str, int], str] = {}
    for r in pass1["frame_rows"]:
        zone_by_key_frame[(r["track_key"], r["frame_index"])] = r["zone_id"]

    reader = VideoReader(cam["video"], camera_id)
    writer = OutputWriter(cam["output_video"], meta.width, meta.height, meta.fps)
    max_needed = max(snap_by_idx.keys()) if snap_by_idx else -1
    try:
        while True:
            ok, frame, idx, ts = reader.read()
            if not ok or idx > max_needed:
                break
            if idx not in snap_by_idx:
                continue
            _, snap = snap_by_idx[idx]
            tracks = [LocalTrack(track_id=parse_track_id(k), bbox=b,
                                 confidence=c, camera_id=camera_id)
                      for k, b, c in snap]
            recent, recent_z = [], []
            for f in sorted(ev_by_frame):
                if f <= idx:
                    recent.extend(ev_by_frame[f])
            for f in sorted(zev_by_frame):
                if f <= idx:
                    recent_z.extend(zev_by_frame[f])
            zone_of = {k: zone_by_key_frame.get((k, idx), "")
                       for k, _, _ in snap}
            n_match = sum(1 for k, _, _ in snap if k in gid_of)
            status = f"{camera_id} f={idx} matched={n_match}/{len(snap)}"
            frame = annotator.annotate(frame, tracks, gid_of, status_of,
                                       zone_of, recent[-4:], recent_z[-2:],
                                       status)
            writer.write(frame)
            if CFG.SHOW_PREVIEW:
                import cv2
                cv2.imshow(f"{camera_id}-out", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        reader.release()
        writer.release()
        if CFG.SHOW_PREVIEW:
            import cv2
            cv2.destroyAllWindows()
    LOG.info("[%s] wrote %s", camera_id, cam["output_video"])
    return cam["output_video"]


# ---------------------------------------------------------------------------
# CSV / JSON exports
# ---------------------------------------------------------------------------
def write_csv(path: str, rows: list[dict], columns: list[str]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in columns})


def main() -> int:
    t0 = time.time()
    setup_logging()
    warnings: list[str] = []
    LOG.info("device=%s yolo=%s reid-threshold=%s", CFG.DEVICE,
             CFG.YOLO_MODEL_PATH, CFG.REID_SIMILARITY_THRESHOLD)
    print(f"[info] device={CFG.DEVICE} yolo={CFG.YOLO_MODEL_PATH} "
          f"reid-thr={CFG.REID_SIMILARITY_THRESHOLD}", flush=True)
    os.makedirs(CFG.OUTPUT_DIR, exist_ok=True)

    try:
        import ultralytics  # noqa: F401
    except ImportError:
        msg = ("ultralytics is not installed. Install with: "
               "pip install ultralytics")
        LOG.error(msg)
        print(f"[error] {msg}", flush=True)
        return 2

    extractor = FeatureExtractor(
        model_name=CFG.OSNET_MODEL_NAME, hub_source=CFG.OSNET_SOURCE,
        pretrained=CFG.OSNET_PRETRAINED, device=CFG.DEVICE,
        min_width=CFG.MIN_CROP_WIDTH, min_height=CFG.MIN_CROP_HEIGHT,
        blur_threshold=CFG.BLUR_THRESHOLD,
        max_frames_per_tracklet=CFG.MAX_FRAMES_PER_TRACKLET)
    LOG.info("ReID backend: %s", extractor.active_model)
    print(f"[info] ReID backend: {extractor.active_model}", flush=True)
    if extractor.osnet_error:
        msg = (
            "OSNet pretrained weights unavailable "
            f"({extractor.osnet_error}). Using built-in "
            f"'{extractor.active_model}' appearance backend instead. "
            "To enable OSNet: ensure internet access once, then "
            "pip install torchreid, and allow torch.hub to download "
            f"'{CFG.OSNET_SOURCE}:{CFG.OSNET_MODEL_NAME}'. "
            "Fallback scores are weaker hints — validate matches manually.")
        LOG.warning(msg)
        print(f"[warn] {msg}", flush=True)
        warnings.append("osnet-unavailable-fallback-backend-used")

    # ---- Pass 1 ---------------------------------------------------------
    pass1_by_cam: dict[str, dict] = {}
    for cam in CFG.CAMERAS:
        pass1_by_cam[cam["camera_id"]] = process_camera_pass1(
            cam["camera_id"], extractor)

    # ---- Tracklets -------------------------------------------------------
    tracklets_by_cam = {cid: build_tracklets(p1, extractor)
                        for cid, p1 in pass1_by_cam.items()}
    all_tracklets = [t for v in tracklets_by_cam.values() for t in v]
    for t in all_tracklets:
        if not np.all(np.isfinite(t.embedding)):
            raise ValueError(f"Non-finite embedding for {t.local_key}")
    dims = sorted({tuple(t.embedding.shape) for t in all_tracklets})
    LOG.info("valid tracklets=%d dims=%s backend=%s", len(all_tracklets),
             dims, extractor.active_model)
    np.savez(CFG.OUTPUT_EMBEDDINGS_NPZ, **{
        t.local_key.replace("/", "_"): t.embedding for t in all_tracklets})
    LOG.info("saved embeddings -> %s", CFG.OUTPUT_EMBEDDINGS_NPZ)

    # ---- Matching ---------------------------------------------------------
    cam_ids = [c["camera_id"] for c in CFG.CAMERAS]
    matcher = CrossCameraMatcher(
        similarity_threshold=CFG.REID_SIMILARITY_THRESHOLD,
        temporal_window_sec=CFG.TEMPORAL_MATCH_WINDOW_SEC,
        min_tracklet_length=CFG.MIN_VALID_TRACKLET_LENGTH,
        allowed_transitions=CFG.ALLOWED_CAMERA_TRANSITIONS)
    gid_mgr = GlobalIDManager()
    all_candidates, all_rejected, all_results = [], [], []
    by_key = {t.local_key: t for t in all_tracklets}
    for i in range(len(cam_ids)):
        for j in range(i + 1, len(cam_ids)):
            ta, tb = tracklets_by_cam[cam_ids[i]], tracklets_by_cam[cam_ids[j]]
            results, cands, unmatched, rejected = matcher.match(ta, tb)
            all_candidates.extend(cands)
            all_rejected.extend(rejected)
            all_results.extend(results)
            for r in results:
                if not r.confirmed:
                    continue
                gid = gid_mgr.new_global_id()
                a, b = r.candidate.tracklet_a, r.candidate.tracklet_b
                ev = {"similarity": r.candidate.similarity,
                      "evidence": r.candidate.evidence}
                oka = gid_mgr.associate(
                    a, by_key[a].camera_id, gid, r.candidate.similarity, ev,
                    interval=(by_key[a].first_timestamp_sec,
                              by_key[a].last_timestamp_sec),
                    matched_track_key=b)
                okb = gid_mgr.associate(
                    b, by_key[b].camera_id, gid, r.candidate.similarity, ev,
                    interval=(by_key[b].first_timestamp_sec,
                              by_key[b].last_timestamp_sec),
                    matched_track_key=a)
                if not (oka and okb):
                    LOG.warning("conflicting assignment rejected: %s <-> %s "
                                "sim=%.3f", a, b, r.candidate.similarity)
                    warnings.append(f"conflict-rejected:{a}<->{b}")
            for u in unmatched:
                gid_mgr.mark_unmatched(u)
    for t in all_tracklets:
        if gid_mgr.global_id_of(t.local_key) is None:
            gid_mgr.mark_unmatched(t.local_key)

    # ---- Unmatched policy: provisional IDs or leave unresolved ------------
    if CFG.UNMATCHED_POLICY == "provisional":
        for key in sorted(gid_mgr.unmatched):
            t = by_key.get(key)
            if t is None:
                continue
            gid = gid_mgr.new_global_id()
            gid_mgr.associate(key, t.camera_id, gid, 0.0,
                              {"policy": "provisional-unmatched"},
                              provisional=True,
                              interval=(t.first_timestamp_sec,
                                        t.last_timestamp_sec))
        gid_mgr.unmatched.clear()
    elif CFG.UNMATCHED_POLICY != "unresolved":
        raise ValueError(f"Unknown UNMATCHED_POLICY={CFG.UNMATCHED_POLICY!r} "
                         f"(use 'provisional' or 'unresolved')")

    gid_of = {k: gid_mgr.global_id_of(k) for k in by_key}
    gid_of = {k: v for k, v in gid_of.items() if v is not None}
    status_of = {}
    for a in gid_mgr.audit:
        # latest audit entry per local_key wins (history preserved in audit)
        status_of[a.local_key] = a.match_status
    for t in all_tracklets:
        status_of.setdefault(t.local_key, "UNRESOLVED")

    # ---- Reconcile events with resolved Global IDs (no duplicates) --------
    for p1 in pass1_by_cam.values():
        for ev in p1["counter"].all_events():
            ev.global_id = gid_of.get(ev.local_key, "")
        for ev in p1["zoner"].all_events():
            ev.global_id = gid_of.get(ev.local_key, "")

    # ---- Pass 2: annotated videos ------------------------------------------
    for cid, p1 in pass1_by_cam.items():
        render_camera_output(cid, p1, gid_of, status_of)

    # ---- Exports ------------------------------------------------------------
    # frame_tracks.csv
    ft_rows = []
    for p1 in pass1_by_cam.values():
        for r in p1["frame_rows"]:
            g = gid_of.get(r["track_key"], "")
            ft_rows.append({**r, "global_id": g,
                            "identity_status": status_of.get(r["track_key"],
                                                             "UNRESOLVED")})
    ft_rows.sort(key=lambda r: (r["camera_id"], r["frame_index"], r["track_key"]))
    write_csv(CFG.OUTPUT_FRAME_TRACKS_CSV, ft_rows,
              ["camera_id", "frame_index", "timestamp_seconds",
               "local_track_id", "track_key", "global_id", "identity_status",
               "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2",
               "detection_confidence", "track_status", "zone_id"])

    # tracklets.csv
    tr_rows = [{
        "camera_id": t.camera_id, "local_track_id": t.local_track_id,
        "track_key": t.local_key, "global_id": gid_of.get(t.local_key, ""),
        "identity_status": status_of.get(t.local_key, "UNRESOLVED"),
        "start_timestamp": round(t.first_timestamp_sec, 3),
        "end_timestamp": round(t.last_timestamp_sec, 3),
        "start_frame": t.start_frame, "end_frame": t.end_frame,
        "observation_count": t.observation_count,
        "embedding_quality": round(t.quality, 4),
    } for t in sorted(all_tracklets, key=lambda t: t.local_key)]
    write_csv(CFG.OUTPUT_TRACKLETS_CSV, tr_rows,
              ["camera_id", "local_track_id", "track_key", "global_id",
               "identity_status", "start_timestamp", "end_timestamp",
               "start_frame", "end_frame", "observation_count",
               "embedding_quality"])

    # global_id_assignments.csv (full audit history, never overwritten)
    ga_rows = []
    for a in gid_mgr.audit:
        t = by_key.get(a.local_key)
        ga_rows.append({
            "global_id": a.global_id, "camera_id": a.camera_id,
            "local_track_id": parse_track_id(a.local_key),
            "track_key": a.local_key,
            "match_status": "PROVISIONAL" if a.provisional else a.match_status,
            "similarity_score": round(a.confidence, 4),
            "matching_method": a.method if not a.provisional else "policy-provisional",
            "matched_track_key": a.matched_track_key,
            "first_timestamp": round(t.first_timestamp_sec, 3) if t else "",
            "last_timestamp": round(t.last_timestamp_sec, 3) if t else "",
            "supersedes": a.supersedes,
        })
    write_csv(CFG.OUTPUT_GLOBAL_IDS_CSV, ga_rows,
              ["global_id", "camera_id", "local_track_id", "track_key",
               "match_status", "similarity_score", "matching_method",
               "matched_track_key", "first_timestamp", "last_timestamp",
               "supersedes"])

    # crossing_events.csv
    cx_rows = []
    for p1 in pass1_by_cam.values():
        for ev in p1["counter"].all_events():
            cx_rows.append({
                "event_id": ev.event_id, "camera_id": ev.camera_id,
                "local_track_id": parse_track_id(ev.local_key),
                "track_key": ev.local_key, "global_id": ev.global_id,
                "line_id": ev.line_name, "event_type": "CROSSING",
                "crossing_direction": ev.direction,
                "timestamp_seconds": round(ev.timestamp_sec, 3),
                "frame_index": ev.frame_index,
                "confidence": round(ev.confidence, 4)})
    cx_rows.sort(key=lambda r: (r["camera_id"], r["frame_index"]))
    write_csv(CFG.OUTPUT_CROSSINGS_CSV, cx_rows,
              ["event_id", "camera_id", "local_track_id", "track_key",
               "global_id", "line_id", "event_type", "crossing_direction",
               "timestamp_seconds", "frame_index", "confidence"])

    # zone_events.csv
    zn_rows = []
    for p1 in pass1_by_cam.values():
        for ev in p1["zoner"].all_events():
            zn_rows.append({
                "event_id": ev.event_id, "camera_id": ev.camera_id,
                "local_track_id": parse_track_id(ev.local_key),
                "track_key": ev.local_key, "global_id": ev.global_id,
                "zone_id": ev.zone_id, "previous_zone_id": ev.previous_zone_id,
                "event_type": ev.event_type,
                "timestamp_seconds": round(ev.timestamp_sec, 3),
                "frame_index": ev.frame_index,
                "confidence": round(ev.confidence, 4)})
    zn_rows.sort(key=lambda r: (r["camera_id"], r["frame_index"]))
    write_csv(CFG.OUTPUT_ZONES_CSV, zn_rows,
              ["event_id", "camera_id", "local_track_id", "track_key",
               "global_id", "zone_id", "previous_zone_id", "event_type",
               "timestamp_seconds", "frame_index", "confidence"])

    # matching_candidates.csv
    zones_configured = any(CFG.ZONES.get(c, []) for c in cam_ids)
    mc_rows = []
    for c in all_candidates:
        ta, tb = by_key.get(c.tracklet_a), by_key.get(c.tracklet_b)
        if zones_configured and ta is not None and tb is not None:
            za = pass1_by_cam[ta.camera_id]["track_zones"].get(ta.local_key, set())
            zb = pass1_by_cam[tb.camera_id]["track_zones"].get(tb.local_key, set())
            zone_compat = ("shared-zone:" + ",".join(sorted(za & zb))) if (za & zb) \
                else "no-shared-zone"
        else:
            zone_compat = "n/a-no-zones-configured"
        mc_rows.append({
            "track_key_a": c.tracklet_a,
            "camera_a": ta.camera_id if ta else "",
            "track_key_b": c.tracklet_b,
            "camera_b": tb.camera_id if tb else "",
            "appearance_similarity": round(c.similarity, 4),
            "temporal_compatible": "yes",
            "zone_topology_compatible": zone_compat,
            "decision_score": round(c.similarity, 4),
            "decision": c.decision, "rejection_reason": c.reject_reason})
    for r in all_rejected:
        ka, kb = r.tracklet_a, r.tracklet_b
        mc_rows.append({
            "track_key_a": ka,
            "camera_a": by_key[ka].camera_id if ka in by_key else "",
            "track_key_b": kb,
            "camera_b": by_key[kb].camera_id if kb in by_key else "",
            "appearance_similarity": "", "temporal_compatible": "",
            "zone_topology_compatible": "",
            "decision_score": "", "decision": "rejected",
            "rejection_reason": f"gated:{r.reason}"})
    write_csv(CFG.OUTPUT_CANDIDATES_CSV, mc_rows,
              ["track_key_a", "camera_a", "track_key_b", "camera_b",
               "appearance_similarity", "temporal_compatible",
               "zone_topology_compatible", "decision_score", "decision",
               "rejection_reason"])

    # ---- Validate outputs -----------------------------------------------------
    import cv2
    output_paths = [ _get_cam_cfg(c)["output_video"] for c in cam_ids]
    for p in output_paths:
        if not os.path.exists(p) or os.path.getsize(p) == 0:
            raise IOError(f"Output video missing or empty: {p}")
        cap = cv2.VideoCapture(p)
        ok, fr = cap.read()
        cap.release()
        if not ok or fr is None:
            raise IOError(f"Output video not playable: {p}")

    confirmed = [r for r in all_results if r.confirmed]
    provisional_n = sum(1 for a in gid_mgr.audit if a.provisional)
    summary = {
        "completed": True,
        "device": CFG.DEVICE,
        "reid_backend": extractor.active_model,
        "videos": {cid: {
            "path": _get_cam_cfg(cid)["video"],
            "width": pass1_by_cam[cid]["meta"].width,
            "height": pass1_by_cam[cid]["meta"].height,
            "fps": round(pass1_by_cam[cid]["meta"].fps, 3),
            "total_frames": pass1_by_cam[cid]["meta"].frame_count,
            "frames_processed": pass1_by_cam[cid]["processed"],
            "detections": pass1_by_cam[cid]["detections"],
            "local_tracks": len(pass1_by_cam[cid]["tracker"].known_local_keys()),
        } for cid in cam_ids},
        "num_tracklets": len(all_tracklets),
        "num_global_ids": gid_mgr.summary()["num_global_ids"],
        "confirmed_associations": len(confirmed),
        "provisional_tracks": provisional_n,
        "unmatched_tracks": sorted(gid_mgr.unmatched),
        "candidate_pairs": len(all_candidates),
        "rejected_pairs": len(all_rejected),
        "crossing_events": len(cx_rows),
        "zone_events": len(zn_rows),
        "zones_configured": {cid: [z["zone_id"] for z in CFG.ZONES.get(cid, [])]
                             for cid in cam_ids},
        "outputs": {
            "videos": output_paths,
            "tracklets_csv": CFG.OUTPUT_TRACKLETS_CSV,
            "global_ids_csv": CFG.OUTPUT_GLOBAL_IDS_CSV,
            "crossings_csv": CFG.OUTPUT_CROSSINGS_CSV,
            "zones_csv": CFG.OUTPUT_ZONES_CSV,
            "frame_tracks_csv": CFG.OUTPUT_FRAME_TRACKS_CSV,
            "candidates_csv": CFG.OUTPUT_CANDIDATES_CSV,
            "embeddings_npz": CFG.OUTPUT_EMBEDDINGS_NPZ,
            "summary_json": CFG.OUTPUT_SUMMARY_JSON,
            "run_log": CFG.OUTPUT_RUN_LOG,
        },
        "processing_seconds": round(time.time() - t0, 1),
        "warnings": warnings,
        "notes": ("Global IDs are hypotheses about physical identity, not "
                  "employee IDs. Similarity threshold "
                  f"{CFG.REID_SIMILARITY_THRESHOLD} requires validation "
                  "against labelled footage."),
    }
    with open(CFG.OUTPUT_SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # ---- Console report ---------------------------------------------------------
    print("\n===== PIPELINE REPORT =====")
    print(f"completed: True in {summary['processing_seconds']}s")
    for cid in cam_ids:
        v = summary["videos"][cid]
        print(f"{cid}: processed={v['frames_processed']} detections={v['detections']} "
              f"local_tracks={v['local_tracks']}")
    print(f"tracklets={summary['num_tracklets']} "
          f"global_ids={summary['num_global_ids']} "
          f"confirmed={summary['confirmed_associations']} "
          f"provisional={summary['provisional_tracks']} "
          f"unmatched={summary['unmatched_tracks']}")
    print(f"candidates={summary['candidate_pairs']} "
          f"rejected={summary['rejected_pairs']}")
    print(f"crossings={summary['crossing_events']} zones={summary['zone_events']} "
          f"(zones configured: {summary['zones_configured']})")
    print("videos:")
    for p in output_paths:
        print(f"  {p}")
    print("result files:")
    for k, p in summary["outputs"].items():
        if k != "videos":
            print(f"  {p}")
    if warnings:
        print(f"limitations/warnings: {warnings}")
    LOG.info("pipeline complete in %.1fs", time.time() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
