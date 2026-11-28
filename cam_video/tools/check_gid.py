"""Check whether Global IDs actually link the same person across cameras.

Read-only diagnostic: inspects outputs/*.csv from a pipeline run and reports,
per Global ID, whether the match is SOLID, AMBIGUOUS, or SUSPECT.

Method (appearance evidence only -- video review is the final proof):
  * sim0150       = cosine similarity of the confirmed pair.
  * next-best     = highest similarity of either member to any OTHER tracklet.
  * margin        = sim - next-best. Positive = clear winner.
  * time-overlap  = both tracklets visible at the same time (expected when
    the two views overlap; not required for non-overlapping views).

Usage (run from the cam_video project root):
    python tools/check_gid.py                # audit table for all GIDs
    python tools/check_gid.py G0002          # detail for one Global ID
    python tools/check_gid.py --key cam1_T002  # top matches for one track

Verdicts:
    SOLID      margin > +0.05  -> trustworthy appearance link
    AMBIGUOUS  margin in [0, 0.05] -> eyeball both people in the videos
    SUSPECT    margin < 0       -> a better-looking alternative existed

To eyeball a pair: open cam1.mp4 / cam4.mp4 in VLC (Ctrl+T = go to time),
jump to each member's start-end seconds printed by this script, and compare
clothing, gait, carried items. The tracked videos (outputs/cam1_tracked.mp4,
outputs/cam4_tracked.mp4) show the same people with local + Global ID labels.
"""
from __future__ import annotations

import csv
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUTPUT_DIR = os.path.join(ROOT, "outputs")

SOLID_MARGIN = 0.05


def _read_csv(name):
    path = os.path.join(OUTPUT_DIR, name)
    if not os.path.exists(path):
        raise IOError(f"Missing result file: {path}. Run `python main.py` first.")
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load():
    tracklets = {r["track_key"]: r
                 for r in _read_csv("tracklets.csv")}
    assigns = _read_csv("global_id_assignments.csv")
    cands = _read_csv("matching_candidates.csv")
    return tracklets, assigns, cands


def build_index(cands):
    """similarity lookup + best non-confirmed alternative per tracklet."""
    sim_of = {}
    best_alt = defaultdict(lambda: float("-inf"))
    for c in cands:
        if not c["appearance_similarity"]:
            continue  # gated-out pair, never scored
        s = float(c["appearance_similarity"])
        a, b = c["track_key_a"], c["track_key_b"]
        sim_of[(a, b)] = s
        sim_of[(b, a)] = s
        if c["decision"] != "confirmed":
            best_alt[a] = max(best_alt[a], s)
            best_alt[b] = max(best_alt[b], s)
    return sim_of, best_alt


def pair_sim(sim_of, a, b):
    return sim_of.get((a, b), 0.0)


def overlap(ta, tb):
    try:
        return not (float(ta["end_timestamp"]) < float(tb["start_timestamp"])
                    or float(tb["end_timestamp"]) < float(ta["start_timestamp"]))
    except (KeyError, ValueError):
        return False


def verdict(margin):
    if margin > SOLID_MARGIN:
        return "SOLID"
    if margin >= 0:
        return "AMBIGUOUS - review video"
    return "SUSPECT"


def audit_all(tracklets, assigns, cands):
    sim_of, best_alt = build_index(cands)
    by_gid = defaultdict(list)
    for r in assigns:
        if r["match_status"] == "CONFIRMED":
            by_gid[r["global_id"]].append(r)
    prov = sum(1 for r in assigns if r["match_status"] == "PROVISIONAL")
    n_confirmed_gids = len(by_gid)
    n_suspect = n_amb = n_solid = 0
    print("GID   | pair                     | sim   | next-best | margin | overlap | verdict")
    for gid in sorted(by_gid):
        rows = by_gid[gid]
        if len(rows) != 2:
            print(f"{gid} | has {len(rows)} members (expected 2) - CHECK MANUALLY")
            continue
        a, b = rows[0]["track_key"], rows[1]["track_key"]
        s = pair_sim(sim_of, a, b)
        alt = max(best_alt[a], best_alt[b])
        margin = s - alt
        ov = overlap(tracklets[a], tracklets[b]) if a in tracklets and b in tracklets else False
        v = verdict(margin)
        n_solid += v == "SOLID"
        n_amb += v.startswith("AMBIGUOUS")
        n_suspect += v == "SUSPECT"
        print(f"{gid} | {a} <-> {b} | {s:.3f} | {alt:.3f}     | {margin:+.3f} | {str(ov):5s}   | {v}")
    print(f"\nConfirmed GIDs: {n_confirmed_gids} "
          f"(SOLID={n_solid} AMBIGUOUS={n_amb} SUSPECT={n_suspect}), "
          f"provisional assignments={prov}")
    print("Note: SOLID/AMBIGUOUS/SUSPECT judge appearance evidence only. "
          "Confirm by watching the videos (see `python tools/check_gid.py G0002`).")


def detail_gid(gid, tracklets, assigns, cands):
    sim_of, best_alt = build_index(cands)
    rows = [r for r in assigns if r["global_id"] == gid]
    if not rows:
        print(f"Unknown Global ID: {gid}")
        return
    print(f"=== {gid} ===")
    members = []
    for r in rows:
        t = tracklets.get(r["track_key"], {})
        members.append(r["track_key"])
        print(f"  {r['track_key']} | {r['camera_id']} | status={r['match_status']} "
              f"| sim={r['similarity_score']} | with={r['matched_track_key'] or '-'} "
              f"| time={t.get('start_timestamp', '?')}-{t.get('end_timestamp', '?')}s "
              f"| frames={t.get('start_frame', '?')}-{t.get('end_frame', '?')}")
    if len(members) == 2:
        a, b = members
        s = pair_sim(sim_of, a, b)
        alt = max(best_alt[a], best_alt[b])
        print(f"  pair similarity={s:.4f} next-best alternative={alt:.4f} "
              f"margin={s - alt:+.4f} -> {verdict(s - alt)}")
    print("  Video check: VLC Ctrl+T to each member's time range above "
          "(cam1.mp4 / cam4.mp4), or find the local-ID labels in "
          "outputs/cam1_tracked.mp4 / outputs/cam4_tracked.mp4.")


def detail_key(key, tracklets, assigns, cands):
    t = tracklets.get(key)
    if t is None:
        print(f"Unknown track key: {key}")
        return
    gid = next((r["global_id"] for r in assigns if r["track_key"] == key), "")
    print(f"=== {key} === cam={t['camera_id']} global_id={gid or '(none)'} "
          f"time={t['start_timestamp']}-{t['end_timestamp']}s")
    rows = [r for r in cands
            if r["track_key_a"] == key or r["track_key_b"] == key]
    scored = [r for r in rows if r["appearance_similarity"]]
    scored.sort(key=lambda r: float(r["appearance_similarity"]), reverse=True)
    print("  top-5 appearance matches:")
    for r in scored[:5]:
        other = r["track_key_b"] if r["track_key_a"] == key else r["track_key_a"]
        print(f"    {other} sim={r['appearance_similarity']} "
              f"decision={r['decision']} {r['rejection_reason']}")
    gated = len(rows) - len(scored)
    if gated:
        print(f"  (+{gated} gated-out pairs, see matching_candidates.csv)")


def main(argv):
    tracklets, assigns, cands = load()
    if len(argv) == 1:
        audit_all(tracklets, assigns, cands)
    elif argv[1] == "--key" and len(argv) == 3:
        detail_key(argv[2], tracklets, assigns, cands)
    elif len(argv) == 2:
        detail_gid(argv[1].upper(), tracklets, assigns, cands)
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
