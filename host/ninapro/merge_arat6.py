"""Merge NinaPro DB2 E1 (Exercise B) and E2 (Exercise C) into a rest-balanced
6-gesture + Rest subset matching the thesis ARAT + easy gesture set:

    0  -> Rest
    1  -> B1  (Thumb up, E1 id 1)
    5  -> B5  (Abduction of all fingers / 5-finger extension, E1 id 5)
    6  -> B6  (Fingers flexed together in fist, E1 id 6)
    19 -> C2  (Small diameter grasp / board marker grip, E2 id 19)
    27 -> C10 (Power sphere grasp / tennis ball grasp, E2 id 27)
    31 -> C14 (Prismatic pinch grasp / coin pinch, E2 id 31)

For each target gesture, we extract the contiguous recording block spanning all
6 repetitions (with up to `pad_sec` of flanking Rest on each side, without ever
touching another gesture) and cap any oversized inter-repetition Rest gap so
Rest stays balanced (~45-55% of total samples, matching natural NinaPro DB2).

Saves ``S{s}_ARAT6_A1.mat`` inside ``<data_root>/DB2_s{s}/`` with all standard
DB2 fields plus ``session_id`` (1=E1, 2=E2) and ``block_id`` (0..5) so sliding
windows never cross splice boundaries and train/val/test Rest is balanced
across both sessions.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import scipy.io as sio

FS = 2000
E1_TARGETS = (1, 5, 6)       # B1, B5, B6
E2_TARGETS = (19, 27, 31)    # C2, C10, C14
GESTURE_NAMES = {
    0: "Rest",
    1: "B1_ThumbUp",
    5: "B5_OpenHand",
    6: "B6_Fist",
    19: "C2_CylGrip",
    27: "C10_SphereGrasp",
    31: "C14_Pinch",
}


def _extract_gesture_block(
    d: dict,
    target_lab: int,
    *,
    max_rest_gap_samples: int,
    edge_pad_samples: int,
) -> dict[str, np.ndarray]:
    """Extract all 6 reps of `target_lab` plus balanced flanking/internal Rest."""
    rs = d["restimulus"].ravel()
    rr = d["rerepetition"].ravel()
    n = len(rs)

    # Locate contiguous runs of `restimulus`.
    changes = np.flatnonzero(np.diff(rs) != 0) + 1
    starts = np.concatenate([[0], changes])
    ends = np.concatenate([changes, [n]])

    target_runs = [i for i, s in enumerate(starts) if int(rs[s]) == target_lab]
    if not target_runs:
        raise ValueError(f"Label {target_lab} not found")

    # Build a list of contiguous (start, end) slices to keep within this gesture's
    # span, capping any long Rest pause so Rest doesn't overwhelm active gestures.
    keep_slices: list[tuple[int, int]] = []
    first_i, last_i = target_runs[0], target_runs[-1]

    # Leading rest immediately before first rep (clamped to previous rest run).
    if first_i > 0 and int(rs[starts[first_i - 1]]) == 0:
        r0 = max(int(starts[first_i - 1]), int(starts[first_i]) - edge_pad_samples)
        keep_slices.append((r0, int(starts[first_i])))

    for idx in range(first_i, last_i + 1):
        s, e = int(starts[idx]), int(ends[idx])
        lab = int(rs[s])
        if lab == target_lab:
            keep_slices.append((s, e))
        elif lab == 0:
            # Keep balanced internal rest (split half after prev rep, half before next).
            if e - s <= max_rest_gap_samples:
                keep_slices.append((s, e))
            else:
                half = max_rest_gap_samples // 2
                keep_slices.append((s, s + half))
                keep_slices.append((e - (max_rest_gap_samples - half), e))
        else:
            # Should not happen inside one gesture block, but never include other labels.
            continue

    # Trailing rest immediately after last rep (clamped to next rest run).
    if last_i + 1 < len(starts) and int(rs[starts[last_i + 1]]) == 0:
        r1 = min(int(ends[last_i + 1]), int(ends[last_i]) + edge_pad_samples)
        keep_slices.append((int(ends[last_i]), r1))

    # Merge adjacent slices so contiguous segments stay unbroken.
    merged: list[tuple[int, int]] = []
    for s, e in keep_slices:
        if e <= s:
            continue
        if merged and merged[-1][1] == s:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))

    idx_arr = np.concatenate([np.arange(s, e, dtype=np.int64) for s, e in merged])
    # Assign a contiguous segment id (incremented whenever slices weren't adjacent)
    # so sliding windows never cross an internal rest trim seam either.
    seg_ids = np.concatenate([
        np.full(e - s, k, dtype=np.int32) for k, (s, e) in enumerate(merged)
    ])

    out = {
        "emg": np.asarray(d["emg"][idx_arr], dtype=np.float32),
        "acc": np.asarray(d["acc"][idx_arr], dtype=np.float32),
        "restimulus": np.asarray(rs[idx_arr], dtype=np.int16).reshape(-1, 1),
        "rerepetition": np.asarray(rr[idx_arr], dtype=np.int16).reshape(-1, 1),
        "stimulus": np.asarray(d["stimulus"].ravel()[idx_arr], dtype=np.int16).reshape(-1, 1),
        "repetition": np.asarray(d["repetition"].ravel()[idx_arr], dtype=np.int16).reshape(-1, 1),
        "subseg_id": seg_ids.reshape(-1, 1),
    }
    if "inclin" in d:
        out["inclin"] = np.asarray(d["inclin"][idx_arr], dtype=np.float32)
    return out


def merge_subject(data_root: Path, subject: int, rest_ratio_cap_sec: float = 3.0, edge_pad_sec: float = 1.5) -> Path:
    subj_dir = data_root / f"DB2_s{subject}"
    p1 = subj_dir / f"S{subject}_E1_A1.mat"
    p2 = subj_dir / f"S{subject}_E2_A1.mat"
    if not p1.is_file() or not p2.is_file():
        raise FileNotFoundError(f"Missing E1/E2 for subject {subject} in {subj_dir}")

    d1 = sio.loadmat(str(p1))
    d2 = sio.loadmat(str(p2))

    max_gap = int(round(rest_ratio_cap_sec * FS))
    edge_pad = int(round(edge_pad_sec * FS))

    blocks = []
    seg_offset = 0
    for block_id, (sess, d, lab) in enumerate(
        [(1, d1, l) for l in E1_TARGETS] + [(2, d2, l) for l in E2_TARGETS]
    ):
        blk = _extract_gesture_block(
            d, lab, max_rest_gap_samples=max_gap, edge_pad_samples=edge_pad
        )
        n_b = len(blk["emg"])
        blk["session_id"] = np.full((n_b, 1), sess, dtype=np.int8)
        blk["block_id"] = np.full((n_b, 1), block_id, dtype=np.int8)
        blk["segment_id"] = (blk.pop("subseg_id") + seg_offset).astype(np.int32)
        seg_offset = int(blk["segment_id"].max()) + 1
        blocks.append(blk)

    keys = list(blocks[0].keys())
    merged = {k: np.concatenate([b[k] for b in blocks], axis=0) for k in keys}
    merged["subject"] = np.array([[subject]], dtype=np.int16)
    merged["exercise"] = np.array([[12]], dtype=np.int16)  # merged E1+E2

    out_path = subj_dir / f"S{subject}_ARAT6_A1.mat"
    sio.savemat(str(out_path), merged, do_compression=True)

    rs = merged["restimulus"].ravel()
    n_tot = len(rs)
    n_rest = int((rs == 0).sum())
    counts = {GESTURE_NAMES[k]: int((rs == k).sum()) for k in (0, *E1_TARGETS, *E2_TARGETS)}
    print(
        f"S{subject}: wrote {out_path.name} ({n_tot} samples = {n_tot/FS:.1f}s, "
        f"Rest={100*n_rest/n_tot:.1f}%) | "
        + ", ".join(f"{k.split('_')[0]}={v//200}w" for k, v in counts.items())
    )
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--subjects", type=str, default="1,2,3,4,5")
    ap.add_argument("--max-rest-gap-sec", type=float, default=3.0)
    ap.add_argument("--edge-pad-sec", type=float, default=1.5)
    args = ap.parse_args()

    for s in [int(x) for x in args.subjects.split(",") if x.strip()]:
        merge_subject(args.data_root, s, args.max_rest_gap_sec, args.edge_pad_sec)


if __name__ == "__main__":
    main()
