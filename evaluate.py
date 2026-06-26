"""
evaluate.py — Correct scoring matching the Tracking Olympiad rules exactly.

Streak multipliers:
  0-19 consecutive correct frames -> x1
  20-39 -> x2
  40-59 -> x3
  60-100 -> x4

Penalties:
  Wrong hexbug count in frame: -100
  ID swap (wrong ID assignment): -50
"""

import pandas as pd
import numpy as np
import glob
import os
from scipy.optimize import linear_sum_assignment


def distance_to_points(d):
    """Points based on Euclidean distance in pixels."""
    if d <= 0:
        return 100
    if d <= 5:
        return 50
    if d <= 10:
        return 25
    if d <= 15:
        return 15
    if d <= 20:
        return 10
    if d <= 25:
        return 1
    return 0


def streak_multiplier(streak_length):
    """
    Multiplier based on consecutive correct frames.
    Corrected per rules:
      0-19  -> x1
      20-39 -> x2
      40-59 -> x3
      60+   -> x4
    """
    if streak_length >= 60:
        return 4
    if streak_length >= 40:
        return 3
    if streak_length >= 20:
        return 2
    return 1


def score_video(pred_csv, gt_csv, verbose=False):
    """Score predictions against ground truth. Returns total score."""
    pred = pd.read_csv(pred_csv)
    gt = pd.read_csv(gt_csv)

    for df in [pred, gt]:
        if "Unnamed: 0" in df.columns:
            df.drop(columns=["Unnamed: 0"], inplace=True)
        df.columns = [c.strip() for c in df.columns]

    required = ["t", "hexbug", "x", "y"]
    for df, name in [(pred, "pred"), (gt, "gt")]:
        for col in required:
            if col not in df.columns:
                raise ValueError(
                    f"{name} missing column '{col}'. "
                    f"Got: {list(df.columns)}"
                )

    total = 0
    frame_stats = []

    # Streak tracking: gt_id -> consecutive correct count
    streaks = {}
    # ID mapping: gt_id -> established pred_id
    id_mapping = {}

    all_frames = sorted(gt["t"].unique())

    for t in all_frames:
        p_frame = pred[pred["t"] == t]
        g_frame = gt[gt["t"] == t]

        n_pred = len(p_frame)
        n_gt = len(g_frame)

        frame_score = 0
        frame_penalties = 0

        # PENALTY: Wrong number of hexbugs
        if n_pred != n_gt:
            penalty = -100
            total += penalty
            frame_penalties += penalty
            if verbose:
                print(
                    f"  Frame {t}: COUNT MISMATCH "
                    f"pred={n_pred} gt={n_gt} -> {penalty}"
                )

        if n_pred == 0 or n_gt == 0:
            # Reset all streaks if we miss a frame entirely
            for gid in streaks:
                streaks[gid] = 0
            frame_stats.append(
                {
                    "frame": t,
                    "score": frame_penalties,
                    "penalties": frame_penalties,
                    "matches": 0,
                }
            )
            continue

        # Build cost matrix
        gt_pts = g_frame[["x", "y"]].values.astype(float)
        pred_pts = p_frame[["x", "y"]].values.astype(float)

        n = max(n_gt, n_pred)
        cost = np.full((n, n), 1e6)
        for i in range(n_gt):
            for j in range(n_pred):
                cost[i, j] = np.sqrt(
                    (gt_pts[i, 0] - pred_pts[j, 0]) ** 2
                    + (gt_pts[i, 1] - pred_pts[j, 1]) ** 2
                )

        gt_indices, pred_indices = linear_sum_assignment(cost)

        matched_gt_ids = set()
        for gi, pi in zip(gt_indices, pred_indices):
            if gi >= n_gt or pi >= n_pred:
                continue

            d = cost[gi, pi]
            gt_id = int(g_frame.iloc[gi]["hexbug"])
            pred_id = int(p_frame.iloc[pi]["hexbug"])
            matched_gt_ids.add(gt_id)

            base = distance_to_points(d)

            # ID consistency
            if gt_id not in id_mapping:
                id_mapping[gt_id] = pred_id
                streaks[gt_id] = 0
            elif id_mapping[gt_id] != pred_id:
                # ID swap penalty
                penalty = -50
                total += penalty
                frame_penalties += penalty
                id_mapping[gt_id] = pred_id
                streaks[gt_id] = 0
                if verbose:
                    print(
                        f"  Frame {t}: ID SWAP GT{gt_id} "
                        f"-> PRED{pred_id} ({penalty})"
                    )

            # Apply streak multiplier
            if base > 0:
                streaks[gt_id] = streaks.get(gt_id, 0) + 1
            else:
                streaks[gt_id] = 0

            mult = streak_multiplier(streaks[gt_id])
            points = base * mult
            total += points
            frame_score += points

            if verbose and (base > 0 or d > 25):
                print(
                    f"  Frame {t}: GT{gt_id} vs PRED{pred_id} "
                    f"d={d:.1f}px base={base} streak={streaks[gt_id]} "
                    f"x{mult} -> +{points}"
                )

        # Reset streaks for unmatched GT IDs
        for gid in list(streaks.keys()):
            if gid not in matched_gt_ids:
                streaks[gid] = 0

        frame_stats.append(
            {
                "frame": t,
                "score": frame_score + frame_penalties,
                "base_points": frame_score,
                "penalties": frame_penalties,
            }
        )

    return total, frame_stats


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pred", default="predictions", help="Prediction CSVs folder"
    )
    parser.add_argument(
        "--gt", default="training_data", help="Ground truth CSVs folder"
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true", help="Per-frame details"
    )
    args = parser.parse_args()

    pred_files = sorted(glob.glob(os.path.join(args.pred, "*.csv")))
    if not pred_files:
        print(f"No prediction CSVs found in {args.pred}")
        return

    grand_total = 0
    video_scores = []

    for pred_path in pred_files:
        name = os.path.basename(pred_path)
        gt_path = os.path.join(args.gt, name)

        if not os.path.exists(gt_path):
            print(f"SKIP {name}: no matching GT")
            continue

        print(f"\n{'='*60}")
        print(f"Scoring: {name}")
        print(f"{'='*60}")

        try:
            score, stats = score_video(pred_path, gt_path, args.verbose)
            grand_total += score
            video_scores.append((name, score))

            n_frames = len(stats)
            total_penalties = sum(s["penalties"] for s in stats)
            print(f"  Frames: {n_frames}")
            print(f"  Penalties: {total_penalties}")
            print(f"  SCORE: {score}")

        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback

            traceback.print_exc()

    print(f"\n{'='*60}")
    print("SUMMARY:")
    for name, score in video_scores:
        print(f"  {name}: {score}")
    print(f"\nGRAND TOTAL: {grand_total}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()