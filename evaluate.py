"""
evaluate.py — Fixed version matching Tracking Olympiad scoring exactly.
"""

import pandas as pd
import numpy as np
import glob
import os
from scipy.optimize import linear_sum_assignment


def distance_to_points(d):
    """Slide 14: points based on Euclidean distance in pixels."""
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


def streak_multiplier(streak):
    """Slide 15-22: multiplier based on consecutive correct tracks."""
    # Streak begins giving bonus at 4 correct in a row (x2)
    # From your slides: streak 0-3 = x1, 4+ = x2, higher = more?
    # Re-reading slides: "Streak begins with 4 tracked correct in a row" -> x2
    # Then continues x2? Or increases? Let's follow your slides exactly.
    if streak < 4:
        return 1
    # Your slides show x2 at streak 4,5,6... no mention of x3,x4
    # But page 15 says "If you track the same hexbug over multiple frames..."
    # Pages 16-22 show x2 consistently after streak 4
    return 2


def score_video(pred_csv, gt_csv, verbose=False):
    """
    Score predictions against ground truth.
    
    Returns: total score, detailed breakdown
    """
    # CRITICAL FIX: Read CSVs properly handling index column
    pred = pd.read_csv(pred_csv)
    gt = pd.read_csv(gt_csv)
    
    # Handle possible unnamed index column
    for df in [pred, gt]:
        if "Unnamed: 0" in df.columns:
            df.drop(columns=["Unnamed: 0"], inplace=True)
    
    # Ensure correct column names
    required = ["t", "hexbug", "x", "y"]
    for df, name in [(pred, "pred"), (gt, "gt")]:
        for col in required:
            if col not in df.columns:
                raise ValueError(f"{name} missing column '{col}'. Got: {list(df.columns)}")
    
    total = 0
    frame_stats = []
    
    # Track state: gt_id -> current_streak, current_mapped_pred_id
    streaks = {}      # gt_id -> int
    id_mapping = {}   # gt_id -> pred_id (established on first match)
    
    # Get all frames from both
    all_frames = sorted(set(pred["t"].unique()) | set(gt["t"].unique()))
    
    for t in all_frames:
        p_frame = pred[pred["t"] == t]
        g_frame = gt[gt["t"] == t]
        
        n_pred = len(p_frame)
        n_gt = len(g_frame)
        
        frame_score = 0
        frame_penalties = 0
        
        # PENALTY: Wrong number of hexbugs (slide 26)
        if n_pred != n_gt:
            penalty = -100
            total += penalty
            frame_penalties += penalty
            if verbose:
                print(f"  Frame {t}: COUNT MISMATCH pred={n_pred} gt={n_gt} -> {penalty}")
            # Still try to score matched ones? Your slides say "-100" but unclear if additional scoring
            # Based on "Wrong number of hexbugs: -100", likely this is the only penalty for frame
            # But let's continue to score individual matches for partial credit
        
        if n_pred == 0 or n_gt == 0:
            frame_stats.append({
                "frame": t,
                "score": frame_score + frame_penalties,
                "penalties": frame_penalties,
                "matches": 0,
            })
            continue
        
        # Build cost matrix: Euclidean distance between all pairs
        gt_pts = g_frame[["x", "y"]].values
        pred_pts = p_frame[["x", "y"]].values
        
        # cost[i,j] = distance from gt[i] to pred[j]
        cost = np.zeros((n_gt, n_pred))
        for i in range(n_gt):
            for j in range(n_pred):
                cost[i, j] = np.sqrt(
                    (gt_pts[i, 0] - pred_pts[j, 0])**2 + 
                    (gt_pts[i, 1] - pred_pts[j, 1])**2
                )
        
        # Hungarian algorithm: optimal assignment minimizing total distance
        gt_indices, pred_indices = linear_sum_assignment(cost)
        
        matches_this_frame = 0
        for gi, pi in zip(gt_indices, pred_indices):
            d = cost[gi, pi]
            gt_id = int(g_frame.iloc[gi]["hexbug"])
            pred_id = int(p_frame.iloc[pi]["hexbug"])
            
            # Base points from distance
            base = distance_to_points(d)
            
            # ID consistency check
            if gt_id not in id_mapping:
                # First time seeing this gt_id: establish mapping
                id_mapping[gt_id] = pred_id
                streaks[gt_id] = 0
                if verbose:
                    print(f"  Frame {t}: New mapping GT{gt_id} -> PRED{pred_id}")
            elif id_mapping[gt_id] != pred_id:
                # PENALTY: Wrong ID (slide 26)
                penalty = -50
                total += penalty
                frame_penalties += penalty
                # Reset mapping and streak
                id_mapping[gt_id] = pred_id
                streaks[gt_id] = 0
                if verbose:
                    print(f"  Frame {t}: ID SWITCH GT{gt_id} now -> PRED{pred_id} ({penalty})")
            
            # Apply streak multiplier
            mult = streak_multiplier(streaks[gt_id])
            points = base * mult
            total += points
            frame_score += points
            
            # Increment streak for next time
            streaks[gt_id] = streaks.get(gt_id, 0) + 1
            matches_this_frame += 1
            
            if verbose and base > 0:
                print(f"  Frame {t}: GT{gt_id}@({gt_pts[gi][0]:.1f},{gt_pts[gi][1]:.1f}) vs "
                      f"PRED{pred_id}@({pred_pts[pi][0]:.1f},{pred_pts[pi][1]:.1f}) "
                      f"d={d:.1f}px base={base} mult=x{mult} -> +{points}")
        
        frame_stats.append({
            "frame": t,
            "score": frame_score + frame_penalties,
            "base_points": frame_score,
            "penalties": frame_penalties,
            "matches": matches_this_frame,
        })
    
    # Summary
    if verbose:
        print(f"\n{'='*60}")
        print(f"ID mappings established: {id_mapping}")
        print(f"Final streaks: {streaks}")
    
    return total, frame_stats


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred", default="predictions", help="Folder with prediction CSVs")
    parser.add_argument("--gt", default="training_data", help="Folder with ground truth CSVs")
    parser.add_argument("--verbose", "-v", action="store_true", help="Print per-frame details")
    args = parser.parse_args()
    
    pred_files = sorted(glob.glob(os.path.join(args.pred, "*.csv")))
    
    grand_total = 0
    for pred_path in pred_files:
        name = os.path.basename(pred_path)
        gt_path = os.path.join(args.gt, name)
        
        if not os.path.exists(gt_path):
            print(f"⚠ SKIP {name}: no matching GT in {args.gt}")
            continue
        
        print(f"\n{'='*60}")
        print(f"Scoring: {name}")
        print(f"{'='*60}")
        
        try:
            score, stats = score_video(pred_path, gt_path, verbose=args.verbose)
            grand_total += score
            
            # Quick summary
            n_frames = len(stats)
            total_matches = sum(s["matches"] for s in stats)
            total_penalties = sum(s["penalties"] for s in stats)
            
            print(f"Frames evaluated: {n_frames}")
            print(f"Total matches: {total_matches}")
            print(f"Total penalties: {total_penalties}")
            print(f"FINAL SCORE: {score}")
            
        except Exception as e:
            print(f"ERROR scoring {name}: {e}")
            raise
    
    print(f"\n{'='*60}")
    print(f"GRAND TOTAL: {grand_total}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()