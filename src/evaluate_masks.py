"""Evaluate binary foreground masks against ground-truth masks."""
from pathlib import Path
import argparse
import cv2
import numpy as np


def calculate_scores(gt, pred):
    gt, pred = gt > 0, pred > 0
    tp = int(np.logical_and(gt, pred).sum())
    fp = int(np.logical_and(~gt, pred).sum())
    fn = int(np.logical_and(gt, ~pred).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    return precision, recall, f1, iou


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ground-truth", required=True)
    parser.add_argument("--predicted", required=True)
    args = parser.parse_args()
    gt_dir, pred_dir = Path(args.ground_truth), Path(args.predicted)
    files = sorted(p for p in gt_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"})
    results = []
    for gt_path in files:
        pred_path = pred_dir / gt_path.name
        if not pred_path.exists():
            print(f"Missing prediction: {pred_path.name}")
            continue
        gt = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE)
        pred = cv2.imread(str(pred_path), cv2.IMREAD_GRAYSCALE)
        if gt is None or pred is None or gt.shape != pred.shape:
            print(f"Skipping unreadable or mismatched pair: {gt_path.name}")
            continue
        results.append(calculate_scores(gt, pred))
    if not results:
        raise SystemExit("No valid matching mask pairs found.")
    means = np.mean(results, axis=0)
    print(f"Evaluated pairs: {len(results)}")
    for name, value in zip(("Precision", "Recall", "F1-score", "IoU"), means):
        print(f"Mean {name}: {value:.4f}")


if __name__ == "__main__":
    main()
