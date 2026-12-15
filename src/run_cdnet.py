"""Run a background subtractor on a CDnet 2014 image sequence and score masks.

CDnet ground-truth labels: 0=background, 50=shadow, 85=outside ROI,
170=unknown, 255=foreground. Only 0 and 255 are scored.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np


def make_subtractor(method: str, wrapper_dir: str | None):
    if method == "mog2":
        return cv2.createBackgroundSubtractorMOG2(
            history=500, varThreshold=16, detectShadows=True
        )
    if method == "knn":
        return cv2.createBackgroundSubtractorKNN(
            history=500, dist2Threshold=400.0, detectShadows=True
        )
    if method == "subsense":
        if wrapper_dir:
            sys.path.insert(0, str(Path(wrapper_dir).expanduser().resolve()))
        try:
            from Subsense import Subsense
            return Subsense()
        except Exception as exc:
            raise SystemExit(
                "SuBSENSE wrapper/native library could not be loaded. "
                "See docs/SUBSENSE_INTEGRATION.md. For baseline comparison, "
                "run --method mog2 or --method knn."
            ) from exc
    raise ValueError(method)


def read_temporal_roi(sequence: Path, count: int) -> tuple[int, int]:
    path = sequence / "temporalROI.txt"
    if not path.exists():
        return 1, count
    values = [int(x) for x in path.read_text().split() if x.strip()]
    return (values[0], values[1]) if len(values) >= 2 else (1, count)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence", required=True, help="CDnet sequence folder")
    parser.add_argument("--method", choices=("subsense", "mog2", "knn"), default="mog2")
    parser.add_argument("--wrapper-dir", default=None)
    parser.add_argument("--output-dir", default="results/cdnet")
    parser.add_argument("--max-frames", type=int, default=0, help="0 means all available frames")
    parser.add_argument("--warmup", type=int, default=150, help="Initial frames used for model warm-up")
    args = parser.parse_args()

    sequence = Path(args.sequence)
    input_dir, gt_dir = sequence / "input", sequence / "groundtruth"
    if not input_dir.is_dir() or not gt_dir.is_dir():
        raise SystemExit("Expected sequence/input and sequence/groundtruth directories.")
    frame_paths = sorted(input_dir.glob("*.jpg"))
    if not frame_paths:
        frame_paths = sorted(input_dir.glob("*.png"))
    if not frame_paths:
        raise SystemExit(f"No JPEG/PNG frames found in {input_dir}")

    first = cv2.imread(str(frame_paths[0]))
    if first is None:
        raise SystemExit("Could not read the first input frame.")
    height, width = first.shape[:2]
    roi_path = sequence / "ROI.bmp"
    roi = cv2.imread(str(roi_path), cv2.IMREAD_GRAYSCALE) if roi_path.exists() else None
    if roi is not None and roi.shape != (height, width):
        raise SystemExit("ROI dimensions do not match input frames.")

    output_dir = Path(args.output_dir) / sequence.name / args.method
    masks_dir = output_dir / "masks"
    masks_dir.mkdir(parents=True, exist_ok=True)
    subtractor = make_subtractor(args.method, args.wrapper_dir)
    start_frame, end_frame = read_temporal_roi(sequence, len(frame_paths))

    tp = fp = fn = tn = 0
    scored = 0
    processed = 0
    elapsed = 0.0
    timing_path = output_dir / "timing.csv"

    try:
        with timing_path.open("w", newline="", encoding="utf-8") as handle:
            timing_writer = csv.writer(handle)
            timing_writer.writerow(["frame_number", "processing_time_seconds"])
            for index, frame_path in enumerate(frame_paths, start=1):
                if args.max_frames and processed >= args.max_frames:
                    break
                frame = cv2.imread(str(frame_path))
                if frame is None:
                    print(f"Skipping unreadable frame: {frame_path.name}")
                    continue
                tick = time.perf_counter()
                raw = subtractor.apply(frame)
                duration = time.perf_counter() - tick
                elapsed += duration
                processed += 1
                timing_writer.writerow([index, f"{duration:.6f}"])

                prediction = (raw > 200).astype(np.uint8)
                if roi is not None:
                    prediction[roi == 0] = 0
                mask_out = (prediction * 255).astype(np.uint8)
                cv2.imwrite(str(masks_dir / f"{frame_path.stem}.png"), mask_out)

                gt_path = gt_dir / f"{frame_path.stem}.png"
                if not gt_path.exists():
                    gt_path = gt_dir / f"{frame_path.stem}.bmp"
                if index < start_frame or index > end_frame or not gt_path.exists():
                    continue
                gt = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE)
                if gt is None or gt.shape != prediction.shape:
                    continue

                valid = np.logical_or(gt == 0, gt == 255)
                if roi is not None:
                    valid &= roi > 0
                truth = gt == 255
                pred = prediction == 1
                tp += int(np.logical_and(valid, np.logical_and(truth, pred)).sum())
                fp += int(np.logical_and(valid, np.logical_and(~truth, pred)).sum())
                fn += int(np.logical_and(valid, np.logical_and(truth, ~pred)).sum())
                tn += int(np.logical_and(valid, np.logical_and(~truth, ~pred)).sum())
                scored += 1
    finally:
        if hasattr(subtractor, "release"):
            subtractor.release()

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    fps = processed / elapsed if elapsed else 0.0

    summary = (
        f"Sequence: {sequence.name}\nMethod: {args.method}\n"
        f"Frames processed: {processed}\nFrames scored: {scored}\n"
        f"Warm-up setting: {args.warmup} (note: subtractor initializes on first frame)\n"
        f"TP: {tp}\nFP: {fp}\nFN: {fn}\nTN: {tn}\n"
        f"Precision: {precision:.6f}\nRecall: {recall:.6f}\n"
        f"F1-score: {f1:.6f}\nIoU: {iou:.6f}\n"
        f"Processing time (seconds): {elapsed:.6f}\nFPS (algorithm call time): {fps:.3f}\n"
        "Scoring rule: CDnet labels 0 and 255 only; labels 50, 85 and 170 excluded.\n"
    )
    (output_dir / "summary.txt").write_text(summary, encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
