"""Run SuBSENSE or an OpenCV background-subtraction baseline on a video.

SuBSENSE requires the native library and Python wrapper described in README.md.
This script never silently substitutes a baseline for SuBSENSE.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np


def load_subsense(wrapper_dir: str | None):
    if wrapper_dir:
        sys.path.insert(0, str(Path(wrapper_dir).expanduser().resolve()))
    try:
        from Subsense import Subsense  # type: ignore
    except Exception as exc:
        raise RuntimeError(
            "Could not import the SuBSENSE Python wrapper. Build the native "
            "library and make Subsense.py/libSubsense available; see README.md. "
            "For a baseline run, pass --method mog2 or --method knn."
        ) from exc
    return Subsense()


def create_subtractor(method: str, wrapper_dir: str | None):
    if method == "subsense":
        return load_subsense(wrapper_dir)
    if method == "mog2":
        return cv2.createBackgroundSubtractorMOG2(
            history=500, varThreshold=16, detectShadows=True
        )
    if method == "knn":
        return cv2.createBackgroundSubtractorKNN(
            history=500, dist2Threshold=400.0, detectShadows=True
        )
    raise ValueError(f"Unsupported method: {method}")


def clean_mask(mask: np.ndarray) -> np.ndarray:
    """Apply light morphological cleanup without changing the source frame."""
    binary = np.where(mask > 200, 255, 0).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    return binary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Input video file")
    parser.add_argument("--output-dir", default="results", help="Output folder")
    parser.add_argument(
        "--method", choices=("subsense", "mog2", "knn"), default="subsense"
    )
    parser.add_argument(
        "--wrapper-dir",
        default=None,
        help="Directory containing Subsense.py and the compiled libSubsense",
    )
    parser.add_argument(
        "--max-frames", type=int, default=0,
        help="Optional frame limit; 0 processes the complete video",
    )
    args = parser.parse_args()

    video_path = Path(args.input).expanduser()
    if not video_path.is_file():
        raise SystemExit(f"Input video not found: {video_path}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {video_path}")

    fps_in = cap.get(cv2.CAP_PROP_FPS) or 0.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    stem = video_path.stem
    mask_path = output_dir / f"{stem}_{args.method}_mask.mp4"
    overlay_path = output_dir / f"{stem}_{args.method}_overlay.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out_mask = cv2.VideoWriter(str(mask_path), fourcc, fps_in or 25.0, (width, height), False)
    out_overlay = cv2.VideoWriter(str(overlay_path), fourcc, fps_in or 25.0, (width, height))

    subtractor = create_subtractor(args.method, args.wrapper_dir)
    frame_count = 0
    elapsed = 0.0
    csv_path = output_dir / f"{stem}_{args.method}_timing.csv"

    try:
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["frame", "processing_time_seconds"])
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                start = time.perf_counter()
                raw_mask = subtractor.apply(frame)
                mask = clean_mask(raw_mask)
                duration = time.perf_counter() - start
                elapsed += duration
                frame_count += 1
                writer.writerow([frame_count, f"{duration:.6f}"])

                overlay = frame.copy()
                overlay[mask > 0] = (0, 255, 0)
                out_mask.write(mask)
                out_overlay.write(overlay)

                if args.max_frames and frame_count >= args.max_frames:
                    break
    finally:
        cap.release()
        out_mask.release()
        out_overlay.release()
        if hasattr(subtractor, "release"):
            subtractor.release()

    avg_fps = frame_count / elapsed if elapsed > 0 else 0.0
    summary_path = output_dir / f"{stem}_{args.method}_summary.txt"
    summary_path.write_text(
        f"Input video: {video_path}\n"
        f"Method: {args.method}\n"
        f"Frames processed: {frame_count}\n"
        f"Frame size: {width} x {height}\n"
        f"Input FPS metadata: {fps_in:.3f}\n"
        f"Processing time (seconds): {elapsed:.3f}\n"
        f"Average processing FPS: {avg_fps:.3f}\n",
        encoding="utf-8",
    )
    print(f"Processed {frame_count} frames using {args.method}.")
    print(f"Mask video: {mask_path}")
    print(f"Overlay video: {overlay_path}")
    print(f"Timing CSV: {csv_path}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
