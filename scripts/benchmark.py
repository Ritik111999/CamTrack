#!/usr/bin/env python3
"""Performance benchmark for VisionTrack AI CV engine."""

import argparse
import time

import cv2
import numpy as np

from app.services.detection_service import DetectionService


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", type=int, default=100)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    svc = DetectionService(
        image_size=args.image_size,
        conf=0.35,
        iou=0.5,
        device=args.device,
    )
    svc.load()

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    # warm-up
    svc.track_frame(frame, "bench", "sess", 0, time.time(), draw=False)

    latencies = []
    t0 = time.perf_counter()
    for i in range(args.frames):
        r = svc.track_frame(frame, "bench", "sess", i, time.time(), draw=False)
        latencies.append(r.inference_time_ms)
    total = time.perf_counter() - t0

    print(f"Frames: {args.frames}")
    print(f"Total time: {total:.3f}s")
    print(f"Inference FPS: {args.frames / total:.2f}")
    print(f"Avg latency: {sum(latencies)/len(latencies):.2f} ms")
    print(f"Max latency: {max(latencies):.2f} ms")
    print(f"Device: {args.device}, Image size: {args.image_size}")


if __name__ == "__main__":
    main()
