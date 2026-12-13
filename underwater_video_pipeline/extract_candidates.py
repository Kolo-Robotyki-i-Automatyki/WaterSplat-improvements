#!/usr/bin/env python
"""Decode an iPhone HLG video, tonemap to SDR (libplacebo), and keep the sharpest
frame of every `window` consecutive frames. Writes JPGs + a CSV with per-frame metrics.

usage: extract_candidates.py VIDEO OUTDIR [--window 15] [--long-side 1920]
"""
import argparse
import csv
import json
import os
import subprocess
import sys

import cv2
import numpy as np


def probe(path):
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=width,height,r_frame_rate:stream_side_data=rotation", "-of", "json", path])
    s = json.loads(out)["streams"][0]
    rot = 0
    for sd in s.get("side_data_list", []) or []:
        if "rotation" in sd:
            rot = int(sd["rotation"])
    w, h = s["width"], s["height"]
    if abs(rot) in (90, 270):
        w, h = h, w
    num, den = map(int, s["r_frame_rate"].split("/"))
    return w, h, num / den


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("outdir")
    ap.add_argument("--window", type=int, default=15)
    ap.add_argument("--long-side", type=int, default=1920)
    args = ap.parse_args()

    w, h, fps = probe(args.video)
    s = args.long_side / max(w, h)
    ow, oh = int(round(w * s / 2) * 2), int(round(h * s / 2) * 2)
    name = os.path.splitext(os.path.basename(args.video))[0]
    os.makedirs(args.outdir, exist_ok=True)

    vf = (f"libplacebo=w={ow}:h={oh}:colorspace=bt709:color_primaries=bt709:color_trc=bt709:"
          f"range=pc:tonemapping=bt.2390:format=rgb24")
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-i", args.video, "-vf", vf,
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=ow * oh * 3 * 4)
    fsize = ow * oh * 3

    rows = []
    best = None  # (sharp, idx, frame, metrics)
    idx = 0
    while True:
        buf = proc.stdout.read(fsize)
        if len(buf) < fsize:
            break
        frame = np.frombuffer(buf, np.uint8).reshape(oh, ow, 3)
        small = cv2.resize(frame, (ow // 2, oh // 2), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
        sharp = float(cv2.Laplacian(gray, cv2.CV_32F).var())
        r, g, b = [small[..., i].astype(np.int16) for i in range(3)]
        blue_frac = float(((b - r) > 25).mean())
        metrics = dict(idx=idx, t=idx / fps, sharp=sharp, blue=blue_frac,
                       mean=float(gray.mean()))
        if best is None or sharp > best[0]:
            best = (sharp, idx, frame.copy(), metrics)
        idx += 1
        if idx % args.window == 0:
            fn = f"{name}_{best[1]:06d}.jpg"
            cv2.imwrite(os.path.join(args.outdir, fn), cv2.cvtColor(best[2], cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            rows.append(dict(file=fn, **best[3]))
            best = None
    proc.wait()
    with open(os.path.join(args.outdir, f"{name}_metrics.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["file", "idx", "t", "sharp", "blue", "mean"])
        wr.writeheader()
        wr.writerows(rows)
    print(f"{name}: {idx} frames decoded, {len(rows)} candidates, out {ow}x{oh}", file=sys.stderr)


if __name__ == "__main__":
    main()
