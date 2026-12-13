#!/usr/bin/env python
"""[kraquasplat | gsplat] video of the shared synthetic path. usage: compose_path_video.py NAME KRAQ_LABEL"""
import glob, subprocess, sys
import cv2, numpy as np
name, klabel = sys.argv[1], sys.argv[2]
W = "/home/sebastian/Desktop/kolo/work"
fps = str(int(np.load(f"{W}/paths/{name}.npz")["fps"]))
kr = sorted(glob.glob(f"{W}/renders_newpath/{name}_kraq/*.jpg")); gs = sorted(glob.glob(f"{W}/renders_newpath/{name}_gsplat/*.jpg"))
assert len(kr) == len(gs), (len(kr), len(gs))
pw, ph = 1280, 720
def lab(im, text):
    im = cv2.resize(cv2.imread(im), (pw, ph), interpolation=cv2.INTER_AREA)
    cv2.rectangle(im, (0, 0), (len(text) * 15 + 16, 38), (0, 0, 0), -1)
    cv2.putText(im, text, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    return im
out = f"{W}/results/{name}_newpath_side_by_side.mp4"
p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{2*pw}x{ph}", "-r", fps,
                      "-i", "-", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
for a, b in zip(kr, gs):
    p.stdin.write(np.hstack([lab(a, klabel), lab(b, "gsplat 1.6 (3DGS, AA)")]).tobytes())
p.stdin.close(); p.wait()
subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", out, "-vf", "scale=1920:-2", "-c:v", "libx264", "-crf", "26", "-preset", "slow",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", f"{W}/results/small/{name}_newpath_side_by_side_1920.mp4"], check=True)
print(out, len(kr), "frames")
