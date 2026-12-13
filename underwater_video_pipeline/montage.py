#!/usr/bin/env python
"""usage: montage.py OUT.jpg COLS THUMB_W img1 img2 ...  (labels each tile with its file stem)"""
import sys, os, cv2, numpy as np
out, cols, tw = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
tiles = []
for p in sys.argv[4:]:
    im = cv2.imread(p)
    s = tw / max(im.shape[:2]); im = cv2.resize(im, (int(im.shape[1]*s), int(im.shape[0]*s)))
    can = np.zeros((tw, tw, 3), np.uint8); can[:im.shape[0], :im.shape[1]] = im
    cv2.putText(can, os.path.basename(p)[-10:-4], (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    tiles.append(can)
while len(tiles) % cols: tiles.append(np.zeros_like(tiles[0]))
rows = [np.hstack(tiles[i:i+cols]) for i in range(0, len(tiles), cols)]
cv2.imwrite(out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
