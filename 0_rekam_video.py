#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LANGKAH 0 - Rekam video uji (Anda berdiri sambil memegang objek).

Video disimpan SELALU dalam format side-by-side (kiri|kanan), dengan resolusi yang sama
dengan yang dipakai saat kalibrasi. Contoh (kamera stereo UVC 2 x 1280x720):

    python 0_rekam_video.py --source 0 --width 2560 --height 720 --mjpg --out video_uji.mp4

SPASI = mulai/stop rekam (ada hitung mundur supaya sempat berdiri di depan kamera),  Q = keluar.
"""
import argparse
import time

import cv2
import numpy as np

from common import StereoSource, add_source_args


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_source_args(ap)
    ap.add_argument("--out", default="video_uji.mp4")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--delay", type=float, default=5.0, help="hitung mundur sebelum merekam (detik)")
    args = ap.parse_args()

    src = StereoSource(args.source, args.left, args.right, args.layout, args.swap,
                       args.width, args.height, args.mjpg)
    writer, start_at, recording = None, None, False
    while True:
        ok, L, R = src.read()
        if not ok:
            break
        comb = np.hstack([L, R])
        vis = comb.copy()
        if start_at is not None and not recording and time.time() >= start_at:
            recording = True
            writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), args.fps,
                                     (comb.shape[1], comb.shape[0]))
        if recording:
            writer.write(comb)
            cv2.putText(vis, "REC", (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 4)
        elif start_at is not None:
            cv2.putText(vis, "Mulai dalam %.0f" % max(0, start_at - time.time()), (30, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 255), 4)
        s = min(1.0, 1400.0 / vis.shape[1])
        cv2.imshow("Rekam stereo (SPASI=rekam/stop, Q=keluar)", cv2.resize(vis, None, fx=s, fy=s))
        k = cv2.waitKey(1) & 0xFF
        if k in (ord("q"), 27):
            break
        if k == 32:
            if recording:
                break
            start_at = time.time() + args.delay
    if writer is not None:
        writer.release()
        print("Video tersimpan:", args.out)
    src.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
