#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LANGKAH 1 - Ambil pasangan gambar chessboard (kiri & kanan) untuk kalibrasi.

Dari kamera langsung (stereo UVC side-by-side 2 x 1280x720):
    python 1_ambil_chessboard.py --source 0 --width 2560 --height 720 --mjpg --pattern 9x6

Dari video rekaman chessboard (mode otomatis):
    python 1_ambil_chessboard.py --source kalibrasi.mp4 --pattern 9x6 --auto --step 5

Tombol:  SPASI = simpan pasangan (hanya jika kedua gambar mendeteksi chessboard)
         A     = nyalakan/matikan mode otomatis (simpan tiap papan sudah cukup bergeser)
         Q/ESC = selesai

Tips: kumpulkan >= 20 pasangan; papan harus utuh terlihat di KIRI dan KANAN; variasikan
jarak (dekat-jauh), posisi (pojok-pojok gambar), dan kemiringan (+-30 derajat). Pegang diam
sejenak saat menyimpan agar tidak blur. Jangan ubah fokus/zoom/resolusi kamera sesudahnya.
"""
import argparse
import glob
import os
import time

import cv2
import numpy as np

from common import StereoSource, add_source_args, find_corners, pair_consistent, parse_pattern


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_source_args(ap)
    ap.add_argument("--pattern", default="9x6", help="jumlah sudut DALAM chessboard, kolom x baris")
    ap.add_argument("--out", default="calib_images")
    ap.add_argument("--auto", action="store_true", help="simpan otomatis")
    ap.add_argument("--min-move", type=float, default=40.0,
                    help="mode auto: papan harus bergeser rata-rata sekian piksel dari gambar tersimpan sebelumnya")
    ap.add_argument("--interval", type=float, default=1.0, help="mode auto (kamera): jeda minimum antar simpan (detik)")
    ap.add_argument("--step", type=int, default=1, help="untuk file video: proses tiap N frame")
    ap.add_argument("--max-pairs", type=int, default=60)
    ap.add_argument("--no-show", action="store_true", help="tanpa jendela (harus bersama --auto)")
    args = ap.parse_args()

    pattern = parse_pattern(args.pattern)
    os.makedirs(args.out, exist_ok=True)
    idx = len(glob.glob(os.path.join(args.out, "left_*.png")))
    saved = 0
    show = not args.no_show
    auto = args.auto
    last_c, last_t, frame_no = None, 0.0, -1

    src = StereoSource(args.source, args.left, args.right, args.layout, args.swap,
                       args.width, args.height, args.mjpg)
    while True:
        ok, L, R = src.read()
        if not ok:
            break
        frame_no += 1
        if (not src.is_cam) and args.step > 1 and frame_no % args.step:
            continue
        gl = cv2.cvtColor(L, cv2.COLOR_BGR2GRAY)
        gr = cv2.cvtColor(R, cv2.COLOR_BGR2GRAY)
        okL, cL = find_corners(gl, pattern, fast=src.is_cam)
        okR, cR = find_corners(gr, pattern, fast=src.is_cam)
        both = okL and okR and pair_consistent(cL, cR, gl.shape[0])

        do_save = False
        if both and auto:
            moved = last_c is None or float(np.mean(np.linalg.norm(cL - last_c, axis=2))) > args.min_move
            timed = (not src.is_cam) or (time.time() - last_t >= args.interval)
            do_save = moved and timed

        if show:
            vl, vr = L.copy(), R.copy()
            if okL:
                cv2.drawChessboardCorners(vl, pattern, cL, True)
            if okR:
                cv2.drawChessboardCorners(vr, pattern, cR, True)
            vis = np.hstack([vl, vr])
            s = min(1.0, 1400.0 / vis.shape[1])
            vis = cv2.resize(vis, None, fx=s, fy=s)
            msg = "tersimpan: %d | kiri:%s kanan:%s | AUTO %s" % (
                idx, "OK" if okL else "--", "OK" if okR else "--", "ON" if auto else "OFF")
            cv2.putText(vis, msg, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 255, 0) if both else (0, 0, 255), 2)
            cv2.imshow("Ambil chessboard (SPASI=simpan, A=auto, Q=selesai)", vis)
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                break
            if k == ord("a"):
                auto = not auto
            if k == 32 and both:
                do_save = True

        if do_save:
            cv2.imwrite(os.path.join(args.out, "left_%03d.png" % idx), L)
            cv2.imwrite(os.path.join(args.out, "right_%03d.png" % idx), R)
            print("tersimpan pasangan #%d" % idx)
            idx += 1
            saved += 1
            last_c, last_t = cL.copy(), time.time()
            if saved >= args.max_pairs:
                break

    src.release()
    cv2.destroyAllWindows()
    print("Selesai. Pasangan baru: %d, total di folder '%s': %d (disarankan >= 20)" % (saved, args.out, idx))


if __name__ == "__main__":
    main()
