#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LANGKAH 2 - Kalibrasi kamera kiri, kamera kanan, lalu kalibrasi stereo + rectification.

    python 2_kalibrasi.py --images calib_images --pattern 9x6 --square 2.5

--square = ukuran SATU kotak chessboard hasil cetak, dalam CENTIMETER (ukur dengan penggaris!).
Semua hasil jarak/ukuran program berikutnya memakai satuan ini, jadi nilai ini harus akurat.

Keluaran:  calib_stereo.npz  (dipakai skrip 3 dan 4)   +   kalibrasi_laporan.txt
"""
import argparse
import glob
import os

import cv2
import numpy as np

from common import board_points, compute_rectification, find_corners, parse_pattern


def view_errors(objp, imgp, rvecs, tvecs, K, D):
    errs = []
    for o, i, r, t in zip(objp, imgp, rvecs, tvecs):
        pr, _ = cv2.projectPoints(o, r, t, K, D)
        errs.append(float(np.sqrt(np.mean(np.sum((i.reshape(-1, 2) - pr.reshape(-1, 2)) ** 2, axis=1)))))
    return np.array(errs)


def calib_single(objp, imgp, size, flags):
    rms, K, D, rv, tv = cv2.calibrateCamera(objp, imgp, size, None, None, flags=flags)[:5]
    return rms, K, D, view_errors(objp, imgp, rv, tv, K, D)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", default="calib_images")
    ap.add_argument("--pattern", default="9x6")
    ap.add_argument("--square", type=float, required=True, help="ukuran 1 kotak chessboard (cm)")
    ap.add_argument("--out", default="calib_stereo.npz")
    ap.add_argument("--alpha", type=float, default=0.0,
                    help="rectification: 0 = buang area hitam (zoom-in), 1 = pertahankan semua piksel")
    ap.add_argument("--max-err", type=float, default=1.0,
                    help="buang pasangan gambar dengan error reproyeksi > nilai ini (piksel)")
    ap.add_argument("--model", choices=["fixk3", "k3", "rational"], default="fixk3",
                    help="model distorsi: fixk3 = k1,k2,p1,p2 (default, paling stabil); "
                         "k3 = ditambah k3; rational = 8 koef. (lensa sangat lebar, butuh >30 gambar)")
    ap.add_argument("--swap", action="store_true", help="tukar file left_* <-> right_*")
    args = ap.parse_args()

    log = []

    def say(s=""):
        print(s)
        log.append(s)

    pattern = parse_pattern(args.pattern)
    objp0 = board_points(pattern, args.square)
    lefts = sorted(glob.glob(os.path.join(args.images, "left_*.png")))
    if not lefts:
        raise SystemExit("Tidak ada file left_*.png di folder '%s'." % args.images)

    names, OBJ, PL, PR, size = [], [], [], [], None
    for lp in lefts:
        rp = os.path.join(args.images, os.path.basename(lp).replace("left_", "right_", 1))
        if args.swap:
            lp, rp = rp, lp
        gl = cv2.imread(lp, cv2.IMREAD_GRAYSCALE)
        gr = cv2.imread(rp, cv2.IMREAD_GRAYSCALE)
        if gl is None or gr is None:
            say("  [lewati] %s : file pasangan tidak ada" % os.path.basename(lp))
            continue
        if size is None:
            size = (gl.shape[1], gl.shape[0])
        if (gl.shape[1], gl.shape[0]) != size or (gr.shape[1], gr.shape[0]) != size:
            say("  [lewati] %s : ukuran gambar berbeda" % os.path.basename(lp))
            continue
        okL, cL = find_corners(gl, pattern)
        okR, cR = find_corners(gr, pattern)
        if not (okL and okR):
            say("  [lewati] %s : chessboard tidak terdeteksi di %s" %
                (os.path.basename(lp), "kiri" if not okL else "kanan"))
            continue
        if float(np.median(np.abs(cL[:, 0, 1] - cR[:, 0, 1]))) > 0.12 * size[1]:
            say("  [lewati] %s : urutan sudut kiri/kanan tidak konsisten" % os.path.basename(lp))
            continue
        names.append(os.path.basename(lp))
        OBJ.append(objp0)
        PL.append(cL)
        PR.append(cR)
    n = len(names)
    say("Pasangan valid: %d dari %d" % (n, len(lefts)))
    if n < 10:
        raise SystemExit("Terlalu sedikit pasangan valid (< 10). Ambil gambar lebih banyak.")

    # cakupan: seberapa luas pojok chessboard menyebar di seluruh gambar (grid 4 x 3)
    gx, gy = 4, 3
    cover = {"KIRI": np.zeros((gy, gx), int), "KANAN": np.zeros((gy, gx), int)}
    for cl, cr in zip(PL, PR):
        for tag, c in (("KIRI", cl), ("KANAN", cr)):
            xs = np.clip((c[:, 0, 0] / size[0] * gx).astype(int), 0, gx - 1)
            ys = np.clip((c[:, 0, 1] / size[1] * gy).astype(int), 0, gy - 1)
            np.add.at(cover[tag], (ys, xs), 1)
    say("")
    say("Cakupan sudut chessboard pada gambar (jumlah titik per sel, 4 x 3; sel 0 = BELUM tercakup):")
    for tag in cover:
        say("  %s:" % tag)
        for row in cover[tag]:
            say("     " + " ".join("%5d" % v for v in row))
        empty = int((cover[tag] == 0).sum())
        if empty:
            say("  ! %d sel kosong di kamera %s -> distorsi di area itu tidak terkalibrasi. "
                "Tambah gambar dengan papan di pojok-pojok gambar." % (empty, tag))

    flags = {"fixk3": cv2.CALIB_FIX_K3, "k3": 0, "rational": cv2.CALIB_RATIONAL_MODEL}[args.model]

    # ---- kalibrasi tiap kamera; buang pasangan yang error-nya besar (maks. 2 putaran) ----
    keep = list(range(n))
    for _ in range(2):
        o = [OBJ[i] for i in keep]
        rmsL, K1, D1, eL = calib_single(o, [PL[i] for i in keep], size, flags)
        rmsR, K2, D2, eR = calib_single(o, [PR[i] for i in keep], size, flags)
        bad = [keep[j] for j in range(len(keep)) if max(eL[j], eR[j]) > args.max_err]
        if not bad or len(keep) - len(bad) < 10:
            break
        say("  membuang %d pasangan dengan error > %.2f px: %s" % (len(bad), args.max_err, [names[b] for b in bad]))
        keep = [k for k in keep if k not in bad]

    o = [OBJ[i] for i in keep]
    pl = [PL[i] for i in keep]
    pr = [PR[i] for i in keep]
    say("")
    say("=== KALIBRASI KAMERA TUNGGAL (%d pasangan, gambar %dx%d) ===" % (len(keep), size[0], size[1]))
    for tag, rms, K, D, e in (("KIRI", rmsL, K1, D1, eL), ("KANAN", rmsR, K2, D2, eR)):
        say("Kamera %s  RMS reproyeksi = %.3f px | fx=%.1f fy=%.1f cx=%.1f cy=%.1f" %
            (tag, rms, K[0, 0], K[1, 1], K[0, 2], K[1, 2]))
        say("   distorsi = %s" % np.array2string(D.ravel(), precision=4))
        say("   error per gambar: min %.3f  median %.3f  maks %.3f px" % (e.min(), np.median(e), e.max()))

    # ---- kalibrasi stereo: intrinsik dikunci, cari R & T antar kamera ----
    crit = (cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS, 200, 1e-6)
    ret = cv2.stereoCalibrate(o, pl, pr, K1.copy(), D1.copy(), K2.copy(), D2.copy(), size,
                              flags=cv2.CALIB_FIX_INTRINSIC, criteria=crit)
    rms_st, K1, D1, K2, D2, R, T = ret[:7]
    T = T.reshape(3, 1)
    say("")
    say("=== KALIBRASI STEREO ===")
    say("RMS reproyeksi stereo = %.3f px" % rms_st)
    say("T (kiri->kanan) = [%.3f, %.3f, %.3f] cm  -> baseline = %.3f cm" % (T[0, 0], T[1, 0], T[2, 0], np.linalg.norm(T)))
    rvec = cv2.Rodrigues(R)[0].ravel()
    say("Rotasi relatif (derajat) = %s" % np.array2string(np.degrees(rvec), precision=3))
    if T[0, 0] > 0:
        raise SystemExit("\nKamera KIRI dan KANAN tampaknya TERTUKAR (T_x > 0). "
                         "Ulangi dengan opsi --swap (di semua skrip).")
    if abs(T[1, 0]) > abs(T[0, 0]):
        raise SystemExit("\nSusunan kamera vertikal tidak didukung. Pakai susunan kiri-kanan.")

    # ---- rectification ----
    R1, R2, P1, P2, Q, roi1, roi2 = compute_rectification(K1, D1, K2, D2, R, T, size, args.alpha)
    f = P1[0, 0]
    B = -P2[0, 3] / P2[0, 0]
    say("")
    say("=== RECTIFICATION ===")
    say("fokus rectified f = %.1f px | baseline B = %.3f cm | cx=%.1f cy=%.1f" % (f, B, P1[0, 2], P1[1, 2]))
    say("ROI valid kiri = %s | kanan = %s" % (tuple(roi1), tuple(roi2)))

    # ---- validasi: (1) error vertikal setelah rectification, (2) skala dari triangulasi ----
    dys, sq = [], []
    for cl, cr in zip(pl, pr):
        ul = cv2.undistortPoints(cl, K1, D1, R=R1, P=P1).reshape(-1, 2)
        ur = cv2.undistortPoints(cr, K2, D2, R=R2, P=P2).reshape(-1, 2)
        dys.append(ul[:, 1] - ur[:, 1])
        d = ul[:, 0] - ur[:, 0]
        Z = f * B / d
        X = (ul[:, 0] - P1[0, 2]) * Z / f
        Y = (ul[:, 1] - P1[1, 2]) * Z / f
        P3 = np.stack([X, Y, Z], 1).reshape(pattern[1], pattern[0], 3)
        sq.append(np.linalg.norm(P3[:, 1:] - P3[:, :-1], axis=2).ravel())
        sq.append(np.linalg.norm(P3[1:] - P3[:-1], axis=2).ravel())
    dys = np.abs(np.concatenate(dys))
    sq = np.concatenate(sq)
    say("Selisih baris (y_kiri - y_kanan) sudut chessboard setelah rectification: "
        "rata-rata %.3f px, maks %.3f px" % (dys.mean(), dys.max()))
    say("Validasi skala (triangulasi): ukuran kotak = %.3f cm vs asli %.3f cm -> galat %.2f%%" %
        (np.median(sq), args.square, 100.0 * (np.median(sq) - args.square) / args.square))

    np.savez(args.out, K1=K1, D1=D1, K2=K2, D2=D2, R=R, T=T, R1=R1, R2=R2, P1=P1, P2=P2, Q=Q,
             roi1=np.array(roi1), roi2=np.array(roi2), image_size=np.array(size),
             rms_single=np.array([rmsL, rmsR]), rms_stereo=np.array([rms_st]))
    say("")
    say("Tersimpan: %s" % args.out)
    say("Panduan: RMS < ~0.5 px dan selisih baris < ~0.5 px = baik. Galat skala > 2% -> cek --square / ulangi pengambilan gambar.")
    with open("kalibrasi_laporan.txt", "w", encoding="utf-8") as fh:
        fh.write("\n".join(log) + "\n")


if __name__ == "__main__":
    main()
