#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LANGKAH 4 - Disparity -> jarak -> ukuran (cm) orang & objek yang dipegang, lalu evaluasi.

    python 4_ukur.py --source video_uji.mp4 --calib calib_stereo.npz \
        --gt-tinggi-orang 172 --gt-obj-panjang 20 --gt-obj-lebar 8 --gt-obj-tinggi 12

Alur per frame:
  1. rectification -> 2. disparity (StereoSGBM) -> 3. titik 3D (X,Y,Z dalam cm, asal = kamera kiri)
  4. segmentasi memakai KEDALAMAN: orang = permukaan di sekitar kedalaman badan, lantai dibuang
     lewat bidang lantai (RANSAC); objek = permukaan terdekat di dalam kotak ROI objek
  5. ukuran: tinggi orang = jarak titik puncak kepala ke bidang lantai;
     objek = tinggi (searah gravitasi) + panjang/lebar (persegi terkecil pada bidang horizontal)
  6. nilai akhir = MEDIAN seluruh frame (tahan terhadap frame yang noise), dibandingkan dengan ukuran manual.

MEMILIH ORANG & OBJEK (default bila tidak ada --roi-*/--seed-*): jendela PEMILIHAN dengan pratinjau langsung.
  Seret kotak di sekitar sasaran, atau KLIK satu titik pada badan/benda yang dimaksud; area terpilih dan
  ukurannya langsung terlihat. Setel dengan + - (toleransi kedalaman), [ ] (pangkas tepi), klik kanan (buang
  area yang ikut terpilih), H (buang warna kulit), D (lihat peta kedalaman), , . (ganti frame), ENTER (terima).
  Setelah itu program mencetak argumen ekuivalen (--seed-orang ... --seed-objek ...) agar bisa diulang tanpa jendela.
MODE KLASIK (tebakan otomatis dalam kotak): --roi-orang x,y,w,h --roi-objek x,y,w,h  (koordinat gambar
  rectified kiri), atau --roi-klasik untuk menggambar kedua kotak dengan selectROI.
Tanpa jendela dengan titik benih: --roi-orang x,y,w,h --seed-orang u,v --roi-objek x,y,w,h --seed-objek u,v
VIDEO NYATA yang kalibrasinya tidak persis cocok (otomatis, dicetak ke layar & penyelaras.txt):
  - urutan kiri/kanan diuji terhadap kalibrasi dan ditukar bila terbalik (matikan: --no-auto-swap);
  - sisa ketidaksejajaran baris (beda skala vertikal/rotasi/geser) diukur dari video lalu dikoreksi (--no-koreksi);
  - --alpha 1: bidang pandang penuh agar kepala/kaki tidak terpotong tepi gambar rectified;
  - --isi-objek: isi siluet benda polos (kotak putih) yang tanpa tekstur; --axes pca untuk benda yang miring.
"""
import argparse
import copy
import csv
import os
import time

import cv2
import numpy as np

from common import StereoCalib, StereoSource, add_source_args

UP_CAM = np.array([0.0, -1.0, 0.0])   # arah "atas" bila kamera dianggap tegak (sumbu Y kamera menghadap bawah)


# =====================================================================
# 1. DISPARITY & TITIK 3D
# =====================================================================
def make_sgbm(calib, zmin, block, scale):
    dmax = calib.f * scale * calib.baseline / zmin           # disparity terbesar yang diperlukan
    num = int(np.clip(np.ceil(dmax / 16.0) * 16, 64, 384))
    sg = cv2.StereoSGBM_create(
        minDisparity=0, numDisparities=num, blockSize=block,
        P1=8 * block * block, P2=32 * block * block,
        disp12MaxDiff=1, uniquenessRatio=10, speckleWindowSize=100, speckleRange=2,
        preFilterCap=31, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    return sg, num


def sgbm_disp(sgbm, l, r):
    """StereoSGBM tidak menghitung sejumlah numDisparities kolom paling kiri, padahal benda DEKAT di sisi kiri
    gambar punya disparity besar. Gambar diberi bantalan di kiri lalu hasilnya dipotong kembali."""
    pad = int(sgbm.getNumDisparities())
    lp = cv2.copyMakeBorder(l, 0, 0, pad, 0, cv2.BORDER_REPLICATE)
    rp = cv2.copyMakeBorder(r, 0, 0, pad, 0, cv2.BORDER_REPLICATE)
    return sgbm.compute(lp, rp)[:, pad:]


def compute_3d(calib, sgbm, gl, gr, scale, zmin, zmax):
    """disparity (piksel) -> titik 3D (cm). Z = f*B/d."""
    H, W = gl.shape
    if scale != 1.0:
        l = cv2.resize(gl, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        r = cv2.resize(gr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        d = sgbm_disp(sgbm, l, r).astype(np.float32) / 16.0
        d = cv2.resize(d, (W, H), interpolation=cv2.INTER_NEAREST) / scale
    else:
        d = sgbm_disp(sgbm, gl, gr).astype(np.float32) / 16.0
    pts = cv2.reprojectImageTo3D(d, calib.Q)
    Z = pts[:, :, 2]
    valid = (d > 1.0) & np.isfinite(Z) & (Z >= zmin) & (Z <= zmax)
    pts[~valid] = 0.0
    return d, pts, valid


# =====================================================================
# 2. UTILITAS KEDALAMAN / KOTAK
# =====================================================================
def mode_depth(vals, lo, hi, bin_cm=4.0):
    """Kedalaman yang paling banyak muncul (modus histogram)."""
    if vals.size < 50:
        return None
    h, e = np.histogram(vals, np.arange(lo, hi + bin_cm, bin_cm))
    k = int(np.argmax(h))
    c = 0.5 * (e[k] + e[k + 1])
    return float(np.median(vals[np.abs(vals - c) <= bin_cm]))


def nearest_mode_depth(vals, lo, hi, bin_cm=4.0, frac=0.3):
    """Permukaan TERDEKAT yang cukup besar (>= frac x modus terbesar): objek yang dipegang ada di depan badan."""
    if vals.size < 50:
        return None
    h, e = np.histogram(vals, np.arange(lo, hi + bin_cm, bin_cm))
    hs = np.convolve(h.astype(float), [0.25, 0.5, 0.25], mode="same")
    k = int(np.nonzero(hs >= frac * hs.max())[0][0])
    c = 0.5 * (e[k] + e[k + 1])
    return float(np.median(vals[np.abs(vals - c) <= bin_cm]))


def to_win(box, W, H, margin=0.0):
    x, y, w, h = box
    mx, my = margin * w, margin * h
    return (int(max(0, x - mx)), int(max(0, y - my)), int(min(W, x + w + mx)), int(min(H, y + h + my)))


def mask_bbox(m):
    ys, xs = np.nonzero(m)
    if ys.size == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)


def largest_component(m8):
    n, lab, st, _ = cv2.connectedComponentsWithStats(m8, connectivity=8)
    if n <= 1:
        return m8
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    return (lab == k).astype(np.uint8)


# =====================================================================
# 3. BIDANG LANTAI (RANSAC di ruang disparity -> bidang 3D)
# =====================================================================
def fit_floor(d, valid, calib, exclude, args, rng):
    """Bidang lantai: pada ruang (u, v, disparity) sebuah bidang 3D berbentuk d = a*u + b*v + c,
    dan derau disparity homogen -> RANSAC di sini lebih stabil daripada di ruang 3D."""
    H, W = valid.shape
    cand = valid.copy()
    cand[: int(0.45 * H)] = False               # lantai ada di bagian bawah gambar
    for (x0, y0, x1, y1) in exclude:
        cand[y0:y1, x0:x1] = False
    ys, xs = np.nonzero(cand)
    if ys.size < 500:
        return None
    if ys.size > 8000:
        sel = rng.choice(ys.size, 8000, replace=False)
        ys, xs = ys[sel], xs[sel]
    u, v, dd = xs.astype(np.float64), ys.astype(np.float64), d[ys, xs].astype(np.float64)
    f, cx, cy, B = calib.f, calib.cx, calib.cy, calib.baseline
    n_it = 400
    idx = rng.integers(0, ys.size, size=(n_it, 3))
    M = np.stack([u[idx], v[idx], np.ones_like(u[idx])], -1)           # (n_it,3,3)
    good = np.abs(np.linalg.det(M)) > 200.0                            # tiga titik tidak segaris
    M[~good] = np.eye(3)
    abc = np.linalg.solve(M, dd[idx][..., None])[..., 0]               # (n_it,3)
    # normal bidang 3D dari (a,b,c): (a f) X + (b f) Y + (a cx + b cy + c) Z = f B
    n3 = np.stack([abc[:, 0] * f, abc[:, 1] * f, abc[:, 0] * cx + abc[:, 1] * cy + abc[:, 2]], -1)
    ln = np.linalg.norm(n3, axis=1)
    n_unit = n3 / np.maximum(ln, 1e-9)[:, None]
    tilt_ok = np.abs(n_unit @ UP_CAM) >= np.cos(np.deg2rad(args.floor_tilt))   # hanya bidang "mendatar"
    pred = u[:, None] * abc[:, 0][None] + v[:, None] * abc[:, 1][None] + abc[:, 2][None]
    inl = (np.abs(dd[:, None] - pred) < args.floor_thr).sum(0)
    inl[~(good & tilt_ok)] = -1
    b = int(np.argmax(inl))
    if inl[b] < max(150, 0.05 * ys.size):
        return None
    abc_b = abc[b]
    for _ in range(2):                                                  # perhalus dengan kuadrat terkecil
        m = np.abs(dd - (u * abc_b[0] + v * abc_b[1] + abc_b[2])) < args.floor_thr
        A = np.stack([u[m], v[m], np.ones(m.sum())], 1)
        abc_b = np.linalg.lstsq(A, dd[m], rcond=None)[0]
    a_, b_, c_ = abc_b
    n3 = np.array([a_ * f, b_ * f, a_ * cx + b_ * cy + c_])
    ln = np.linalg.norm(n3)
    n, off = n3 / ln, -f * B / ln                                        # n . X + off = 0
    if n @ UP_CAM < 0:
        n, off = -n, -off
    if n @ UP_CAM < np.cos(np.deg2rad(args.floor_tilt)):
        return None
    return n, float(off), int(m.sum())          # tinggi di atas lantai = n . X + off  (cm)


# =====================================================================
# 4. SEGMENTASI ORANG & OBJEK (berbasis kedalaman)
# =====================================================================
def segment_person(Z, pts, valid, win, obj_win, floor, args):
    H, W = Z.shape
    x0, y0, x1, y1 = win
    sv, sZ = valid[y0:y1, x0:x1], Z[y0:y1, x0:x1]
    h, w = sv.shape
    seed = np.zeros((h, w), bool)                      # strip badan bagian tengah (bukan area objek)
    seed[int(.25 * h):int(.65 * h), int(.30 * w):int(.70 * w)] = True
    if obj_win is not None:
        ox0, oy0, ox1, oy1 = obj_win
        seed[max(oy0 - y0, 0):max(oy1 - y0, 0), max(ox0 - x0, 0):max(ox1 - x0, 0)] = False
    zp = mode_depth(sZ[seed & sv], args.zmin, args.zmax)
    if zp is None:
        return None, None
    m = sv & (np.abs(sZ - zp) <= args.orang_tol)
    if floor is not None:                              # buang lantai (dan apa pun di bawahnya)
        n, off = floor
        m &= (pts[y0:y1, x0:x1] @ n + off) > args.floor_band
    m8 = m.astype(np.uint8)
    m8 = cv2.morphologyEx(m8, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    m8 = cv2.morphologyEx(m8, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    if args.erode > 0:
        m8 = cv2.erode(m8, np.ones((2 * args.erode + 1,) * 2, np.uint8))
    m8 = largest_component(m8)
    full = np.zeros((H, W), bool)
    full[y0:y1, x0:x1] = m8.astype(bool)
    return full, zp


def skin_mask(bgr):
    ycc = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    m = cv2.inRange(ycc, (0, 133, 77), (255, 173, 127))
    return cv2.dilate(m, np.ones((5, 5), np.uint8)) > 0


def segment_object(Z, valid, win, bgr, args):
    H, W = Z.shape
    x0, y0, x1, y1 = win
    sv, sZ = valid[y0:y1, x0:x1], Z[y0:y1, x0:x1]
    zo = nearest_mode_depth(sZ[sv], args.zmin, args.zmax)
    if zo is None:
        return None, None
    m = sv & (np.abs(sZ - zo) <= args.objek_tol)
    if args.skin_filter:
        m &= ~skin_mask(bgr[y0:y1, x0:x1])
    m8 = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    if args.erode > 0:
        m8 = cv2.erode(m8, np.ones((2 * args.erode + 1,) * 2, np.uint8))
    m8 = largest_component(m8)
    full = np.zeros((H, W), bool)
    full[y0:y1, x0:x1] = m8.astype(bool)
    return full, zo


# =====================================================================
# 5. PENGUKURAN
# =====================================================================
def measure_person(mask, pts, floor):
    cnt = mask.sum(axis=1)
    rows = np.nonzero(cnt >= 4)[0]
    if rows.size < 50:
        return None
    r0, r1 = int(rows[0]), int(rows[-1])
    H = mask.shape[0]
    P = pts[mask]
    c = np.median(P, axis=0)
    top = pts[r0:r0 + 2][mask[r0:r0 + 2]]               # titik puncak kepala (2 baris teratas)
    res = dict(z=float(c[2]), dist=float(np.linalg.norm(c)), r0=r0, r1=r1, tinggi=np.nan, cut=False)
    if r0 <= 1:
        res["cut"] = True                                # kepala terpotong tepi gambar
        return res
    if floor is not None:
        n, off = floor
        res["tinggi"] = float(np.median(top @ n + off))  # jarak titik puncak kepala ke bidang lantai
        res["metode"] = "lantai"
    else:
        if r1 >= H - 2:
            res["cut"] = True                            # kaki terpotong dan lantai tidak diketahui
            return res
        bot = pts[r1 - 1:r1 + 1][mask[r1 - 1:r1 + 1]]
        res["tinggi"] = float(np.median(top @ UP_CAM) - np.median(bot @ UP_CAM))
        res["metode"] = "kaki"
    return res


def perp_basis(u):
    e = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(u, e)
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(u, e1)


def object_dims(P, up, axes, pct=0.5):
    """Panjang, lebar, tinggi (cm) dari awan titik 3D objek yang terlihat kamera."""
    if P.shape[0] > 30000:
        P = P[np.random.default_rng(0).choice(P.shape[0], 30000, replace=False)]
    ext = lambda a: float(np.percentile(a, 100 - pct) - np.percentile(a, pct))
    if axes == "pca":
        C = P - P.mean(0)
        vt = np.linalg.svd(C, full_matrices=False)[2]
        e = sorted([ext(C @ vt[k]) for k in range(3)], reverse=True)
        return e[0], e[1], e[2]
    tinggi = ext(P @ up)                                  # searah gravitasi
    e1, e2 = perp_basis(up)
    q = np.stack([P @ e1, P @ e2], 1).astype(np.float32)
    lo, hi = np.percentile(q, pct, axis=0), np.percentile(q, 100 - pct, axis=0)
    q = q[np.all((q >= lo) & (q <= hi), axis=1)]
    if len(q) < 10:
        return None
    (_, _), (w, h), _ = cv2.minAreaRect(q)               # persegi terkecil pada bidang horizontal
    return max(w, h), min(w, h), tinggi


def clean_object_points(mo, pts, core_px, pad=1.5):
    """Titik 3D objek tanpa 'piksel tepi'. Di tepi siluet, jendela pencocokan SGBM mencampur objek dan latar,
    sehingga disparity-nya ada di antara keduanya -> kedalaman palsu yang melebarkan ukuran searah kedalaman.
    Cara: kedalaman diambil dari BAGIAN INTI siluet (mask dierosi core_px piksel), lalu semua titik siluet
    yang kedalamannya di luar rentang inti (+- pad cm) dibuang. Titik tepi lateral yang kedalamannya benar
    tetap dipakai, jadi panjang/tinggi tidak ikut mengecil."""
    P = pts[mo]
    if core_px > 0:
        core = cv2.erode(mo.astype(np.uint8), np.ones((2 * core_px + 1,) * 2, np.uint8)).astype(bool)
        if core.sum() >= 100:
            lo, hi = np.percentile(pts[core][:, 2], [1, 99])
            P = P[(P[:, 2] >= lo - pad) & (P[:, 2] <= hi + pad)]
    return P


def fill_hull_points(mask, d, valid, calib, min_valid=100):
    """Benda berwarna polos (kotak putih, kertas) hampir tak punya data disparity, jadi siluetnya berlubang dan
    ukurannya terlalu kecil. Cangkang cembung siluet diisi: kedalaman piksel kosong diambil dari BIDANG
    (d = a*u + b*v + c) yang dipasang kokoh pada piksel valid benda itu. Dikembalikan titik 3D tambahan (N x 3)."""
    none = np.zeros((0, 3), np.float64)
    ys, xs = np.nonzero(mask)
    known = mask & valid
    if xs.size < min_valid or known.sum() < min_valid:
        return none
    hm = np.zeros(mask.shape, np.uint8)
    cv2.fillConvexPoly(hm, cv2.convexHull(np.c_[xs, ys].astype(np.int32)), 1)
    yk, xk = np.nonzero(known)
    A = np.c_[xk, yk, np.ones(xk.size)].astype(np.float64)
    dk = d[known].astype(np.float64)
    keep = np.ones(dk.size, bool)
    co = np.zeros(3)
    for _ in range(4):                                   # pasang bidang, buang pencilan (mis. tepi/jari)
        co = np.linalg.lstsq(A[keep], dk[keep], rcond=None)[0]
        r = dk - A @ co
        sg = 1.4826 * np.median(np.abs(r[keep])) + 0.25
        keep = np.abs(r) < 2.5 * sg
    yh, xh = np.nonzero((hm > 0) & ~known)
    dh = np.c_[xh, yh, np.ones(xh.size)].astype(np.float64) @ co
    ok = dh > 1.0
    if not ok.any():
        return none
    Z = calib.f * calib.baseline / dh[ok]
    return np.c_[(xh[ok] - calib.cx) * Z / calib.f, (yh[ok] - calib.cy) * Z / calib.f, Z]


# =====================================================================
# 5a. JENDELA PEMILIHAN: orang/benda dipilih interaktif dengan pratinjau langsung
#     Titik benih yang Anda klik -> area yang kedalamannya zref +- toleransi, di dalam kotak,
#     di luar area yang dibuang, dan bersambung dengan titik benih.
# =====================================================================
FONT = cv2.FONT_HERSHEY_SIMPLEX
COLORS = {"orang": (0, 200, 0), "objek": (0, 140, 255)}      # BGR


def put(img, text, org, scale=0.6, col=(255, 255, 255), th=1):
    """Teks berwarna dengan garis tepi hitam. Garis tepi digambar dengan ketebalan YANG SAMA dengan teksnya
    (digeser ke 8 arah): di OpenCV 5 lebar huruf bergantung pada ketebalan, sehingga garis tepi yang lebih
    tebal tidak akan sejajar dengan teksnya."""
    x, y = org
    for dx, dy in ((-1, -1), (1, -1), (-1, 1), (1, 1), (-2, 0), (2, 0), (0, -2), (0, 2)):
        cv2.putText(img, text, (x + dx, y + dy), FONT, scale, (0, 0, 0), th, cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, scale, col, th, cv2.LINE_AA)


# ----------------------------------------------------------------------
# spesifikasi pilihan + segmentasi titik-benih
# ----------------------------------------------------------------------
def new_spec(kind, tol, erode=0, skin=False):
    """kind: 'orang' | 'objek'. box = (x0,y0,x1,y1) atau None; seed = (u,v); zref = kedalaman acuan (cm);
    excl = [(u,v,r), ...] area yang dibuang; ref_area = luas siluet saat memilih (cm^2), untuk gerbang kualitas."""
    return dict(kind=kind, box=None, seed=None, zref=None, tol=float(tol), erode=int(erode),
                skin=bool(skin), excl=[], ref_area=None)


def seed_depth(Z, valid, seed, r=4):
    """Kedalaman di sekitar titik benih: median piksel valid pada jendela (2r+1)^2. None bila tak ada data."""
    H, W = Z.shape
    u, v = int(round(seed[0])), int(round(seed[1]))
    x0, x1, y0, y1 = max(0, u - r), min(W, u + r + 1), max(0, v - r), min(H, v + r + 1)
    if x1 <= x0 or y1 <= y0:
        return None
    w = valid[y0:y1, x0:x1]
    if int(w.sum()) < 5:
        return None
    return float(np.median(Z[y0:y1, x0:x1][w]))


def default_box(seed, z, f, W, H, half_cm=30.0):
    """Kotak default di sekitar titik benih: +- half_cm (ukuran nyata) pada kedalaman z."""
    h = half_cm * f / z
    return (int(max(0, seed[0] - h)), int(max(0, seed[1] - h)), int(min(W, seed[0] + h)), int(min(H, seed[1] + h)))


def pick_component(m8, seed):
    """Ambil komponen yang bersambung dengan titik benih; bila tidak kena, ambil yang terbesar."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(m8, connectivity=8)
    if n <= 1:
        return m8
    k = 0
    if seed is not None:
        u, v = int(round(seed[0])), int(round(seed[1]))
        h, w = m8.shape
        win = lab[max(0, v - 6):max(0, min(h, v + 7)), max(0, u - 6):max(0, min(w, u + 7))]
        nz = win[win > 0]
        if nz.size:
            k = int(np.bincount(nz).argmax())
    if k == 0:
        k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    return (lab == k).astype(np.uint8)


def grow_region(Z, valid, spec, zref, seed=None, allow=None, open_k=3, close_k=0):
    """Mask bool (HxW) daerah yang kedalamannya zref +- tol di dalam kotak, bersambung dengan titik benih.
    allow = mask bool tambahan (mis. bukan lantai, bukan warna kulit)."""
    H, W = Z.shape
    x0, y0, x1, y1 = spec["box"] if spec.get("box") else (0, 0, W, H)
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    full = np.zeros((H, W), bool)
    if x1 <= x0 or y1 <= y0:
        return full
    m = valid[y0:y1, x0:x1] & (np.abs(Z[y0:y1, x0:x1] - zref) <= spec["tol"])
    if allow is not None:
        m &= allow[y0:y1, x0:x1]
    if spec.get("excl"):
        ex = np.zeros(m.shape, np.uint8)
        for (u, v, r) in spec["excl"]:
            cv2.circle(ex, (int(u - x0), int(v - y0)), int(r), 1, -1)
        m &= ex == 0
    m8 = m.astype(np.uint8)
    if open_k:
        m8 = cv2.morphologyEx(m8, cv2.MORPH_OPEN, np.ones((open_k, open_k), np.uint8))
    if close_k:
        m8 = cv2.morphologyEx(m8, cv2.MORPH_CLOSE, np.ones((close_k, close_k), np.uint8))
    e = int(spec.get("erode", 0))
    if e > 0:
        m8 = cv2.erode(m8, np.ones((2 * e + 1, 2 * e + 1), np.uint8))
    if not m8.any():
        return full
    m8 = pick_component(m8, None if seed is None else (seed[0] - x0, seed[1] - y0))
    full[y0:y1, x0:x1] = m8.astype(bool)
    return full


# ----------------------------------------------------------------------
# jendela pemilihan
# ----------------------------------------------------------------------
class Selector:
    """Jendela pemilihan satu sasaran (orang atau objek).

    data      : dict(bgr, d, Z, valid, idx, f, ...) hasil satu frame (rectified kiri + peta kedalaman)
    mask_fn   : (spec, data) -> mask bool         (SAMA dengan yang dipakai saat pengukuran per frame)
    measure_fn: (mask, spec, data) -> [baris teks]  pratinjau ukuran
    auto_fn   : (kind, box, data) -> ((u,v), zref) | None   tebakan awal titik benih dari kotak
    load_fn   : (delta) -> data baru | None         ganti frame (boleh None)
    others_fn : (data) -> [(mask, warna)]           sasaran lain yang sudah dipilih (ditampilkan redup)
    """
    HELP1 = "Seret = kotak | Klik kiri = titik pada sasaran | Klik kanan = buang area | + - toleransi | [ ] pangkas tepi"
    HELP2 = "H kulit | U urung | C hapus | X radius buang | D tampil kedalaman | , . ganti frame | ENTER selesai | ESC batal"

    def __init__(self, kind, spec, data, mask_fn, measure_fn, auto_fn, load_fn=None, others_fn=None,
                 view_w=1500, min_px=150, tol_step=2.0):
        self.kind, self.spec = kind, spec
        self.mask_fn, self.measure_fn, self.auto_fn = mask_fn, measure_fn, auto_fn
        self.load_fn, self.others_fn = load_fn, others_fn
        self.view_w, self.min_px, self.tol_step = view_w, min_px, tol_step
        self.rad, self.show_depth = 18, False
        self.down = self.cur = None
        self.msg, self.msg_until = "", 0.0
        self.mask, self.lines = None, []
        self.set_data(data)

    # ---- keadaan ----
    def flash(self, text, secs=4.0):
        self.msg, self.msg_until = text, time.time() + secs
        print(text)

    def set_data(self, data):
        self.data = data
        H, W = data["Z"].shape
        self.scale = min(1.0, self.view_w / W)
        self._dvis, self._others = None, None
        sp = self.spec
        if sp["seed"] is not None:                         # kedalaman di titik benih bisa beda di frame baru
            z = seed_depth(data["Z"], data["valid"], sp["seed"])
            if z is not None:
                sp["zref"] = z
            elif sp["zref"] is None:
                self.flash("Titik benih tidak punya data kedalaman di frame ini; klik ulang pada sasaran.")
        self.refresh()

    def refresh(self):
        sp = self.spec
        if sp["seed"] is None or sp["zref"] is None:
            self.mask, self.lines = None, ["Seret kotak di sekitar sasaran, atau klik satu titik pada sasaran."]
            return
        self.mask = self.mask_fn(sp, self.data)
        if self.mask is None or not self.mask.any():
            self.mask = None
            self.lines = ["(tidak ada area terpilih: naikkan toleransi dengan '+' atau klik titik lain)"]
        else:
            self.lines = self.measure_fn(self.mask, sp, self.data)

    # ---- aksi ----
    def set_box(self, b):
        H, W = self.data["Z"].shape
        x0, x1 = sorted((b[0], b[2]))
        y0, y1 = sorted((b[1], b[3]))
        box = (int(max(0, x0)), int(max(0, y0)), int(min(W, x1)), int(min(H, y1)))
        sp = self.spec
        sp["box"] = box
        s = sp["seed"]
        inside = s is not None and box[0] <= s[0] < box[2] and box[1] <= s[1] < box[3]
        if not inside:                                     # titik benih lama di luar kotak baru -> tebak ulang
            r = self.auto_fn(self.kind, box, self.data)
            if r is None:
                sp["seed"] = sp["zref"] = None
                self.flash("Tidak ada data kedalaman di kotak ini. Klik satu titik pada sasaran.")
            else:
                sp["seed"], sp["zref"] = r
        self.refresh()

    def set_seed(self, p):
        z = seed_depth(self.data["Z"], self.data["valid"], p)
        if z is None:
            self.flash("Titik ini tidak punya data kedalaman (area polos/silau/terlalu dekat). Klik titik lain pada sasaran.")
            return
        sp = self.spec
        sp["seed"], sp["zref"] = (int(round(p[0])), int(round(p[1]))), z
        H, W = self.data["Z"].shape
        b = sp["box"]
        if b is not None and not (b[0] <= p[0] < b[2] and b[1] <= p[1] < b[3]):
            sp["box"] = None                               # titik di luar kotak -> kotak diatur ulang
            self.flash("Titik di luar kotak: kotak diatur ulang di sekitar titik.")
        if sp["box"] is None and self.kind == "objek":
            sp["box"] = default_box(sp["seed"], z, self.data["f"], W, H)
        self.refresh()

    def step(self, delta):
        if self.load_fn is None:
            self.flash("Ganti frame tidak tersedia.")
            return
        nd = self.load_fn(delta)
        if nd is None:
            self.flash("Tidak bisa pindah frame (ujung video atau kamera tidak mengirim frame).")
            return
        self.set_data(nd)
        self.flash("Frame %s" % nd.get("idx", "?"), 2.0)

    # ---- input ----
    def on_mouse(self, ev, x, y, flags=0, param=None):
        x, y = x / self.scale, y / self.scale
        if ev == cv2.EVENT_LBUTTONDOWN:
            self.down, self.cur = (x, y), (x, y)
        elif ev == cv2.EVENT_MOUSEMOVE and self.down is not None and (flags & cv2.EVENT_FLAG_LBUTTON):
            self.cur = (x, y)
        elif ev == cv2.EVENT_LBUTTONUP and self.down is not None:
            (x0, y0), self.down, self.cur = self.down, None, None
            if abs(x - x0) > 8 and abs(y - y0) > 8:
                self.set_box((x0, y0, x, y))
            else:
                self.set_seed((x, y))
        elif ev == cv2.EVENT_RBUTTONDOWN:
            self.spec["excl"].append((int(x), int(y), int(self.rad)))
            self.refresh()

    def on_key(self, k):
        """Mengembalikan 'ok' (selesai), 'abort' (batal) atau None."""
        if k in (-1, 255):
            return None
        ch = chr(k).lower() if 0 <= k < 256 else ""
        sp = self.spec
        if k in (13, 10, 32):
            if self.mask is not None and int(self.mask.sum()) >= self.min_px:
                return "ok"
            self.flash("Belum ada area terpilih untuk %s: seret kotak atau klik titik pada sasaran." % self.kind)
            return None
        if k == 27 or ch == "q":
            return "abort"
        if ch in ("+", "="):
            sp["tol"] = min(80.0, sp["tol"] + self.tol_step)
        elif ch in ("-", "_"):
            sp["tol"] = max(2.0, sp["tol"] - self.tol_step)
        elif ch == "]":
            sp["erode"] = min(10, sp["erode"] + 1)
        elif ch == "[":
            sp["erode"] = max(0, sp["erode"] - 1)
        elif ch == "h":
            sp["skin"] = not sp["skin"]
        elif ch == "u":
            if sp["excl"]:
                sp["excl"].pop()
        elif ch == "c":
            sp.update(box=None, seed=None, zref=None, excl=[])
        elif ch == "x":
            self.rad = {10: 18, 18: 30, 30: 45}.get(self.rad, 10)
            self.flash("Radius area buang = %d px" % self.rad, 2.0)
        elif ch == "d":
            self.show_depth = not self.show_depth
        elif ch in (",", "."):
            self.step(-1 if ch == "," else 1)
            return None
        else:
            return None
        self.refresh()
        return None

    # ---- tampilan ----
    def depth_vis(self):
        if self._dvis is None:
            d = self.data["d"]
            v = d > 1.0
            hi = max(8.0, float(np.percentile(d[v], 98))) if int(v.sum()) > 200 else 16.0
            cm = cv2.applyColorMap((np.clip(d / hi, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
            cm[~v] = 0
            self._dvis = cm
        return self._dvis

    @staticmethod
    def _tint(vis, m, col, a):
        vis[m] = (vis[m] * (1 - a) + np.array(col, np.float32) * a).astype(np.uint8)

    def render(self):
        vis = (self.depth_vis() if self.show_depth else self.data["bgr"]).copy()
        if self.others_fn is not None:
            if self._others is None:
                self._others = self.others_fn(self.data)
            for m, col in self._others:
                if m is not None and m.any():
                    self._tint(vis, m, col, 0.25)
        col = COLORS[self.kind]
        if self.mask is not None:
            self._tint(vis, self.mask, col, 0.5)
            cs, _ = cv2.findContours(self.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis, cs, -1, col, 2)
        s = self.scale
        if s < 1:
            vis = cv2.resize(vis, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        S = lambda p: (int(round(p[0] * s)), int(round(p[1] * s)))
        sp = self.spec
        if sp["box"]:
            cv2.rectangle(vis, S(sp["box"][:2]), S(sp["box"][2:]), (0, 255, 255), 1)
        for (u, v, r) in sp["excl"]:
            cv2.circle(vis, S((u, v)), max(3, int(r * s)), (0, 0, 255), 2)
            cv2.drawMarker(vis, S((u, v)), (0, 0, 255), cv2.MARKER_TILTED_CROSS, 10, 2)
        if sp["seed"]:
            cv2.drawMarker(vis, S(sp["seed"]), (0, 255, 0), cv2.MARKER_CROSS, 18, 2)
        if self.down is not None and self.cur is not None:
            cv2.rectangle(vis, S(self.down), S(self.cur), (255, 255, 0), 1)
        H, W = vis.shape[:2]
        head = "PILIH %s | frame %s | toleransi +-%g cm | pangkas tepi %d px | radius buang %d px%s" % (
            self.kind.upper(), self.data.get("idx", "?"), sp["tol"], sp["erode"], self.rad,
            (" | kulit %s" % ("BUANG" if sp["skin"] else "tidak") if self.kind == "objek" else ""))
        put(vis, head, (10, 24), 0.6, (0, 255, 255))
        y = 52
        for t in self.lines:
            put(vis, t, (10, y), 0.65)
            y += 26
        if self.msg and time.time() < self.msg_until:
            put(vis, self.msg, (10, y + 6), 0.6, (0, 200, 255))
        cv2.rectangle(vis, (0, H - 50), (W, H), (0, 0, 0), -1)
        put(vis, self.HELP1, (8, H - 30), 0.5)
        put(vis, self.HELP2, (8, H - 10), 0.5)
        return vis

    def run(self, window=None):
        win = window or ("PILIH " + self.kind.upper())
        cv2.namedWindow(win)
        cv2.setMouseCallback(win, self.on_mouse)
        while True:
            cv2.imshow(win, self.render())
            r = self.on_key(cv2.waitKey(30) & 0xFF)
            if r == "ok":
                cv2.destroyWindow(win)
                return self.spec, self.mask
            if r == "abort":
                cv2.destroyWindow(win)
                raise SystemExit("Pemilihan dibatalkan.")


# =====================================================================
# 5b. PEMILIHAN DENGAN TITIK BENIH (Anda menunjuk badan/benda yang dimaksud, bukan tebakan otomatis)
# =====================================================================
def parse_pt(s):
    try:
        u, v = [int(float(t)) for t in s.split(",")]
        return u, v
    except Exception:
        raise SystemExit("Format titik salah: pakai u,v  (contoh 610,340)")


def parse_excl(s):
    try:
        u, v, r = [int(float(t)) for t in s.split(",")]
        return u, v, r
    except Exception:
        raise SystemExit("Format area buang salah: pakai u,v,r  (contoh 600,300,20)")


def box_of(spec, W, H):
    b = spec.get("box") or (0, 0, W, H)
    return (max(0, int(b[0])), max(0, int(b[1])), min(W, int(b[2])), min(H, int(b[3])))


def interior_point(m):
    """Titik paling 'dalam' pada mask (terjauh dari tepi) -> titik benih yang aman untuk frame berikutnya."""
    bb = mask_bbox(m)
    if bb is None:
        return None
    crop = m[bb[1]:bb[3], bb[0]:bb[2]].astype(np.uint8)
    dt = cv2.distanceTransform(crop, cv2.DIST_L2, 3)
    k = np.unravel_index(int(np.argmax(dt)), dt.shape)
    return int(bb[0] + k[1]), int(bb[1] + k[0])


def above_floor(pts, floor, win, band):
    """Mask bool: titik yang lebih tinggi dari `band` cm di atas bidang lantai (hanya dihitung di dalam win)."""
    n, off = floor
    out = np.ones(pts.shape[:2], bool)
    x0, y0, x1, y1 = win
    out[y0:y1, x0:x1] = (pts[y0:y1, x0:x1] @ n + off) > band
    return out


def segment_object_sel(fr, spec, zref):
    H, W = fr["Z"].shape
    allow = None
    if spec["skin"]:
        x0, y0, x1, y1 = box_of(spec, W, H)
        allow = np.ones((H, W), bool)
        allow[y0:y1, x0:x1] = ~skin_mask(fr["bgr"][y0:y1, x0:x1])
    return grow_region(fr["Z"], fr["valid"], spec, zref, spec["seed"], allow, open_k=3, close_k=0)


def segment_person_sel(fr, spec, zref, obj_mask, args):
    H, W = fr["Z"].shape
    allow = None
    if fr["floor"] is not None:                          # buang lantai (dan apa pun di bawahnya)
        allow = above_floor(fr["pts"], fr["floor"], box_of(spec, W, H), args.floor_band)
    if obj_mask is not None and obj_mask.any():          # objek yang dipegang bukan bagian badan
        dil = cv2.dilate(obj_mask.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        allow = ~dil if allow is None else (allow & ~dil)
    return grow_region(fr["Z"], fr["valid"], spec, zref, spec["seed"], allow, open_k=5, close_k=7)


def auto_seed(kind, box, fr, args):
    """Tebakan awal titik benih dari sebuah kotak (sama seperti mode klasik): badan = kedalaman paling umum di
    strip tengah kotak; objek = permukaan terdekat yang cukup besar. Dikembalikan ((u,v), kedalaman) atau None."""
    Z, valid = fr["Z"], fr["valid"]
    H, W = Z.shape
    x0, y0, x1, y1 = max(0, box[0]), max(0, box[1]), min(W, box[2]), min(H, box[3])
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    sv, sZ = valid[y0:y1, x0:x1], Z[y0:y1, x0:x1]
    h, w = sv.shape
    if kind == "orang":
        strip = np.zeros((h, w), bool)
        strip[int(.25 * h):int(.65 * h), int(.30 * w):int(.70 * w)] = True
        zc = mode_depth(sZ[strip & sv], args.zmin, args.zmax)
        near = strip
    else:
        zc = nearest_mode_depth(sZ[sv], args.zmin, args.zmax)
        near = np.ones((h, w), bool)
    if zc is None:
        return None
    ys, xs = np.nonzero(sv & near & (np.abs(sZ - zc) <= 5.0))
    if ys.size == 0:
        return None
    i = int(np.argmin((xs - w / 2.0) ** 2 + (ys - h / 2.0) ** 2))      # piksel cocok terdekat dengan pusat kotak
    return (int(xs[i] + x0), int(ys[i] + y0)), float(zc)


def mask_area_cm2(mask, z, f):
    """Luas siluet fisik (cm^2) = jumlah piksel x (Z/f)^2. Tidak berubah bila benda mendekat/menjauh."""
    return float(mask.sum()) * (z / f) ** 2


def edge_lines(mask, win, name, bottom=True):
    bb = mask_bbox(mask)
    if bb is None:
        return []
    x0, y0, x1, y1 = win
    if bb[0] <= x0 + 1 or bb[1] <= y0 + 1 or bb[2] >= x1 - 1 or (bottom and bb[3] >= y1 - 1):
        return ["! siluet %s menyentuh tepi kotak: seret kotak yang lebih lebar" % name]
    return []


def preview_object(mask, spec, fr, args):
    up = fr["floor"][0] if fr["floor"] is not None else UP_CAM
    P = clean_object_points(mask, fr["pts"], args.core_px)
    dims = object_dims(P, up, args.axes) if P.shape[0] >= 50 else None
    if dims is None:
        return ["Titik 3D pada area terpilih terlalu sedikit (kurang tekstur?). Coba '+' atau klik titik lain."]
    cen = np.median(P, axis=0)
    H, W = mask.shape
    lines = ["OBJEK  P=%.1f  L=%.1f  T=%.1f cm" % dims,
             "jarak Z=%.0f cm | %d titik 3D | luas siluet %.0f cm2" % (cen[2], P.shape[0], mask_area_cm2(mask, cen[2], fr["f"]))]
    return lines + edge_lines(mask, box_of(spec, W, H), "OBJEK")


def preview_person(mask, spec, fr, args):
    pe = measure_person(mask, fr["pts"], fr["floor"]) if mask.sum() >= 2000 else None
    if pe is None:
        return ["Area ORANG terlalu kecil / kepala tak terlihat. Seret kotak dari kepala sampai kaki, klik di badan."]
    H, W = mask.shape
    t = "%.1f" % pe["tinggi"] if np.isfinite(pe["tinggi"]) else "n/a"
    lines = ["ORANG  tinggi = %s cm | jarak Z = %.0f cm | luas siluet %.0f cm2" %
             (t, pe["z"], mask_area_cm2(mask, pe["z"], fr["f"]))]
    if pe["cut"]:
        lines.append("! kepala/kaki terpotong tepi gambar")
    elif pe.get("metode") == "kaki":
        lines.append("(lantai tidak terdeteksi: tinggi diukur dari titik kaki)")
    return lines + edge_lines(mask, box_of(spec, W, H), "ORANG", bottom=False)


def spec_from_args(kind, args, roi, seed, excl):
    tol = args.orang_tol if kind == "orang" else args.objek_tol
    er = args.erode_orang if kind == "orang" else args.erode_objek
    sp = new_spec(kind, tol, args.erode if er is None else er, args.skin_filter and kind == "objek")
    if roi is not None:
        sp["box"] = (roi[0], roi[1], roi[0] + roi[2], roi[1] + roi[3])
    sp["seed"] = seed
    sp["excl"] = [parse_excl(e) for e in excl]
    return sp


def spec_cli(spec, kind):
    """Argumen baris perintah yang setara dengan pilihan di jendela."""
    parts = []
    b = spec["box"]
    if b is not None:
        parts.append("--roi-%s %d,%d,%d,%d" % (kind, b[0], b[1], b[2] - b[0], b[3] - b[1]))
    if spec["seed"] is not None:
        parts.append("--seed-%s %d,%d" % (kind, spec["seed"][0], spec["seed"][1]))
    parts.append("--%s-tol %g" % (kind, spec["tol"]))
    parts.append("--erode-%s %d" % (kind, spec["erode"]))
    for (u, v, r) in spec["excl"]:
        parts.append("--excl-%s %d,%d,%d" % (kind, u, v, r))
    if kind == "objek" and spec["skin"]:
        parts.append("--skin-filter")
    return " ".join(parts)


def interactive_select(m, args, calib, src, rl, rr, start_idx, spec_p, spec_o):
    """Dua jendela pemilihan berurutan (orang, lalu objek) dengan pratinjau yang memakai segmentasi & pengukuran
    YANG SAMA dengan pengukuran per frame. Mengembalikan (spec_p, spec_o, nomor_frame_terakhir)."""
    cur = {"idx": start_idx}

    def make(rl_, rr_, idx):
        fr = m.prepare(rl_, rr_, picking=True)
        fr["idx"] = idx
        return fr

    def load(delta):
        if src.is_cam:
            if delta < 0:
                return None
            ok = False
            for _ in range(3):                       # ambil frame TERBARU dari kamera
                ok, L, R = src.read()
            idx = cur["idx"] + 1
        else:
            idx = cur["idx"] + delta * args.sel_step
            if idx < 0:
                return None
            src.seek(idx)
            ok, L, R = src.read()
        if not ok:
            return None
        cur["idx"] = idx
        a_, b_ = calib.rectify(L, R)
        return make(a_, b_, idx)

    def mask_p(sp, fr):
        return segment_person_sel(fr, sp, sp["zref"], None, args)

    def mask_o(sp, fr):
        return segment_object_sel(fr, sp, sp["zref"])

    auto = lambda kind, box, fr: auto_seed(kind, box, fr, args)
    fr0 = make(rl, rr, start_idx)

    print("\n[1/2] Pilih ORANG: seret kotak dari kepala sampai kaki, lalu (bila perlu) klik di BADAN (dada/perut), "
          "bukan di objek. ENTER bila area hijau sudah benar.")
    sel_p = Selector("orang", spec_p, fr0, mask_p, lambda mk, sp, fr: preview_person(mk, sp, fr, args), auto,
                     load_fn=load, min_px=2000)
    spec_p, mk_p = sel_p.run("PILIH ORANG")
    fr = sel_p.data
    spec_p["ref_area"] = mask_area_cm2(mk_p, float(np.median(fr["Z"][mk_p])), calib.f)
    m.win_p = box_of(spec_p, *fr["Z"].shape[::-1])

    def others(fr_):
        return [(segment_person_sel(fr_, spec_p, spec_p["zref"], None, args), (0, 200, 0))]

    print("\n[2/2] Pilih OBJEK: klik satu titik PADA objek yang dipegang (atau seret kotak di sekitarnya). "
          "Bila tangan/badan ikut terpilih: '-' (toleransi lebih kecil), klik kanan pada bagian yang salah, atau H.")
    sel_o = Selector("objek", spec_o, fr, mask_o, lambda mk, sp, fr_: preview_object(mk, sp, fr_, args), auto,
                     load_fn=load, others_fn=others, min_px=150)
    spec_o, mk_o = sel_o.run("PILIH OBJEK")
    fr = sel_o.data
    spec_o["ref_area"] = mask_area_cm2(mk_o, float(np.median(fr["Z"][mk_o])), calib.f)
    return spec_p, spec_o, cur["idx"]


# =====================================================================
# 5c. PENYELARAS OTOMATIS: urutan kiri/kanan + sisa ketidaksejajaran, diukur dari VIDEO itu sendiri
# =====================================================================
# Mengapa: kalibrasi dibuat pada suatu waktu, video direkam di waktu lain. Dua hal sering berbeda:
#   (a) urutan kiri/kanan tertukar (mis. kalibrasi lama tanpa penanda 'swapped');
#   (b) kamera webcam autofokus/zoom sedikit berubah (skala beda ~1-2%) -> hasil rectification
#       masih meleset beberapa piksel ke arah vertikal (baris kiri/kanan tidak sama lagi).
# Cara: titik fitur (Shi-Tomasi) dicocokkan kiri<->kanan dengan Lucas-Kanade (dicek maju-mundur), lalu
# selisih baris dy = y_kiri - y_kanan pada gambar rectified dipasang ke model (beda skala vertikal s,
# rotasi th, geser ty) secara robust (IRLS Tukey). Hasilnya dipakai untuk menggeser gambar kanan KE ARAH
# VERTIKAL SAJA. Model dicek pada frame yang TIDAK dipakai untuk memasangnya (angka sebelum/sesudah dicetak).
# BATAS: yang terlihat dari baris hanya skala vertikal; skala horizontal (yang ikut mengubah disparity dan
# jarak) TIDAK bisa diukur dari baris, jadi tidak dikoreksi. Beda skala besar = tanda kalibrasi perlu diulang.
def feature_pairs(gl, gr, fb=0.3, dy_max=14.0):
    """Pasangan titik (kiri, kanan) yang konsisten pada dua ukuran jendela LK + cek maju-mundur."""
    p0 = cv2.goodFeaturesToTrack(gl, 5000, 0.003, 6, blockSize=7)
    if p0 is None:
        return np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32)
    p0 = np.asarray(p0, np.float32).reshape(-1, 1, 2)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 40, 0.005)
    res = []
    for win in (15, 25):
        kw = dict(winSize=(win, win), maxLevel=4, criteria=crit)
        q, s1, _ = cv2.calcOpticalFlowPyrLK(gl, gr, p0, None, **kw)
        b, s2, _ = cv2.calcOpticalFlowPyrLK(gr, gl, q, None, **kw)
        good = (s1.ravel() == 1) & (s2.ravel() == 1) & (np.linalg.norm((b - p0).reshape(-1, 2), axis=1) < fb)
        res.append((q.reshape(-1, 2), good))
    ok = res[0][1] & res[1][1] & (np.linalg.norm(res[0][0] - res[1][0], axis=1) < 0.4)
    pl = p0.reshape(-1, 2)[ok]
    pr = (0.5 * (res[0][0] + res[1][0]))[ok]
    d = pl[:, 0] - pr[:, 0]
    keep = (d > 3) & (d < 300) & (np.abs(pl[:, 1] - pr[:, 1]) < dy_max)
    return pl[keep], pr[keep]


def robust_sigma(x):
    x = np.asarray(x, np.float64)
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def fit_similarity(pl, pr, cx, cy):
    """dy = y_kiri - y_kanan = -s*(y_kanan-cy) + th*(x_kanan-cx) - ty  (IRLS Tukey) -> (s, th, ty).
    s = beda skala VERTIKAL kanan-vs-kiri, th = rotasi kecil (rad), ty = geser vertikal (px)."""
    dy = pl[:, 1] - pr[:, 1]
    A = np.c_[-(pr[:, 1] - cy), (pr[:, 0] - cx), -np.ones(len(dy))]
    w = np.ones(len(dy))
    co = np.zeros(3)
    for _ in range(15):
        co, *_ = np.linalg.lstsq(A * w[:, None], dy * w, rcond=None)
        r = dy - A @ co
        sg = 1.4826 * np.median(np.abs(r)) + 1e-6
        u = r / (4.685 * sg)
        w = np.where(np.abs(u) < 1, (1 - u * u) ** 2, 0.0)
    return co


def vertical_affine(co, cx, cy):
    """Matriks 2x3 (dst = M @ [x, y, 1]) yang HANYA menggeser gambar kanan ke arah vertikal: y' = y + dy(x, y).
    Hanya bagian yang terlihat dari selisih baris yang dikoreksi; kolom (x) sengaja tidak disentuh karena
    skala horizontal tidak bisa diukur dari selisih baris, sedangkan menggesernya langsung mengubah disparity
    (dan jarak)."""
    s, th, ty = co
    return np.array([[1.0, 0.0, 0.0],
                     [th, 1.0 - s, s * cy - th * cx - ty]])


def warp_points(M, p):
    return p @ M[:, :2].T + M[:, 2]


def widen_view(calib, alpha):
    """Hitung ulang rectification dengan alpha baru (dari K, D, R, T di file kalibrasi). alpha=0: potong semua tepi
    hitam (bidang pandang sempit, kepala/kaki mudah terpotong); alpha=1: semua piksel kamera tetap terlihat
    (bidang pandang lebar, fokus f lebih kecil). Disparity->jarak tetap benar karena Q ikut dihitung ulang."""
    c = copy.copy(calib)
    c.R1, c.R2, c.P1, c.P2, c.Q, _, _ = cv2.stereoRectify(
        calib.K1, calib.D1, calib.K2, calib.D2, calib.size, calib.R, calib.T,
        flags=cv2.CALIB_ZERO_DISPARITY, alpha=alpha)
    c.f, c.cx, c.cy = float(c.P1[0, 0]), float(c.P1[0, 2]), float(c.P1[1, 2])
    c.baseline = float(-c.P2[0, 3] / c.P2[0, 0])
    c._m1 = cv2.initUndistortRectifyMap(c.K1, c.D1, c.R1, c.P1, c.size, cv2.CV_16SC2)
    c._m2 = cv2.initUndistortRectifyMap(c.K2, c.D2, c.R2, c.P2, c.size, cv2.CV_16SC2)
    return c


class AlignedCalib:
    """Pembungkus StereoCalib: rectify() biasa, lalu gambar kanan digeser oleh matriks koreksi M (bila ada).
    Atribut lain (f, Q, baseline, ...) diteruskan apa adanya."""

    def __init__(self, calib, M=None, info=None):
        self._c, self.M, self.info = calib, M, info or {}

    def __getattr__(self, name):
        return getattr(self._c, name)

    def rectify(self, left, right):
        l, r = self._c.rectify(left, right)
        if self.M is not None:
            r = cv2.warpAffine(r, self.M, (r.shape[1], r.shape[0]), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)
        return l, r


def sample_raw_pairs(args, n=6):
    """Ambil n pasang frame mentah (kiri, kanan) yang tersebar di file video."""
    src = StereoSource(args.source, args.left, args.right, args.layout, False, args.width, args.height, args.mjpg)
    out = []
    try:
        total = int(src.capL.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            total = 300
        for i in np.linspace(0.03, 0.85, n):
            src.seek(int(i * total))
            ok, L, R = src.read()
            if ok:
                out.append((L, R))
    finally:
        src.release()
    return out


def auto_align(calib, args):
    """Tentukan urutan kiri/kanan & koreksi sisa ketidaksejajaran. Mengembalikan (swap, AlignedCalib, laporan)."""
    log = []
    say = lambda t: (print(t), log.append(t))
    if str(args.source if args.source is not None else args.left).isdigit():
        say("Penyelaras otomatis dilewati (kamera langsung). Bila kiri/kanan tertukar pakai --swap; untuk penyelaras, "
            "rekam dulu lalu jalankan pada file video.")
        return args.swap, AlignedCalib(calib), log
    raw = sample_raw_pairs(args)
    if len(raw) < 2:
        say("Penyelaras: frame contoh terlalu sedikit, dilewati.")
        return args.swap, AlignedCalib(calib), log

    def pairs_for(swap):
        out = []
        for L, R in raw:
            a, b = (R, L) if swap else (L, R)
            rl, rr = calib.rectify(a, b)
            pl, pr = feature_pairs(cv2.cvtColor(rl, cv2.COLOR_BGR2GRAY), cv2.cvtColor(rr, cv2.COLOR_BGR2GRAY),
                                   dy_max=60.0)
            out.append((pl, pr))
        return out

    say("Penyelaras otomatis (dari %d frame contoh video):" % len(raw))
    swap = args.swap
    P = pairs_for(swap)
    if not args.no_auto_swap:
        Q = pairs_for(not swap)
        score = lambda PP: float(np.median(np.abs(np.concatenate([p[:, 1] - r[:, 1] for p, r in PP])))) \
            if sum(len(p) for p, _ in PP) >= 100 else float("inf")
        s_now, s_alt = score(P), score(Q)
        say("  urutan kiri/kanan: median |dy| sekarang = %.2f px, bila ditukar = %.2f px" % (s_now, s_alt))
        if s_alt < 0.6 * s_now:
            swap, P = not swap, Q
            say("  -> kiri/kanan DITUKAR otomatis (jauh lebih sejajar). Tambahkan %s pada perintah berikutnya "
                "agar tidak perlu menebak ulang." % ("--swap" if swap else "(tanpa --swap)"))
    if args.no_koreksi:
        return swap, AlignedCalib(calib), log
    P = [(p[np.abs(p[:, 1] - r[:, 1]) < 14.0], r[np.abs(p[:, 1] - r[:, 1]) < 14.0]) for p, r in P]
    P = [(p, r) for p, r in P if len(p) >= 30]
    n_pts = sum(len(p) for p, _ in P)
    if len(P) < 2 or n_pts < 300:
        say("  koreksi sisa ketidaksejajaran: titik cocok terlalu sedikit (%d), dilewati." % n_pts)
        return swap, AlignedCalib(calib), log
    cx, cy = calib.cx, calib.cy
    fit_idx, val_idx = list(range(0, len(P), 2)), list(range(1, len(P), 2))
    cat = lambda idx: (np.vstack([P[i][0] for i in idx]), np.vstack([P[i][1] for i in idx]))
    plf, prf = cat(fit_idx)
    plv, prv = cat(val_idx)
    co_half = fit_similarity(plf, prf, cx, cy)
    dy_b = plv[:, 1] - prv[:, 1]
    dy_a = plv[:, 1] - warp_points(vertical_affine(co_half, cx, cy), prv)[:, 1]
    sb, sa = robust_sigma(dy_b), robust_sigma(dy_a)
    say("  sisa vertikal (frame uji yang tidak dipakai memasang model): sebelum = %.2f px, sesudah = %.2f px "
        "(dalam +-1 px: %.0f%% -> %.0f%%)" % (sb, sa, 100 * (np.abs(dy_b) <= 1).mean(), 100 * (np.abs(dy_a) <= 1).mean()))
    plA, prA = cat(range(len(P)))
    co = fit_similarity(plA, prA, cx, cy)
    if sa > 0.85 * sb or (abs(co[0]) < 0.002 and abs(co[1]) < 0.0005 and abs(co[2]) < 0.3):
        say("  koreksi tidak bermanfaat/tidak perlu -> tidak dipakai.")
        return swap, AlignedCalib(calib), log
    M = vertical_affine(co, cx, cy)
    say("  koreksi DIPAKAI (hanya arah vertikal): beda skala vertikal %+.2f%% | rotasi %+.3f derajat | geser %+.2f px"
        % (100 * co[0], np.degrees(co[1]), co[2]))
    if abs(co[0]) > 0.005:
        say("  catatan: beda skala >0,5% biasanya karena fokus/zoom webcam berbeda dari saat kalibrasi. Koreksi ini "
            "hanya memperbaiki baris; skala disparity (jarak) bisa tetap meleset beberapa persen. Untuk hasil terbaik "
            "kalibrasi ulang dengan fokus dikunci (manual) lalu rekam dengan fokus yang sama.")
    return swap, AlignedCalib(calib, M, dict(s=co[0], th=co[1], ty=co[2], before=sb, after=sa)), log


# =====================================================================
# 6. PEMROSES FRAME
# =====================================================================
class Measurer:
    def __init__(self, calib, args, W, H, roi_p=None, roi_o=None, spec_p=None, spec_o=None):
        self.c, self.a, self.W, self.H = calib, args, W, H
        self.sgbm, self.numd = make_sgbm(calib, args.zmin, args.block, args.scale)
        self.rng = np.random.default_rng(0)
        self.set_targets(roi_p, roi_o, spec_p, spec_o)

    def set_targets(self, roi_p=None, roi_o=None, spec_p=None, spec_o=None):
        """Sasaran per orang/objek: mode KLASIK (ROI -> tebakan otomatis) atau mode PILIHAN (spec titik benih)."""
        a, W, H = self.a, self.W, self.H
        self.spec_p, self.spec_o = spec_p, spec_o
        self.win_p = box_of(spec_p, W, H) if spec_p is not None else (
            to_win(roi_p, W, H, a.margin_orang) if roi_p is not None else None)
        if spec_o is not None:
            self.win_o = box_of(spec_o, W, H) if spec_o.get("box") else None
        else:
            self.win_o = to_win(roi_o, W, H, a.margin_objek) if roi_o is not None else None
        if spec_p is not None and spec_p.get("box") is None:
            spec_p["box"] = self.win_p
        if spec_o is not None and spec_o.get("box") is not None:
            spec_o["box"] = self.win_o
        self.floor, self.k = None, 0
        self.clip_o = self.clip_p = False
        self.rej_o = self.rej_p = 0
        self.warn = []

    # ---- satu frame: disparity -> titik 3D (+ bidang lantai) ----
    def prepare(self, rect_l, rect_r, picking=False):
        a, c = self.a, self.c
        gl = cv2.cvtColor(rect_l, cv2.COLOR_BGR2GRAY)
        gr = cv2.cvtColor(rect_r, cv2.COLOR_BGR2GRAY)
        d, pts, valid = compute_3d(c, self.sgbm, gl, gr, a.scale, a.zmin, a.zmax)
        if not a.no_floor and (picking or self.floor is None or self.k % a.floor_every == 0):
            ex = [w for w in (self.win_p, self.win_o) if w is not None]
            fl = fit_floor(d, valid, c, ex, a, self.rng)
            if fl is not None:
                self.floor = fl[:2]          # (normal ke atas, offset); fl[2] = jumlah titik inlier
        if not picking:
            self.k += 1
        return dict(bgr=rect_l, d=d, pts=pts, Z=pts[:, :, 2], valid=valid,
                    floor=None if a.no_floor else self.floor, f=c.f)

    # ---- mode pilihan: tumbuhkan daerah dari titik benih ----
    def grow_target(self, sp, fr, kind, obj_mask):
        Z, valid = fr["Z"], fr["valid"]
        z = None
        if sp["seed"] is not None:
            z = seed_depth(Z, valid, sp["seed"]) or seed_depth(Z, valid, sp["seed"], r=12)
        if z is not None and sp["zref"] is not None and abs(z - sp["zref"]) > max(sp["tol"], 12.0):
            z = None                                      # titik benih jatuh di benda lain (benda bergerak)
        if z is None:
            z = sp["zref"]                                # lubang kedalaman di titik benih -> pakai nilai terakhir
        if z is None:
            self.warn.append("! titik benih %s tidak punya data kedalaman" % kind.upper())
            return None, None
        sp["zref"] = z
        if sp.get("box") is None:                         # kotak belum diberikan: objek = sekitar titik benih
            sp["box"] = default_box(sp["seed"], z, self.c.f, self.W, self.H) if kind == "objek" \
                else (0, 0, self.W, self.H)
            if kind == "objek":
                self.win_o = box_of(sp, self.W, self.H)
            else:
                self.win_p = box_of(sp, self.W, self.H)
        mk = segment_object_sel(fr, sp, z) if kind == "objek" else segment_person_sel(fr, sp, z, obj_mask, self.a)
        return (mk if mk.any() else None), z

    def gate(self, sp, mask, zmed, name):
        """Gerbang kualitas: luas siluet fisik harus mendekati acuan (cegah daerah 'bocor' ke dinding/badan)."""
        area = mask_area_cm2(mask, zmed, self.c.f)
        if sp.get("ref_area") is None:
            sp["ref_area"] = area
            return True
        g = self.a.gerbang_luas
        if g <= 0:
            return True
        r = area / sp["ref_area"] - 1.0
        if abs(r) > g:
            self.warn.append("! luas siluet %s %+.0f%% dari acuan -> frame dilewati" % (name, 100 * r))
            return False
        return True

    def process(self, rect_l, rect_r):
        return self.measure(self.prepare(rect_l, rect_r))

    def measure(self, fr):
        a, c = self.a, self.c
        rect_l, d, pts, valid, Z, fl2 = fr["bgr"], fr["d"], fr["pts"], fr["valid"], fr["Z"], fr["floor"]
        self.warn = []
        row = {}
        row["lantai"] = int(fl2 is not None)
        if fl2 is not None:
            row["miring_lantai_deg"] = float(np.degrees(np.arccos(np.clip(fl2[0] @ UP_CAM, -1, 1))))
        up = fl2[0] if fl2 is not None else UP_CAM

        # ---- objek ----
        if self.spec_o is not None:
            mo, zo = self.grow_target(self.spec_o, fr, "objek", None)
        else:
            mo, zo = segment_object(Z, valid, self.win_o, rect_l, a)
        ob = None
        if mo is not None and mo.sum() >= 150:
            P = clean_object_points(mo, pts, a.core_px)
            if a.isi_objek:
                P = np.vstack([P, fill_hull_points(mo, d, valid, c)])
            dims = object_dims(P, up, a.axes) if P.shape[0] >= 50 else None
            cen = np.median(P, axis=0)
            if dims is not None:
                ob = dict(panjang=dims[0], lebar=dims[1], tinggi=dims[2], z=float(cen[2]),
                          dist=float(np.linalg.norm(cen)), n=int(P.shape[0]))
            if ob is not None and self.spec_o is not None and not self.gate(self.spec_o, mo, float(cen[2]), "OBJEK"):
                ob, mo = None, None
                self.rej_o += 1
                row["obj_ditolak"] = 1
        else:
            mo = None
        # ---- orang ----
        if self.spec_p is not None:
            mp, zp = self.grow_target(self.spec_p, fr, "orang", mo)
        else:
            mp, zp = segment_person(Z, pts, valid, self.win_p, self.win_o, fl2, a)
        pe = measure_person(mp, pts, fl2) if (mp is not None and mp.sum() >= 2000) else None
        if pe is not None and self.spec_p is not None and not self.gate(self.spec_p, mp, pe["z"], "ORANG"):
            pe = None
            self.rej_p += 1
            row["orang_ditolak"] = 1
        if pe is None:
            mp = None

        self.clip_o = self.clip_p = False
        if mo is not None:                                # siluet menyentuh tepi kotak ROI = mungkin terpotong
            bb, (x0, y0, x1, y1) = mask_bbox(mo), self.win_o
            self.clip_o = bb[0] <= x0 + 1 or bb[1] <= y0 + 1 or bb[2] >= x1 - 1 or bb[3] >= y1 - 1
            row["obj_roi_clip"] = int(self.clip_o)
        if pe is not None:
            bb, (x0, y0, x1, y1) = mask_bbox(mp), self.win_p
            self.clip_p = bb[1] <= y0 + 1 or bb[0] <= x0 + 1 or bb[2] >= x1 - 1
            row.update(orang_tinggi=pe["tinggi"], orang_z=pe["z"], orang_jarak=pe["dist"],
                       orang_cut=int(pe["cut"]), orang_roi_clip=int(self.clip_p))
        if ob is not None:
            row.update(obj_panjang=ob["panjang"], obj_lebar=ob["lebar"], obj_tinggi=ob["tinggi"],
                       obj_z=ob["z"], obj_jarak=ob["dist"], obj_npts=ob["n"])

        if a.track:                                       # jendela mengikuti hasil frame ini
            if mp is not None:
                bb = mask_bbox(mp)
                self.win_p = to_win((bb[0], bb[1], bb[2] - bb[0], bb[3] - bb[1]), self.W, self.H, 0.15)
                if self.spec_p is not None:               # mode pilihan: kotak + titik benih + kedalaman ikut bergerak
                    self.spec_p.update(box=self.win_p, seed=interior_point(mp) or self.spec_p["seed"],
                                       zref=float(np.median(Z[mp])))
            if mo is not None:
                bb = mask_bbox(mo)
                self.win_o = to_win((bb[0], bb[1], bb[2] - bb[0], bb[3] - bb[1]), self.W, self.H, 0.10)
                if self.spec_o is not None:
                    self.spec_o.update(box=self.win_o, seed=interior_point(mo) or self.spec_o["seed"],
                                       zref=float(np.median(Z[mo])))
        return row, self.annotate(rect_l, d, valid, mp, mo, pe, ob)

    def annotate(self, rect_l, d, valid, mp, mo, pe, ob):
        vis = rect_l.copy()
        for m, col in ((mp, (0, 200, 0)), (mo, (0, 140, 255))):
            if m is not None:
                vis[m] = (0.55 * vis[m] + 0.45 * np.array(col)).astype(np.uint8)
                cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(vis, cs, -1, col, 2)
        for sp in (self.spec_p, self.spec_o):             # tampilkan pilihan yang dipakai: kotak + titik benih
            if sp is not None and sp.get("box"):
                cv2.rectangle(vis, tuple(sp["box"][:2]), tuple(sp["box"][2:]), (0, 255, 255), 1)
                if sp.get("seed"):
                    cv2.drawMarker(vis, tuple(sp["seed"]), (0, 255, 0), cv2.MARKER_CROSS, 16, 2)
        lines = []
        if pe is not None:
            xs = np.nonzero(mp[pe["r0"]])[0]
            x = int(xs.mean())
            cv2.line(vis, (x, pe["r0"]), (x, pe["r1"]), (255, 255, 0), 2)
            lines.append("ORANG  tinggi=%s cm  jarak Z=%.0f cm" %
                         ("%.1f" % pe["tinggi"] if np.isfinite(pe["tinggi"]) else "n/a", pe["z"]))
            if pe["cut"]:
                lines.append("   (kepala/kaki terpotong tepi gambar)")
        if ob is not None:
            lines.append("OBJEK  P=%.1f L=%.1f T=%.1f cm  jarak Z=%.0f cm" %
                         (ob["panjang"], ob["lebar"], ob["tinggi"], ob["z"]))
        if self.clip_o:
            lines.append("! siluet OBJEK menyentuh tepi ROI -> lebarkan kotak objek")
        if self.clip_p:
            lines.append("! siluet ORANG menyentuh tepi ROI -> lebarkan kotak orang")
        lines.extend(self.warn)
        lines.append("lantai: %s" % ("terdeteksi" if self.floor is not None and not self.a.no_floor else "tidak ada"))
        for i, t in enumerate(lines):
            cv2.putText(vis, t, (12, 34 + 34 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4)
            cv2.putText(vis, t, (12, 34 + 34 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        dv = (np.clip(d, 0, self.numd) * 255.0 / self.numd).astype(np.uint8)
        cm = cv2.applyColorMap(dv, cv2.COLORMAP_JET)
        cm[d <= 1.0] = 0
        out = np.hstack([vis, cm])
        s = min(1.0, 1600.0 / out.shape[1])
        return cv2.resize(out, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else out


# =====================================================================
# 7. ROI, RINGKASAN, EVALUASI
# =====================================================================
def parse_roi(s):
    try:
        x, y, w, h = [int(float(v)) for v in s.split(",")]
        return x, y, w, h
    except Exception:
        raise SystemExit("Format ROI salah: pakai x,y,w,h  (contoh 470,170,160,450)")


def pick_roi(img, text):
    win = "ROI"
    s = min(1.0, 1280.0 / img.shape[1])
    vis = cv2.resize(img, None, fx=s, fy=s) if s < 1 else img.copy()
    cv2.putText(vis, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    r = cv2.selectROI(win, vis, showCrosshair=False, fromCenter=False)
    cv2.destroyWindow(win)
    if r[2] <= 0 or r[3] <= 0:
        raise SystemExit("ROI tidak dipilih.")
    return tuple(int(round(v / s)) for v in r)


def robust(vals):
    v = np.asarray([x for x in vals if x is not None and np.isfinite(x)], float)
    if v.size == 0:
        return None
    med = np.median(v)
    sig = 1.4826 * np.median(np.abs(v - med))
    v2 = v[np.abs(v - med) <= max(3 * sig, 1.0)]       # buang pencilan > 3 sigma-robust
    return dict(n=int(v2.size), n_all=int(v.size), median=float(np.median(v2)), mean=float(v2.mean()),
                std=float(v2.std()), mn=float(v2.min()), mx=float(v2.max()))


METRICS = [  # (kolom, nama, argumen GT, jenis)
    ("orang_tinggi", "Tinggi orang", "gt_tinggi_orang", "ukuran"),
    ("orang_z", "Jarak orang (kedalaman Z)", "gt_jarak_orang", "jarak"),
    ("orang_jarak", "Jarak orang (Euclid)", None, "jarak"),
    ("obj_panjang", "Objek: panjang", "gt_obj_panjang", "ukuran"),
    ("obj_lebar", "Objek: lebar", "gt_obj_lebar", "ukuran"),
    ("obj_tinggi", "Objek: tinggi", "gt_obj_tinggi", "ukuran"),
    ("obj_z", "Jarak objek (kedalaman Z)", "gt_jarak_objek", "jarak"),
    ("obj_jarak", "Jarak objek (Euclid)", None, "jarak"),
]


def summarize(rows, args, out_dir):
    head = "%-28s %6s %9s %7s %9s %9s %8s" % ("Besaran", "n", "Program", "Std", "Manual", "Selisih", "Galat")
    lines = [head, "-" * len(head)]
    csv_rows = []
    for key, name, gt_arg, kind in METRICS:
        s = robust([r.get(key) for r in rows])
        if s is None:
            lines.append("%-28s  (tidak ada pengukuran valid)" % name)
            continue
        gt = getattr(args, gt_arg) if gt_arg else None
        if gt is not None:
            diff = s["median"] - gt
            err = 100.0 * diff / gt
            lines.append("%-28s %6d %7.1f cm %5.1f cm %7.1f cm %+7.1f cm %+7.1f%%" %
                         (name, s["n"], s["median"], s["std"], gt, diff, err))
            csv_rows.append([name, s["n"], "%.2f" % s["median"], "%.2f" % s["std"], gt, "%.2f" % diff, "%.2f" % err])
        else:
            lines.append("%-28s %6d %7.1f cm %5.1f cm %9s %9s %8s" % (name, s["n"], s["median"], s["std"], "-", "-", "-"))
            csv_rows.append([name, s["n"], "%.2f" % s["median"], "%.2f" % s["std"], "", "", ""])
    text = "\n".join(lines)
    with open(os.path.join(out_dir, "evaluasi.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["besaran", "n_frame", "median_program_cm", "std_cm", "manual_cm", "selisih_cm", "galat_persen"])
        w.writerows(csv_rows)
    with open(os.path.join(out_dir, "evaluasi.txt"), "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    return text


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_source_args(ap)
    ap.add_argument("--calib", default="calib_stereo.npz")
    ap.add_argument("--out", default="hasil")
    ap.add_argument("--start", type=float, default=0.0, help="mulai dari detik ke-")
    ap.add_argument("--end", type=float, default=0.0, help="berhenti di detik ke- (0 = sampai akhir)")
    ap.add_argument("--step", type=int, default=3, help="proses tiap N frame")
    ap.add_argument("--max-frames", type=int, default=0, help="batas jumlah frame diproses (0 = tanpa batas)")
    ap.add_argument("--roi-orang", default=None, help="x,y,w,h (tanpa jendela)")
    ap.add_argument("--roi-objek", default=None, help="x,y,w,h (tanpa jendela)")
    ap.add_argument("--track", action="store_true", help="jendela ROI mengikuti orang/objek yang bergerak")
    ap.add_argument("--zmin", type=float, default=80.0, help="jarak terdekat yang dicari (cm)")
    ap.add_argument("--zmax", type=float, default=600.0, help="jarak terjauh yang dipercaya (cm)")
    ap.add_argument("--block", type=int, default=7, help="ukuran blok SGBM (ganjil)")
    ap.add_argument("--scale", type=float, default=1.0, help="skala gambar untuk disparity (0.5 = 4x lebih cepat)")
    ap.add_argument("--orang-tol", type=float, default=25.0, help="toleransi kedalaman badan (+-cm)")
    ap.add_argument("--objek-tol", type=float, default=10.0, help="toleransi kedalaman objek (+-cm)")
    ap.add_argument("--margin-orang", type=float, default=0.05, help="pelebaran ROI orang (fraksi)")
    ap.add_argument("--margin-objek", type=float, default=0.0, help="pelebaran ROI objek (fraksi)")
    ap.add_argument("--axes", choices=["gravity", "pca"], default="gravity",
                    help="gravity: tinggi = searah gravitasi, panjang/lebar = bidang horizontal; "
                         "pca: tiga sumbu utama awan titik (panjang>=lebar>=tinggi)")
    ap.add_argument("--skin-filter", action="store_true", help="buang piksel warna kulit (tangan) dari objek")
    ap.add_argument("--core-px", type=int, default=3,
                    help="buang piksel tepi objek: kedalaman acuan dari bagian inti (mask dierosi sekian px); 0 = nonaktif")
    ap.add_argument("--erode", type=int, default=0, help="erosi mask (piksel) bila siluet tampak membengkak")
    ap.add_argument("--isi-objek", action="store_true",
                    help="isi lubang siluet objek polos/tanpa tekstur (kotak putih) lewat cangkang cembung + bidang kedalaman")
    ap.add_argument("--no-floor", action="store_true", help="jangan pakai bidang lantai")
    ap.add_argument("--floor-thr", type=float, default=0.8, help="ambang RANSAC lantai pada disparity (px)")
    ap.add_argument("--floor-band", type=float, default=4.0, help="buang titik setinggi < sekian cm dari lantai")
    ap.add_argument("--floor-tilt", type=float, default=45.0, help="kemiringan maks. normal lantai terhadap sumbu Y kamera")
    ap.add_argument("--floor-every", type=int, default=5, help="estimasi ulang lantai tiap N frame")
    ap.add_argument("--no-show", action="store_true")
    ap.add_argument("--alpha", type=float, default=None,
                    help="hitung ulang rectification dengan alpha 0..1: 1 = semua piksel kamera terlihat (kepala/kaki "
                         "tidak terpotong tepi gambar); default = seperti di file kalibrasi")
    ga = ap.add_argument_group("penyelaras otomatis (dari video itu sendiri)")
    ga.add_argument("--no-auto-swap", action="store_true",
                    help="jangan menguji otomatis apakah kiri/kanan tertukar terhadap kalibrasi")
    ga.add_argument("--no-koreksi", action="store_true",
                    help="jangan koreksi sisa ketidaksejajaran (skala/rotasi/geser vertikal gambar kanan)")
    gp = ap.add_argument_group("memilih orang & objek")
    gp.add_argument("--pilih", action="store_true",
                    help="paksa jendela pemilihan interaktif (nilai --roi-*/--seed-* yang diberikan dipakai sebagai awal)")
    gp.add_argument("--roi-klasik", action="store_true",
                    help="gambar dua kotak dengan selectROI, lalu program MENEBAK permukaan objek (cara lama)")
    gp.add_argument("--seed-orang", default=None, help="u,v titik pada BADAN orang (mode titik benih, tanpa jendela)")
    gp.add_argument("--seed-objek", default=None, help="u,v titik pada OBJEK (mode titik benih, tanpa jendela)")
    gp.add_argument("--excl-orang", action="append", default=[], metavar="u,v,r",
                    help="area bulat yang DIBUANG dari orang (boleh diulang)")
    gp.add_argument("--excl-objek", action="append", default=[], metavar="u,v,r",
                    help="area bulat yang DIBUANG dari objek, mis. tangan (boleh diulang)")
    gp.add_argument("--erode-orang", type=int, default=None, help="pangkas tepi orang (px); default = --erode")
    gp.add_argument("--erode-objek", type=int, default=None, help="pangkas tepi objek (px); default = --erode")
    gp.add_argument("--gerbang-luas", type=float, default=0.5,
                    help="mode titik benih: frame dilewati bila luas siluet fisik menyimpang > sekian (0.5 = 50%%) dari "
                         "acuan; 0 = nonaktif")
    gp.add_argument("--sel-step", type=int, default=10, help="jendela pemilihan: tombol , . meloncat sekian frame")
    g = ap.add_argument_group("ukuran asli (manual) untuk evaluasi, dalam cm")
    for n_, h_ in (("gt-tinggi-orang", "tinggi badan"), ("gt-jarak-orang", "jarak kamera-orang (diukur meteran)"),
                   ("gt-obj-panjang", "panjang objek"), ("gt-obj-lebar", "lebar objek"),
                   ("gt-obj-tinggi", "tinggi objek"), ("gt-jarak-objek", "jarak kamera-objek")):
        g.add_argument("--" + n_, type=float, default=None, help=h_)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    calib = StereoCalib(args.calib)
    if getattr(calib, "swapped", False):                # kalibrasi menandai kamera tertukar -> tukar otomatis
        args.swap = not args.swap
        print("Catatan: kalibrasi menandai urutan kamera terbalik; kiri/kanan ditukar otomatis.")
    if args.alpha is not None:
        calib = widen_view(calib, args.alpha)
        print("Rectification dihitung ulang dengan alpha=%.2f: f = %.1f px (bidang pandang %s)." %
              (args.alpha, calib.f, "lebih lebar" if args.alpha > 0 else "lebih sempit"))
    args.swap, calib, log_align = auto_align(calib, args)
    with open(os.path.join(args.out, "penyelaras.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(log_align) + "\n")
    src = StereoSource(args.source, args.left, args.right, args.layout, args.swap,
                       args.width, args.height, args.mjpg)
    fps = src.fps
    start_idx = int(args.start * fps) if not src.is_cam else 0
    end_idx = int(args.end * fps) if args.end > 0 else 0
    if start_idx > 0:
        src.seek(start_idx)
    ok, L, R = src.read()
    if not ok:
        raise SystemExit("Tidak bisa membaca frame dari sumber video.")
    rl, rr = calib.rectify(L, R)
    H, W = rl.shape[:2]

    show = not args.no_show
    roi_p = parse_roi(args.roi_orang) if args.roi_orang else None
    roi_o = parse_roi(args.roi_objek) if args.roi_objek else None
    seed_p = parse_pt(args.seed_orang) if args.seed_orang else None
    seed_o = parse_pt(args.seed_objek) if args.seed_objek else None
    given = any(v is not None for v in (roi_p, roi_o, seed_p, seed_o))
    interactive = args.pilih or (not args.roi_klasik and not given)
    if interactive and not show:
        raise SystemExit("Pemilihan interaktif butuh jendela. Tanpa jendela: beri --roi-orang dan --roi-objek "
                         "(mode klasik) atau --seed-orang dan --seed-objek (titik benih).")

    m = Measurer(calib, args, W, H)
    print("f = %.1f px | baseline = %.2f cm | numDisparities = %d | Z = f*B/d" %
          (calib.f, calib.baseline, m.numd))
    spec_p = spec_o = None
    if interactive:
        spec_p = spec_from_args("orang", args, roi_p, seed_p, args.excl_orang)
        spec_o = spec_from_args("objek", args, roi_o, seed_o, args.excl_objek)
        spec_p, spec_o, sel_idx = interactive_select(m, args, calib, src, rl, rr, start_idx, spec_p, spec_o)
        if src.is_cam:
            ok, L, R = src.read()
        else:
            if sel_idx != start_idx:
                print("Pengukuran dimulai dari frame %d (frame tempat Anda memilih)." % sel_idx)
            start_idx = sel_idx
            src.seek(start_idx)
            ok, L, R = src.read()
        if not ok:
            raise SystemExit("Tidak bisa membaca frame setelah pemilihan.")
        rl, rr = calib.rectify(L, R)
        print("\n=== Pilihan Anda tersimpan. Ulangi tanpa memilih lagi dengan menambahkan: ===")
        print("  %s \\\n  %s%s\n" % (spec_cli(spec_p, "orang"), spec_cli(spec_o, "objek"),
                                    ("" if src.is_cam else " --start %.3f" % (start_idx / fps))))
    else:
        if seed_p is not None:
            spec_p = spec_from_args("orang", args, roi_p, seed_p, args.excl_orang)
        elif roi_p is None:
            if not show:
                raise SystemExit("Beri --roi-orang atau --seed-orang (tanpa jendela).")
            roi_p = pick_roi(rl, "Kotak ORANG (kepala sampai kaki), lalu ENTER")
        if seed_o is not None:
            spec_o = spec_from_args("objek", args, roi_o, seed_o, args.excl_objek)
        elif roi_o is None:
            if not show:
                raise SystemExit("Beri --roi-objek atau --seed-objek (tanpa jendela).")
            roi_o = pick_roi(rl, "Kotak OBJEK yang dipegang, lalu ENTER")
        print("Mode: orang = %s | objek = %s" % ("titik benih" if spec_p is not None else "klasik (tebakan otomatis)",
                                                 "titik benih" if spec_o is not None else "klasik (tebakan otomatis)"))
        if roi_p is not None and roi_o is not None:
            print("ROI orang = %d,%d,%d,%d   ROI objek = %d,%d,%d,%d" % (roi_p + roi_o))
    m.set_targets(roi_p, roi_o, spec_p, spec_o)

    rows, writer, saved_example, k, done = [], None, False, start_idx, 0
    first = True
    while True:
        if first:
            first = False
        else:
            ok, L, R = src.read()
            if not ok:
                break
            k += 1
            rl, rr = calib.rectify(L, R)
        if end_idx and k > end_idx:
            break
        if (k - start_idx) % args.step:
            continue
        row, vis = m.process(rl, rr)
        row.update(frame=k, t=round(k / fps, 3))
        rows.append(row)
        done += 1
        if writer is None:
            writer = cv2.VideoWriter(os.path.join(args.out, "anotasi.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                     max(1.0, fps / args.step), (vis.shape[1], vis.shape[0]))
        writer.write(vis)
        if not saved_example and "orang_tinggi" in row and "obj_panjang" in row:
            cv2.imwrite(os.path.join(args.out, "contoh_frame.png"), vis)
            saved_example = True
        if done % 10 == 0:
            print("  frame %d diproses (%d)" % (k, done))
        if show:
            cv2.imshow("Pengukuran (Q = berhenti)", vis)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
        if args.max_frames and done >= args.max_frames:
            break
    if writer is not None:
        writer.release()
    src.release()
    if show:
        cv2.destroyAllWindows()

    cols = ["frame", "t", "lantai", "miring_lantai_deg", "orang_tinggi", "orang_z", "orang_jarak", "orang_cut",
            "obj_panjang", "obj_lebar", "obj_tinggi", "obj_z", "obj_jarak", "obj_npts", "obj_roi_clip", "orang_roi_clip",
            "obj_ditolak", "orang_ditolak"]
    with open(os.path.join(args.out, "per_frame.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({c: ("%.3f" % r[c] if isinstance(r.get(c), float) else r.get(c, "")) for c in cols})

    print("\n=== HASIL (median %d frame) ===" % len(rows))
    print(summarize(rows, args, args.out))
    for key, nama, opt in (("obj_roi_clip", "objek", "--roi-objek"), ("orang_roi_clip", "orang", "--roi-orang")):
        nc = sum(int(r.get(key, 0)) for r in rows)
        if nc:
            print("PERINGATAN: siluet %s menyentuh tepi kotak ROI di %d dari %d frame -> ukuran bisa terpotong. "
                  "Lebarkan %s." % (nama, nc, len(rows), opt))
    for nama, n_rej, opt in (("objek", m.rej_o, "--objek-tol / --erode-objek / --excl-objek"),
                             ("orang", m.rej_p, "--orang-tol / --erode-orang / --excl-orang")):
        if n_rej:
            print("PERINGATAN: luas siluet %s menyimpang dari acuan di %d dari %d frame (frame itu dilewati). "
                  "Periksa pilihan Anda: %s, atau longgarkan --gerbang-luas." % (nama, n_rej, len(rows), opt))
    for nama, sp, key in (("orang", spec_p, "orang_tinggi"), ("objek", spec_o, "obj_panjang")):
        if sp is not None and not any(key in r for r in rows):
            print("PERINGATAN: TIDAK ADA pengukuran %s yang valid. Penyebab umum: titik benih jatuh di area tanpa "
                  "data kedalaman (polos/silau/terlalu dekat), area terpilih terlalu kecil, atau semua frame ditolak "
                  "gerbang luas. Pilih ulang dengan --pilih (atau klik titik lain)." % nama)
    for nama, sp in (("orang", spec_p), ("objek", spec_o)):
        if sp is not None and sp.get("ref_area"):
            print("Luas siluet acuan %s: %.0f cm2" % (nama, sp["ref_area"]))
    print("\nTersimpan di '%s': per_frame.csv, evaluasi.csv/.txt, anotasi.mp4, contoh_frame.png" % args.out)


if __name__ == "__main__":
    main()
