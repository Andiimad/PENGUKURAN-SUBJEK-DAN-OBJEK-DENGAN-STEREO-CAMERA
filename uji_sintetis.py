#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
uji_sintetis.py - (OPSIONAL) membuat data stereo sintetis dengan ukuran yang DIKETAHUI persis,
untuk memastikan seluruh program bekerja tanpa kamera. Hanya memakai OpenCV + NumPy.

    python uji_sintetis.py                      # buat folder uji_sintetis/ berisi chessboard & video
    python 2_kalibrasi.py --images uji_sintetis/calib_images --pattern 9x6 --square 2.5 --out uji_sintetis/calib.npz
    python 3_cek_rectification.py --calib uji_sintetis/calib.npz --source uji_sintetis/video.avi --no-show --out uji_sintetis/hasil
    python 4_ukur.py --calib uji_sintetis/calib.npz --source uji_sintetis/video.avi --no-show --out uji_sintetis/hasil \
        --roi-orang 545,190,130,410 --roi-objek 575,296,70,98 \
        --gt-tinggi-orang 170 --gt-jarak-orang 300 --gt-obj-panjang 20 --gt-obj-tinggi 30 --gt-jarak-objek 240

Adegan sintetis (satuan cm): kamera setinggi 100 cm; lantai; dinding di Z=500; "orang" setinggi
170 cm lebar 50 cm di Z=300; "objek" pelat datar 20 x 30 cm di Z=240 (di depan dada).
Lensa kiri/kanan diberi distorsi barrel, kamera kanan sedikit terotasi (seperti rig nyata).
"""
import argparse
import os

import cv2
import numpy as np

W, H = 1280, 720
F, CX, CY = 700.0, 640.0, 360.0
BASELINE = 6.0
K = np.array([[F, 0, CX], [0, F, CY], [0, 0, 1]], np.float64)


def rot(rx, ry, rz):
    return cv2.Rodrigues(np.array([rx, ry, rz], np.float64))[0]


D_L = np.array([-0.10, 0.04, 0.0, 0.0, 0.0])    # distorsi lensa kiri (barrel)
D_R = np.array([-0.12, 0.05, 0.0, 0.0, 0.0])    # distorsi lensa kanan

# rig stereo sintetis: X_kanan = RS @ X_kiri + TS  (kamera kanan sedikit terotasi)
RS = rot(np.radians(0.3), np.radians(0.8), np.radians(0.4))
TS = np.array([-BASELINE, 0.0, 0.0])


def distort_image(ideal, D, border=200):
    """Terapkan distorsi lensa pada gambar pinhole ideal (remap invers)."""
    u, v = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    uv = np.stack([u, v], -1).reshape(-1, 1, 2)
    ideal_px = cv2.undistortPoints(uv, K, D, P=K).reshape(H, W, 2).astype(np.float32)
    return cv2.remap(ideal, ideal_px[..., 0], ideal_px[..., 1], cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=border)


# ----------------------------- chessboard ------------------------------
def make_board_texture(pattern=(9, 6), ppc=20, square=2.5, margin_sq=1.0):
    cols, rows = pattern[0] + 1, pattern[1] + 1
    sq = int(square * ppc)
    m = int(margin_sq * sq)
    tex = np.full((rows * sq + 2 * m, cols * sq + 2 * m), 255, np.uint8)
    for r in range(rows):
        for c in range(cols):
            if (r + c) % 2 == 0:
                tex[m + r * sq: m + (r + 1) * sq, m + c * sq: m + (c + 1) * sq] = 0
    return tex, m, ppc


def make_calibration_images(out_dir, n=24, seed=1, square=2.5):
    rng = np.random.default_rng(seed)
    os.makedirs(out_dir, exist_ok=True)
    tex, m, ppc = make_board_texture(square=square)
    Rs, Ts = RS, TS
    S = np.array([[1.0 / ppc, 0, -m / ppc], [0, 1.0 / ppc, -m / ppc], [0, 0, 1]])
    cnt = 0
    while cnt < n:
        Rb = rot(*np.radians(rng.uniform(-28, 28, 3)))
        Zc = rng.uniform(50, 90)
        uc, vc = rng.uniform(190, 1090), rng.uniform(130, 590)     # pusat papan di seluruh gambar
        centre3d = np.array([(uc - CX) / F * Zc, (vc - CY) / F * Zc, Zc])
        t = centre3d - Rb @ np.array([11.0, 7.0, 0.0])
        imgs = []
        for (Rc, tc), Dc in (((Rb, t), D_L), ((Rs @ Rb, Rs @ t + Ts), D_R)):
            Hm = K @ np.column_stack([Rc[:, 0], Rc[:, 1], tc]) @ S
            img = cv2.warpPerspective(tex, Hm, (W, H), flags=cv2.INTER_LINEAR, borderValue=200)
            img = distort_image(img, Dc)
            imgs.append(cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_GRAY2BGR))
        gl = cv2.cvtColor(imgs[0], cv2.COLOR_BGR2GRAY)
        gr = cv2.cvtColor(imgs[1], cv2.COLOR_BGR2GRAY)
        okL = cv2.findChessboardCorners(gl, (9, 6))[0]
        okR = cv2.findChessboardCorners(gr, (9, 6))[0]
        if not (okL and okR):
            continue
        cv2.imwrite(os.path.join(out_dir, "left_%03d.png" % cnt), imgs[0])
        cv2.imwrite(os.path.join(out_dir, "right_%03d.png" % cnt), imgs[1])
        cnt += 1
    print("Chessboard sintetis:", cnt, "pasang ->", out_dir)


# ----------------------------- adegan orang+objek ----------------------
def make_texture(h, w, seed, sigma=1.2):
    rng = np.random.default_rng(seed)
    t = rng.normal(0, 1, (h, w)).astype(np.float32)
    t = cv2.GaussianBlur(t, (0, 0), sigma)
    t = (t - t.min()) / (t.max() - t.min())
    return (t * 255).astype(np.float32)


def render_scene(Rc2l, C, tex, D):
    """Ray casting umum. Koordinat kiri: X kanan, Y bawah, Z depan (cm).
    Rc2l = rotasi kamera->koordinat kiri, C = pusat kamera di koordinat kiri, D = distorsi lensa."""
    u, v = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    xn = cv2.undistortPoints(np.stack([u, v], -1).reshape(-1, 1, 2), K, D).reshape(H, W, 2)
    d = np.concatenate([xn, np.ones((H, W, 1), np.float32)], -1).astype(np.float32) @ Rc2l.T.astype(np.float32)
    dx, dy, dz = d[..., 0], d[..., 1], d[..., 2]
    C = np.asarray(C, np.float32)
    CAM_H = 100.0                          # tinggi kamera kiri di atas lantai
    layers = []                            # (t, titik3D, id_tekstur)

    def point(t):
        return np.stack([C[0] + t * dx, C[1] + t * dy, C[2] + t * dz], -1)

    def fronto(z0, xr, yr):                # bidang Z = z0 dengan batas X, Y
        t = (z0 - C[2]) / dz
        p = point(t)
        ok = (t > 0) & (p[..., 0] >= xr[0]) & (p[..., 0] <= xr[1]) & (p[..., 1] >= yr[0]) & (p[..., 1] <= yr[1])
        return np.where(ok, t, np.inf), p

    big = (-1e5, 1e5)
    layers.append(fronto(500.0, big, big) + (0,))                       # dinding
    with np.errstate(divide="ignore", invalid="ignore"):                # lantai Y = CAM_H
        tf = np.where(dy > 1e-5, (CAM_H - C[1]) / dy, np.inf)
    layers.append((tf, point(np.where(np.isfinite(tf), tf, 0)), 1))
    layers.append(fronto(300.0, (-25, 25), (CAM_H - 170, CAM_H)) + (2,))  # orang 50 x 170 cm
    layers.append(fronto(240.0, (-10, 10), (-20, 10)) + (3,))             # objek 20 x 30 cm

    ts = np.stack([l[0] for l in layers])
    best = np.argmin(ts, axis=0)
    out = np.zeros((H, W), np.float32)
    for k, (t, p, tid) in enumerate(layers):
        sel = best == k
        if not sel.any():
            continue
        a = p[..., 0]
        b = p[..., 2] if tid == 1 else p[..., 1]    # lantai: tekstur (X,Z); lainnya (X,Y)
        mx = (np.nan_to_num(a) + 1500).astype(np.float32)
        my = (np.nan_to_num(b) + 1500).astype(np.float32)
        smp = cv2.remap(tex[tid], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        out[sel] = smp[sel]
    return out


def make_video(path, n_frames=10):
    tex = [make_texture(3000, 3000, s) for s in (11, 22, 33, 44)]
    gl = render_scene(np.eye(3), np.zeros(3), tex, D_L)
    gr = render_scene(RS.T, RS.T @ np.array([BASELINE, 0.0, 0.0]), tex, D_R)   # kamera kanan terotasi
    rng = np.random.default_rng(5)
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 15, (2 * W, H))
    for _ in range(n_frames):
        a = np.clip(gl + rng.normal(0, 1.5, gl.shape), 0, 255).astype(np.uint8)
        b = np.clip(gr + rng.normal(0, 1.5, gr.shape), 0, 255).astype(np.uint8)
        fr = np.hstack([cv2.cvtColor(a, cv2.COLOR_GRAY2BGR), cv2.cvtColor(b, cv2.COLOR_GRAY2BGR)])
        vw.write(fr)
    vw.release()
    print("Video sintetis ->", path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="uji_sintetis")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    make_calibration_images(os.path.join(a.out, "calib_images"))
    make_video(os.path.join(a.out, "video.avi"))
