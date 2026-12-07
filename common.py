# -*- coding: utf-8 -*-
"""
common.py - fungsi bantu yang dipakai bersama oleh semua skrip.
Hanya memakai OpenCV dan NumPy (+ pustaka standar Python).
"""
import os

import cv2
import numpy as np


# ----------------------------------------------------------------------
# Argumen sumber video (dipakai semua skrip yang membaca kamera/video)
# ----------------------------------------------------------------------
def add_source_args(ap):
    g = ap.add_argument_group("sumber video stereo")
    g.add_argument("--source", default=None,
                   help="video/kamera stereo GABUNGAN: path file atau indeks kamera (mis. 0)")
    g.add_argument("--left", default=None, help="sumber kiri (jika kiri & kanan terpisah)")
    g.add_argument("--right", default=None, help="sumber kanan (jika kiri & kanan terpisah)")
    g.add_argument("--layout", choices=["sbs", "tb"], default="sbs",
                   help="tata letak frame gabungan: sbs = kiri|kanan, tb = atas/bawah")
    g.add_argument("--swap", action="store_true", help="tukar kiri <-> kanan")
    g.add_argument("--width", type=int, default=None,
                   help="lebar frame yang diminta dari kamera. --source gabungan: lebar TOTAL kiri+kanan "
                        "(mis. 2560); --left/--right (dua perangkat): lebar SATU kamera (mis. 1280)")
    g.add_argument("--height", type=int, default=None, help="tinggi frame kamera (mis. 720)")
    g.add_argument("--mjpg", action="store_true",
                   help="paksa codec MJPG pada kamera (perlu untuk resolusi tinggi di banyak kamera UVC)")


def parse_pattern(text):
    """'9x6' -> (9, 6) = jumlah sudut DALAM chessboard (kolom, baris)."""
    try:
        c, r = text.lower().split("x")
        return int(c), int(r)
    except Exception:
        raise SystemExit("Format --pattern salah. Contoh: --pattern 9x6")


def _open_capture(src, width=None, height=None, mjpg=False):
    is_cam = str(src).isdigit()
    if is_cam:
        idx = int(src)
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(idx)
        if mjpg:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        if width:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)  # fokus harus TETAP, kalau berubah kalibrasi tidak berlaku
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # buffer kecil: tidak membaca frame lama (penting untuk dua kamera)
    else:
        cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit("Tidak bisa membuka sumber video: %s" % src)
    return cap, is_cam


class StereoSource:
    """Membaca pasangan frame (kiri, kanan) dari:
       - satu video/kamera gabungan side-by-side (sbs) atau atas-bawah (tb), atau
       - dua video/kamera terpisah (--left dan --right)."""

    def __init__(self, source=None, left=None, right=None, layout="sbs",
                 swap=False, width=None, height=None, mjpg=False):
        self.layout, self.swap = layout, swap
        self.capR = None
        if source is not None:
            self.capL, self.is_cam = _open_capture(source, width, height, mjpg)
        elif left is not None and right is not None:
            self.capL, self.is_cam = _open_capture(left, width, height, mjpg)
            self.capR, _ = _open_capture(right, width, height, mjpg)
        else:
            raise SystemExit("Beri --source (gabungan) ATAU --left dan --right.")
        if self.is_cam:
            self._report(width, height)

    def _report(self, req_w, req_h):
        """Kamera bisa DIAM-DIAM memakai resolusi lain bila mode yang diminta tidak didukung -> laporkan & tolak
        bila kiri/kanan berbeda (kalibrasi dan stereo matching butuh resolusi yang sama persis)."""
        wh = lambda c: (int(c.get(cv2.CAP_PROP_FRAME_WIDTH)), int(c.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        a = wh(self.capL)
        if self.capR is None:
            print("Kamera gabungan: %dx%d" % a)
        else:
            b = wh(self.capR)
            print("Kamera kiri: %dx%d | kamera kanan: %dx%d" % (a + b))
            if a != b:
                raise SystemExit("Resolusi kamera kiri %dx%d dan kanan %dx%d BERBEDA. Samakan dengan "
                                 "--width/--height (mis. 1280 x 720) dan pastikan kedua kamera mendukung "
                                 "mode itu (tambah --mjpg)." % (a + b))
        if req_w and req_h and a != (req_w, req_h):
            print("PERINGATAN: kamera tidak menerima %dx%d, memakai %dx%d. Rekam & kalibrasi harus memakai "
                  "resolusi yang sama." % ((req_w, req_h) + a))

    def _split(self, f):
        h, w = f.shape[:2]
        if self.layout == "sbs":
            return f[:, : w // 2], f[:, w // 2:]
        return f[: h // 2], f[h // 2:]

    def read(self):
        if self.capR is None:
            ok, f = self.capL.read()
            if not ok:
                return False, None, None
            L, R = self._split(f)
        else:
            # dua perangkat terpisah: grab() KEDUANYA dulu (menandai frame hampir bersamaan), baru decode
            # dengan retrieve() -> selisih waktu kiri/kanan sekecil mungkin (tanpa sinkron perangkat keras).
            if not (self.capL.grab() and self.capR.grab()):
                return False, None, None
            okL, L = self.capL.retrieve()
            okR, R = self.capR.retrieve()
            if not (okL and okR):
                return False, None, None
        if self.swap:
            L, R = R, L
        return True, np.ascontiguousarray(L), np.ascontiguousarray(R)

    @property
    def fps(self):
        v = self.capL.get(cv2.CAP_PROP_FPS)
        return float(v) if v and v > 0 else 30.0

    def seek(self, frame_idx):
        self.capL.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        if self.capR is not None:
            self.capR.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)

    def release(self):
        self.capL.release()
        if self.capR is not None:
            self.capR.release()


# ----------------------------------------------------------------------
# Chessboard
# ----------------------------------------------------------------------
def find_corners(gray, pattern, fast=False):
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    if fast:
        flags |= cv2.CALIB_CB_FAST_CHECK
    ok, c = cv2.findChessboardCorners(gray, pattern, flags)
    if not ok:
        return False, None
    c = np.ascontiguousarray(np.asarray(c, np.float32).reshape(-1, 1, 2))  # (N,1,2) di OpenCV 4.x & 5.x
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.001)
    c = cv2.cornerSubPix(gray, c, (11, 11), (-1, -1), crit)
    return True, np.asarray(c, np.float32).reshape(-1, 1, 2)


def board_points(pattern, square):
    """Koordinat 3D sudut chessboard (bidang Z=0) dalam satuan 'square' (cm)."""
    objp = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2) * square
    return objp


def pair_consistent(cL, cR, img_h):
    """Cek kasar: sudut kiri/kanan harus berpasangan (baris y kira-kira sama).
    Menangkap kasus urutan sudut terbalik antara kiri dan kanan."""
    dy = np.abs(cL[:, 0, 1] - cR[:, 0, 1])
    return float(np.median(dy)) < 0.12 * img_h


# ----------------------------------------------------------------------
# Hasil kalibrasi stereo
# ----------------------------------------------------------------------
def compute_rectification(K1, D1, K2, D2, R, T, size, alpha=0.0):
    R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
        K1, D1, K2, D2, size, R, T, flags=cv2.CALIB_ZERO_DISPARITY, alpha=alpha)
    return R1, R2, P1, P2, Q, roi1, roi2


class StereoCalib:
    KEYS = ["K1", "D1", "K2", "D2", "R", "T", "R1", "R2", "P1", "P2", "Q"]

    def __init__(self, path):
        if not os.path.exists(path):
            raise SystemExit("File kalibrasi tidak ditemukan: %s (jalankan 2_kalibrasi.py dulu)" % path)
        d = np.load(path)
        for k in self.KEYS:
            setattr(self, k, d[k])
        self.size = (int(d["image_size"][0]), int(d["image_size"][1]))  # (lebar, tinggi) satu kamera
        self.f = float(self.P1[0, 0])             # fokus setelah rectification (piksel)
        self.cx = float(self.P1[0, 2])
        self.cy = float(self.P1[1, 2])
        self.baseline = float(-self.P2[0, 3] / self.P2[0, 0])  # jarak antar kamera (cm)
        self._m1 = cv2.initUndistortRectifyMap(self.K1, self.D1, self.R1, self.P1, self.size, cv2.CV_16SC2)
        self._m2 = cv2.initUndistortRectifyMap(self.K2, self.D2, self.R2, self.P2, self.size, cv2.CV_16SC2)

    def check(self, img):
        h, w = img.shape[:2]
        if (w, h) != self.size:
            raise SystemExit(
                "Ukuran frame per kamera %dx%d berbeda dengan saat kalibrasi (%dx%d).\n"
                "Rekam video dengan resolusi & pengaturan kamera yang SAMA dengan saat kalibrasi."
                % (w, h, self.size[0], self.size[1]))

    def rectify(self, left, right):
        self.check(left)
        self.check(right)
        l = cv2.remap(left, self._m1[0], self._m1[1], cv2.INTER_LINEAR)
        r = cv2.remap(right, self._m2[0], self._m2[1], cv2.INTER_LINEAR)
        return l, r
