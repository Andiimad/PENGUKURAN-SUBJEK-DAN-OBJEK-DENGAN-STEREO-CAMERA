#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TAMPILAN 2 KAMERA - lihat kamera KIRI dan KANAN berdampingan (live dari kamera, atau dari file video).

    python 5_tampilan_2kamera.py --source 0 --width 2560 --height 720 --mjpg
    python 5_tampilan_2kamera.py --source video_uji.mp4 --calib calib_stereo.npz
    python 5_tampilan_2kamera.py --left 0 --right 1            # dua kamera terpisah

Tombol:
    R      asli <-> rectified          (butuh --calib)
    G      garis horizontal bantu      (titik yang sama harus menyentuh garis yang sama setelah rectification)
    D      peta disparity di bawah     (butuh --calib; warna hangat = dekat)
    X      tukar kiri <-> kanan        (bila posisi kamera ternyata terbalik)
    S      simpan pasangan gambar asli ke folder --out (left_XXX.png / right_XXX.png)
    SPASI  jeda / lanjut
    Q/ESC  keluar

Tanpa jendela (untuk uji/dokumentasi):  --demo hasil/tampilan.png [--rect --grid --disp]
"""
import argparse
import glob
import os
import time

import cv2
import numpy as np

from common import StereoCalib, StereoSource, add_source_args

FONT = cv2.FONT_HERSHEY_SIMPLEX
TITLE = "Tampilan 2 kamera  [R rectify | G grid | D disparity | X tukar | S simpan | SPASI jeda | Q keluar]"


def put(img, text, org, scale=0.7, col=(255, 255, 255)):
    cv2.putText(img, text, org, FONT, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, scale, col, 2, cv2.LINE_AA)


class DispView:
    """Peta disparity cepat (setengah resolusi) untuk pratinjau. Bukan untuk pengukuran (itu di 4_ukur.py)."""

    def __init__(self, calib, scale=0.5, zmin=80.0):
        self.s = scale
        dmax = calib.f * scale * calib.baseline / zmin
        self.num = int(np.clip(np.ceil(dmax / 16.0) * 16, 64, 256))
        self.sg = cv2.StereoSGBM_create(
            minDisparity=0, numDisparities=self.num, blockSize=5, P1=8 * 25, P2=32 * 25,
            disp12MaxDiff=1, uniquenessRatio=10, speckleWindowSize=100, speckleRange=2,
            preFilterCap=31, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
        self.hi = None                                   # batas atas warna (dihaluskan antar-frame agar tidak berkedip)

    def render(self, rl, rr):
        g = lambda im: cv2.cvtColor(cv2.resize(im, None, fx=self.s, fy=self.s, interpolation=cv2.INTER_AREA),
                                    cv2.COLOR_BGR2GRAY)
        d = self.sg.compute(g(rl), g(rr)).astype(np.float32) / 16.0
        valid = d > 1.0
        if valid.sum() > 200:
            h = float(np.percentile(d[valid], 98))
            self.hi = h if self.hi is None else 0.9 * self.hi + 0.1 * h
        hi = max(self.hi or 16.0, 8.0)
        cm = cv2.applyColorMap((np.clip(d / hi, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
        cm[~valid] = 0
        return cm


class State:
    def __init__(self, rect, grid, disp):
        self.rect, self.grid, self.disp = rect, grid, disp
        self.swap, self.paused = False, False
        self.msg, self.msg_until = "", 0.0

    def flash(self, text, secs=2.5):
        self.msg, self.msg_until = text, time.time() + secs
        print(text)


def compose(L, R, state, disp_img, info, view_w):
    """Gabungkan kiri|kanan (+ peta disparity) menjadi satu gambar tampilan."""
    base = np.hstack([L, R])
    s = min(1.0, view_w / base.shape[1])
    vis = cv2.resize(base, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else base.copy()
    H, W = vis.shape[:2]
    if state.grid:                                      # garis menerus melintasi kiri DAN kanan
        for y in range(15, H, 30):
            cv2.line(vis, (0, y), (W - 1, y), (0, 255, 0), 1)
    cv2.line(vis, (W // 2, 0), (W // 2, H - 1), (0, 0, 255), 2)
    put(vis, "KIRI", (12, 32), 0.9, (0, 255, 255))
    put(vis, "KANAN", (W // 2 + 12, 32), 0.9, (0, 255, 255))
    put(vis, info, (12, H - 14), 0.6)
    if state.msg and time.time() < state.msg_until:
        put(vis, state.msg, (12, 64), 0.7, (0, 200, 255))
    if disp_img is not None:
        hw = W // 2
        hd = max(1, int(round(disp_img.shape[0] * hw / disp_img.shape[1])))
        pane = np.zeros((hd, W, 3), np.uint8)
        pane[:, :hw] = cv2.resize(disp_img, (hw, hd), interpolation=cv2.INTER_NEAREST)
        put(pane, "DISPARITY (kiri sebagai acuan)", (hw + 14, 40), 0.7, (0, 255, 255))
        put(pane, "merah = dekat, biru = jauh, hitam = tak valid", (hw + 14, 74), 0.6)
        put(pane, "pratinjau cepat, bukan untuk pengukuran", (hw + 14, 104), 0.6)
        vis = np.vstack([vis, pane])
    return vis


def save_pair(L, R, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    idx = len(glob.glob(os.path.join(out_dir, "left_*.png")))
    cv2.imwrite(os.path.join(out_dir, "left_%03d.png" % idx), L)
    cv2.imwrite(os.path.join(out_dir, "right_%03d.png" % idx), R)
    return idx


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_source_args(ap)
    ap.add_argument("--calib", default=None, help="file kalibrasi (calib_stereo.npz) untuk mode rectified/disparity")
    ap.add_argument("--view-width", type=int, default=1600, help="lebar jendela tampilan (piksel)")
    ap.add_argument("--out", default="snapshot", help="folder tujuan tombol S")
    ap.add_argument("--no-loop", action="store_true", help="file video: berhenti di akhir (default: mengulang)")
    ap.add_argument("--rect", action="store_true", help="mulai dalam mode rectified")
    ap.add_argument("--grid", action="store_true", help="mulai dengan garis horizontal")
    ap.add_argument("--disp", action="store_true", help="mulai dengan peta disparity")
    ap.add_argument("--frame", type=int, default=0, help="file video: mulai dari frame ke-")
    ap.add_argument("--demo", default=None, help="simpan satu tampilan ke PNG lalu keluar (tanpa jendela)")
    args = ap.parse_args()

    calib = StereoCalib(args.calib) if args.calib else None
    st = State(args.rect, args.grid, args.disp)
    src = StereoSource(args.source, args.left, args.right, args.layout, args.swap,
                       args.width, args.height, args.mjpg)
    if not src.is_cam and args.frame > 0:
        src.seek(args.frame)
    ok, L, R = src.read()
    if not ok:
        raise SystemExit("Tidak bisa membaca frame dari sumber.")
    if calib is not None and calib.size != (L.shape[1], L.shape[0]):
        print("PERINGATAN: ukuran frame %dx%d berbeda dengan kalibrasi %dx%d -> rectified/disparity dinonaktifkan."
              % (L.shape[1], L.shape[0], calib.size[0], calib.size[1]))
        calib = None
    if calib is None and (st.rect or st.disp):
        print("Catatan: mode rectified/disparity butuh --calib yang cocok; dimulai dengan tampilan asli.")
        st.rect = st.disp = False
    dv = DispView(calib) if calib is not None else None

    def build(L, R, fps):
        """Satu gambar tampilan sesuai state saat ini."""
        a, b = (R, L) if st.swap else (L, R)
        ra = rb = None
        if calib is not None and (st.rect or st.disp):
            ra, rb = calib.rectify(a, b)
        shown_l, shown_r = (ra, rb) if st.rect else (a, b)
        disp_img = dv.render(ra, rb) if (st.disp and dv is not None) else None
        info = "%s | %dx%d per kamera | %s%s%s" % (
            "RECTIFIED" if st.rect else "ASLI", a.shape[1], a.shape[0],
            ("%.1f FPS" % fps) if fps else "frame diam",
            " | GRID" if st.grid else "", " | TUKAR" if st.swap else "")
        return compose(shown_l, shown_r, st, disp_img, info, args.view_width), a, b

    if args.demo:
        vis, _, _ = build(L, R, 0)
        os.makedirs(os.path.dirname(os.path.abspath(args.demo)), exist_ok=True)
        cv2.imwrite(args.demo, vis)
        print("Tampilan tersimpan:", args.demo)
        src.release()
        return

    fps, t_prev, n_shown = 0.0, time.time(), 0
    delay = 1 if src.is_cam else max(1, int(1000.0 / src.fps))
    vis = cur_a = cur_b = frozen = None
    dirty = False
    while True:
        if not st.paused:
            if L is None:
                ok, L, R = src.read()
                if not ok:
                    if src.is_cam:
                        print("Kamera berhenti mengirim frame.")
                        break
                    if args.no_loop:
                        break
                    src.seek(0)                              # file video: ulangi dari awal
                    ok, L, R = src.read()
                    if not ok:
                        break
            now = time.time()
            if n_shown > 0 and now > t_prev:                 # FPS tampilan (dihaluskan)
                inst = 1.0 / (now - t_prev)
                fps = inst if fps == 0 else 0.9 * fps + 0.1 * inst
            t_prev = now
            vis, cur_a, cur_b = build(L, R, fps)
            n_shown += 1
            L = R = None                                     # frame berikutnya dibaca di putaran depan
        else:                                                # dijeda: render ulang hanya bila ada perubahan
            if st.msg and time.time() > st.msg_until:
                st.msg, dirty = "", True
            if dirty and frozen is not None:
                vis, cur_a, cur_b = build(frozen[0], frozen[1], 0)
                dirty = False
        cv2.imshow(TITLE, vis)
        k = cv2.waitKey(delay) & 0xFF
        if k in (ord("q"), 27):
            break
        if k == ord("g"):
            st.grid, dirty = not st.grid, True
        elif k == ord("x"):
            st.swap, dirty = not st.swap, True
            st.flash("kiri <-> kanan ditukar: %s" % ("YA" if st.swap else "tidak"))
        elif k == ord("r"):
            if calib is None:
                st.flash("Rectified butuh --calib yang cocok dengan resolusi kamera")
            else:
                st.rect, dirty = not st.rect, True
        elif k == ord("d"):
            if calib is None:
                st.flash("Disparity butuh --calib yang cocok dengan resolusi kamera")
            else:
                st.disp, dirty = not st.disp, True
        elif k == ord("s") and cur_a is not None:
            i = save_pair(cur_a, cur_b, args.out)
            st.flash("tersimpan pasangan #%d di '%s'" % (i, args.out))
            dirty = True
        elif k == 32 and cur_a is not None:
            st.paused = not st.paused
            if st.paused:                                    # bekukan frame (urutan kiri/kanan ASLI, sebelum ditukar)
                frozen = (cur_b, cur_a) if st.swap else (cur_a, cur_b)
                dirty = False
            else:
                frozen = None

    src.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
