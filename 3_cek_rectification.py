#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LANGKAH 3 - Bukti rectification: titik yang sama harus berada pada BARIS yang sama di gambar kiri & kanan.

Dari video (frame ke-N):
    python 3_cek_rectification.py --source video_uji.mp4 --frame 60
Dari dua gambar:
    python 3_cek_rectification.py --left-img kiri.png --right-img kanan.png

Keluaran di folder hasil/:
    rectify_sebelum_sesudah.png  : atas = SEBELUM, bawah = SESUDAH rectification, dengan garis horizontal hijau
    rectify_titik_pasangan.png   : pasangan titik yang sama (Shi-Tomasi + Lucas-Kanade); garis penghubung harus HORIZONTAL
    rectify_statistik.txt        : selisih baris (|y_kiri - y_kanan|) sebelum vs sesudah, dalam piksel
Opsi --interactive : gerakkan mouse di atas gambar, garis horizontal mengikuti -> periksa titik yang sama.
"""
import argparse
import os

import cv2
import numpy as np

from common import StereoCalib, StereoSource, add_source_args


def get_pair(args):
    if args.left_img and args.right_img:
        L, R = cv2.imread(args.left_img), cv2.imread(args.right_img)
        if L is None or R is None:
            raise SystemExit("Gambar tidak bisa dibaca.")
        return L, R
    src = StereoSource(args.source, args.left, args.right, args.layout, args.swap,
                       args.width, args.height, args.mjpg)
    if not src.is_cam and args.frame > 0:
        src.seek(args.frame)
    ok = False
    for _ in range(10 if src.is_cam else 1):  # kamera: buang beberapa frame awal (auto-exposure)
        ok, L, R = src.read()
    src.release()
    if not ok:
        raise SystemExit("Gagal membaca frame.")
    return L, R


def hlines(img, step=40, color=(0, 255, 0)):
    out = img.copy()
    for y in range(step // 2, out.shape[0], step):
        cv2.line(out, (0, y), (out.shape[1] - 1, y), color, 1)
    return out


def fit_width(img, w=1600):
    s = min(1.0, w / img.shape[1])
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img


def match_points(gl, gr):
    """Pasangan titik yang sama (presisi sub-piksel): sudut Shi-Tomasi di gambar kiri dilacak ke gambar
    kanan dengan Lucas-Kanade. Pasangan dipercaya bila (a) pelacakan balik kembali ke titik awal dan
    (b) dua ukuran jendela pelacakan menghasilkan titik yang sama."""
    p0 = cv2.goodFeaturesToTrack(gl, maxCorners=3000, qualityLevel=0.01, minDistance=8, blockSize=7)
    if p0 is None or len(p0) < 20:
        return np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32)
    p0 = np.asarray(p0, np.float32).reshape(-1, 1, 2)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 30, 0.01)

    def track(win):
        kw = dict(winSize=(win, win), maxLevel=4, criteria=crit)
        q, s1, _ = cv2.calcOpticalFlowPyrLK(gl, gr, p0, None, **kw)
        back, s2, _ = cv2.calcOpticalFlowPyrLK(gr, gl, q, None, **kw)
        fb = np.linalg.norm((back - p0).reshape(-1, 2), axis=1)
        return q.reshape(-1, 2), (s1.ravel() == 1) & (s2.ravel() == 1) & (fb < 0.15)

    qa, oka = track(15)
    qb, okb = track(31)
    good = oka & okb & (np.linalg.norm(qa - qb, axis=1) < 0.3)
    return p0.reshape(-1, 2)[good].astype(np.float32), ((qa + qb) / 2)[good].astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_source_args(ap)
    ap.add_argument("--calib", default="calib_stereo.npz")
    ap.add_argument("--frame", type=int, default=0, help="nomor frame (untuk file video)")
    ap.add_argument("--left-img", default=None)
    ap.add_argument("--right-img", default=None)
    ap.add_argument("--out", default="hasil")
    ap.add_argument("--interactive", action="store_true")
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    calib = StereoCalib(args.calib)
    L, R = get_pair(args)
    calib.check(L)
    rl, rr = calib.rectify(L, R)

    # 1) gambar sebelum / sesudah dengan garis horizontal
    before = hlines(np.hstack([L, R]))
    after = hlines(np.hstack([rl, rr]))
    for img, txt in ((before, "SEBELUM rectification"), (after, "SESUDAH rectification")):
        cv2.putText(img, txt, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 255), 3)
    cv2.imwrite(os.path.join(args.out, "rectify_sebelum_sesudah.png"), fit_width(np.vstack([before, after])))

    # 2) pasangan titik yang sama -> bandingkan baris sebelum & sesudah
    lines = []
    gl = cv2.cvtColor(L, cv2.COLOR_BGR2GRAY)
    gr = cv2.cvtColor(R, cv2.COLOR_BGR2GRAY)
    pl, pr = match_points(gl, gr)
    if len(pl) < 8:
        lines.append("Pasangan titik yang valid terlalu sedikit (%d); adegan kurang bertekstur." % len(pl))
        pl = pr = np.zeros((0, 2), np.float32)

    if len(pl):
        # titik yang SAMA dipetakan ke koordinat rectified
        ul = cv2.undistortPoints(pl.reshape(-1, 1, 2), calib.K1, calib.D1, R=calib.R1, P=calib.P1).reshape(-1, 2)
        ur = cv2.undistortPoints(pr.reshape(-1, 1, 2), calib.K2, calib.D2, R=calib.R2, P=calib.P2).reshape(-1, 2)
        # disparitas hanya bermakna setelah rectification: buang pasangan yang tidak masuk akal
        d_rec = ul[:, 0] - ur[:, 0]
        keep = (d_rec > 0.5) & (d_rec < 0.25 * L.shape[1])
        pl, pr, ul, ur = pl[keep], pr[keep], ul[keep], ur[keep]
    if len(pl) >= 8:
        dy_raw = np.abs(pl[:, 1] - pr[:, 1])
        dy_rec = np.abs(ul[:, 1] - ur[:, 1])
        lines.append("Jumlah pasangan titik yang sama (lolos pemeriksaan maju-mundur): %d" % len(pl))
        lines.append("                         sebelum rect.   sesudah rect.")
        lines.append("rata-rata |y_kiri-y_kanan|   %8.3f px    %8.3f px" % (dy_raw.mean(), dy_rec.mean()))
        lines.append("median    |y_kiri-y_kanan|   %8.3f px    %8.3f px" % (np.median(dy_raw), np.median(dy_rec)))
        lines.append("persentil 95                 %8.3f px    %8.3f px" % (np.percentile(dy_raw, 95), np.percentile(dy_rec, 95)))
        lines.append("pasangan dengan selisih <= 1 px %6.1f %%      %6.1f %%" %
                     (100.0 * np.mean(dy_raw <= 1), 100.0 * np.mean(dy_rec <= 1)))
        # gambar garis penghubung pada gambar rectified
        W = rl.shape[1]
        canvas = np.hstack([rl, rr])
        rng = np.random.default_rng(0)
        pick = rng.choice(len(ul), size=min(40, len(ul)), replace=False)
        for i in pick:
            col = tuple(int(c) for c in rng.integers(60, 255, 3))
            p1 = (int(round(ul[i, 0])), int(round(ul[i, 1])))
            p2 = (int(round(ur[i, 0])) + W, int(round(ur[i, 1])))
            cv2.circle(canvas, p1, 6, col, 2)
            cv2.circle(canvas, p2, 6, col, 2)
            cv2.line(canvas, p1, p2, col, 1)
        cv2.imwrite(os.path.join(args.out, "rectify_titik_pasangan.png"), fit_width(canvas))
    elif not lines:
        lines.append("Pasangan titik valid setelah penyaringan disparitas terlalu sedikit.")

    text = "\n".join(lines)
    print(text)
    with open(os.path.join(args.out, "rectify_statistik.txt"), "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    print("Gambar tersimpan di folder '%s'." % args.out)

    # 3) interaktif
    if args.interactive and not args.no_show:
        base = np.hstack([rl, rr])
        s = min(1.0, 1500.0 / base.shape[1])
        disp = cv2.resize(base, None, fx=s, fy=s)
        win = "Rectified: gerakkan mouse (Q = keluar)"

        def on_mouse(ev, x, y, flags, param):
            v = disp.copy()
            cv2.line(v, (0, y), (v.shape[1] - 1, y), (0, 255, 0), 1)
            cv2.imshow(win, v)

        cv2.namedWindow(win)
        cv2.setMouseCallback(win, on_mouse)
        cv2.imshow(win, disp)
        while cv2.waitKey(30) & 0xFF not in (ord("q"), 27):
            pass
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
