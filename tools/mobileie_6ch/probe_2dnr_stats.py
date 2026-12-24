#!/usr/bin/env python3
"""Measure real on-chip ISX031 2DNR spatial noise correlation & dark-edge attenuation."""
import glob
import os
import cv2
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))


def measure_lijing():
    droot = os.path.join(ROOT, "datasets/lijing_0lc009b2_pairs_20261214/train")
    gts = sorted(glob.glob(os.path.join(droot, "gt", "*.png")))
    corrs_y, corrs_cb, corrs_cr, edge_ratios, blotch_stds = [], [], [], [], []
    for gp in gts:
        k = os.path.splitext(os.path.basename(gp))[0]
        if k.startswith("pos09"):
            continue
        f0 = cv2.imread(os.path.join(droot, "dark_1f", f"{k}_f00.png"))[:, :, ::-1].astype(np.float32)
        f64 = cv2.imread(os.path.join(droot, "dark_mfnr", f"{k}_64f.png"))[:, :, ::-1].astype(np.float32)
        gt = cv2.imread(gp)[:, :, ::-1].astype(np.float32)
        res = f0 - f64
        ry = 0.299 * res[:, :, 0] + 0.587 * res[:, :, 1] + 0.114 * res[:, :, 2]
        rcb = -0.168736 * res[:, :, 0] - 0.331264 * res[:, :, 1] + 0.5 * res[:, :, 2]
        rcr = 0.5 * res[:, :, 0] - 0.418688 * res[:, :, 1] - 0.081312 * res[:, :, 2]
        yd = 0.299 * f64[:, :, 0] + 0.587 * f64[:, :, 1] + 0.114 * f64[:, :, 2]
        m = (yd > 4.0) & (yd < 32.0)
        if m.sum() < 1000:
            continue

        def lag_corr(a, dx, dy):
            u = a[: a.shape[0] - dy, : a.shape[1] - dx]
            v = a[dy:, dx:]
            mm = m[: a.shape[0] - dy, : a.shape[1] - dx] & m[dy:, dx:]
            u, v = u[mm] - u[mm].mean(), v[mm] - v[mm].mean()
            return float((u * v).mean() / (u.std() * v.std() + 1e-8))

        corrs_y.append([lag_corr(ry, 1, 0), lag_corr(ry, 2, 0), lag_corr(ry, 4, 0), lag_corr(ry, 8, 0), lag_corr(ry, 0, 1), lag_corr(ry, 0, 2)])
        corrs_cb.append([lag_corr(rcb, 1, 0), lag_corr(rcb, 2, 0), lag_corr(rcb, 4, 0), lag_corr(rcb, 8, 0), lag_corr(rcb, 0, 1), lag_corr(rcb, 0, 2)])
        corrs_cr.append([lag_corr(rcr, 1, 0), lag_corr(rcr, 2, 0), lag_corr(rcr, 4, 0), lag_corr(rcr, 8, 0), lag_corr(rcr, 0, 1), lag_corr(rcr, 0, 2)])

        # Measure 5x5 & 11x11 low-pass noise clump std relative to pixel noise std
        ry_5 = cv2.GaussianBlur(ry, (5, 5), 1.2)
        ry_11 = cv2.GaussianBlur(ry, (11, 11), 2.5)
        blotch_stds.append([float(ry[m].std()), float(ry_5[m].std()), float(ry_11[m].std())])

        yg = 0.299 * gt[:, :, 0] + 0.587 * gt[:, :, 1] + 0.114 * gt[:, :, 2]
        hp_d = np.abs(yd - cv2.GaussianBlur(yd, (5, 5), 1.2))
        hp_g = np.abs(yg - cv2.GaussianBlur(yg, (5, 5), 1.2))
        tex = (yd > 8.0) & (yd < 32.0) & (hp_g > 3.0) & (hp_g < 18.0)
        if tex.sum() > 200:
            gain_est = yg[tex].mean() / (yd[tex].mean() + 1e-6)
            edge_ratios.append(float((hp_d[tex].mean() * gain_est) / (hp_g[tex].mean() + 1e-6)))

    print("=== Lijing 0LC009B2 (ISX031 YUYV 960x540) Measured 2DNR Profile ===")
    print("Y  lag corr [dx1, dx2, dx4, dx8, dy1, dy2]:", np.mean(corrs_y, axis=0).round(3).tolist())
    print("Cb lag corr [dx1, dx2, dx4, dx8, dy1, dy2]:", np.mean(corrs_cb, axis=0).round(3).tolist())
    print("Cr lag corr [dx1, dx2, dx4, dx8, dy1, dy2]:", np.mean(corrs_cr, axis=0).round(3).tolist())
    print("Y noise std [raw_1px, blur5x5_clump, blur11x11_clump]:", np.mean(blotch_stds, axis=0).round(3).tolist())
    print("Dark faint-edge survival ratio after ISP 2DNR:", round(float(np.mean(edge_ratios)), 3))


if __name__ == "__main__":
    measure_lijing()
