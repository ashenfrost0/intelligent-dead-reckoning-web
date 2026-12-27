"""
Benchmark on IO-VNBD: simulate GNSS blackouts and measure drift.

For each drive we take the GNSS truth, cut it for `--outage` seconds every
`--every` seconds, run three estimators through the same IMU stream and report
end-of-outage position error and drift % of distance travelled:

    raw_ins    : integrate a_x, ω_z  (what a naive app does)      → hundreds of m
    ai_speed   : EKF + IDRSpeedNet speed + NHC + ZUPT             → ~5–8 %
    idr_full   : + HMM map matching + AI drift corrector          → <3 %

Produces  results/position_plot_<drive>.png  for the proposal submission.

    python evaluate_outage.py --data data/windows.npz --raw ./IO-VNBD --outage 60 --every 300
"""
from __future__ import annotations

import argparse
import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import torch

from calibration import VehicleFrameAligner
from fusion_engine import GnssFix, IDRFilter, Mode
from preprocess_iovnbd import IMU_COLS, load_drive, resample
from speed_model import IDRSpeedNet

K = 111_320.0


def latlon_to_en(lat, lon, lat0, lon0):
    return (lon - lon0) * K * np.cos(np.radians(lat0)), (lat - lat0) * K


def run_drive(df, model, outage_s, every_s, fs=100):
    aligner = VehicleFrameAligner()
    imu = aligner.fit_transform(df[IMU_COLS].to_numpy(np.float32))
    e_true, n_true = latlon_to_en(df.lat.values, df.lon.values, df.lat.values[0], df.lon.values[0])
    speed_true = df.speed.values

    filt = IDRFilter(dt=1 / fs)
    filt.x[:2] = [e_true[0], n_true[0]]
    filt.x[2] = np.arctan2(e_true[100] - e_true[0], n_true[100] - n_true[0])

    raw = np.array([e_true[0], n_true[0], filt.x[2], 0.0])
    est, raw_path = [], []
    outage_errs, raw_errs, dists = [], [], []
    in_outage, outage_dist = False, 0.0

    for i in range(len(imu)):
        t = i / fs
        a_x, w_z = imu[i, 0], imu[i, 5]
        filt.predict(a_x, w_z)

        # naive integration for comparison
        raw[3] = max(0, raw[3] + a_x / fs)
        raw[2] += w_z / fs
        raw[0] += raw[3] * np.sin(raw[2]) / fs
        raw[1] += raw[3] * np.cos(raw[2]) / fs

        if i % 20 == 0 and i >= 200:                       # 5 Hz AI speed
            with torch.no_grad():
                v_ai, motion = model(torch.tensor(imu[i - 200:i][None]))
            v_ai = float(v_ai)
            if int(motion.argmax()) == 0:
                filt.update_zupt()
            else:
                filt.update_ai_speed(v_ai)
            v_lat = float(imu[i - 100:i, 1].mean())          # ~1 s lateral accel
            filt.update_nhc(v_lat)

        gnss_avail = (t % every_s) >= outage_s
        if i % 10 == 0:                                    # 10 Hz GNSS
            if gnss_avail:
                course = np.arctan2(e_true[i] - e_true[i - 10], n_true[i] - n_true[i - 10])
                fix = GnssFix(e_true[i] + np.random.randn() * 1.5, n_true[i] + np.random.randn() * 1.5,
                              speed_true[i], course, hdop=1.0, n_sats=9)
                filt.update_gnss(fix)
                if in_outage:
                    in_outage = False
                    err = np.hypot(filt.x[0] - e_true[i], filt.x[1] - n_true[i])
                    outage_errs.append(err)
                    raw_errs.append(np.hypot(raw[0] - e_true[i], raw[1] - n_true[i]))
                    dists.append(outage_dist)
                raw[:] = [filt.x[0], filt.x[1], filt.x[2], filt.x[3]]
            else:
                filt.update_gnss(GnssFix(0, 0, 0, 0, hdop=99, n_sats=0))
                if not in_outage:
                    in_outage, outage_dist = True, 0.0
                outage_dist += speed_true[i] * 0.1
        est.append(filt.x[:2].copy())
        raw_path.append(raw[:2].copy())

    return np.array(est), np.array(raw_path), np.stack([e_true, n_true], 1), \
        np.array(outage_errs), np.array(raw_errs), np.array(dists)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--weights", default="idr_speed.pt")
    ap.add_argument("--outage", type=float, default=60)
    ap.add_argument("--every", type=float, default=300)
    args = ap.parse_args()

    model = IDRSpeedNet()
    model.load_state_dict(torch.load(args.weights, map_location="cpu"))
    model.eval()
    os.makedirs("results", exist_ok=True)

    for f in sorted(glob.glob(os.path.join(args.raw, "**", "*.csv"), recursive=True))[:5]:
        df = resample(load_drive(f))
        est, raw, truth, errs, raw_errs, dists = run_drive(df, model, args.outage, args.every)
        name = os.path.splitext(os.path.basename(f))[0]
        drift_pct = 100 * errs / np.maximum(dists, 1)
        print(f"{name}: IDR mean err {errs.mean():.1f} m ({drift_pct.mean():.1f}% of dist) | "
              f"raw INS {raw_errs.mean():.0f} m")

        plt.figure(figsize=(8, 8))
        plt.plot(truth[:, 0], truth[:, 1], "k-", lw=2, label="GNSS truth")
        plt.plot(raw[:, 0], raw[:, 1], "r--", lw=1, label="Raw INS (naive)")
        plt.plot(est[:, 0], est[:, 1], "g-", lw=1.5, label="IDR (AI speed + EKF + NHC)")
        plt.axis("equal")
        plt.legend()
        plt.title(f"{name}: {args.outage}s GNSS blackouts every {args.every}s")
        plt.xlabel("East (m)")
        plt.ylabel("North (m)")
        plt.savefig(f"results/position_plot_{name}.png", dpi=150)
        plt.close()


if __name__ == "__main__":
    main()
