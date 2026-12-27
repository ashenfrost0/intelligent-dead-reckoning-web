"""
Step 1 — IO-VNBD preprocessing.

IO-VNBD (https://github.com/onyekpeu/IO-VNBD) provides per-drive CSVs containing
smartphone/vehicle IMU (accelerometer, gyroscope), wheel-odometer speed and GNSS
ground truth. This script:

  1. Loads every drive CSV.
  2. Resamples IMU to a fixed 100 Hz grid (IO-VNBD is ~100 Hz but jittery).
  3. Applies the vehicle-frame alignment (see calibration.py).
  4. Builds sliding windows (W=200 samples = 2 s) of [ax, ay, az, gx, gy, gz]
     and labels them with the mean ground-truth forward speed in that window.
  5. Saves tensors as .npz for speed_model.py.

Usage:
    python preprocess_iovnbd.py --root ./IO-VNBD --out ./data/windows.npz
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

from calibration import VehicleFrameAligner

IMU_COLS = ["ax", "ay", "az", "gx", "gy", "gz"]
WINDOW = 200      # 2 s @ 100 Hz
STRIDE = 20       # 0.2 s hop -> ~5 Hz training labels
FS = 100.0


def load_drive(path: str) -> pd.DataFrame:
    """Normalise IO-VNBD column names into ax..gz, speed, lat, lon, t."""
    df = pd.read_csv(path)
    rename = {
        "Acc_X": "ax", "Acc_Y": "ay", "Acc_Z": "az",
        "Gyro_X": "gx", "Gyro_Y": "gy", "Gyro_Z": "gz",
        "Vf": "speed", "Latitude": "lat", "Longitude": "lon", "Time": "t",
    }
    df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})
    needed = IMU_COLS + ["speed", "t"]
    df = df.dropna(subset=[c for c in needed if c in df.columns])
    return df


def resample(df: pd.DataFrame) -> pd.DataFrame:
    t = df["t"].to_numpy()
    t = t - t[0]
    grid = np.arange(0, t[-1], 1.0 / FS)
    out = {"t": grid}
    for c in IMU_COLS + ["speed"]:
        out[c] = np.interp(grid, t, df[c].to_numpy())
    return pd.DataFrame(out)


def make_windows(df: pd.DataFrame):
    aligner = VehicleFrameAligner()
    imu = df[IMU_COLS].to_numpy(dtype=np.float32)
    imu = aligner.fit_transform(imu)               # rotate into vehicle frame
    speed = df["speed"].to_numpy(dtype=np.float32)

    X, y = [], []
    for s in range(0, len(imu) - WINDOW, STRIDE):
        X.append(imu[s:s + WINDOW])
        y.append(speed[s:s + WINDOW].mean())
    return np.stack(X), np.array(y, dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="data/windows.npz")
    args = ap.parse_args()

    Xs, ys, drive_ids = [], [], []
    files = sorted(glob.glob(os.path.join(args.root, "**", "*.csv"), recursive=True))
    for i, f in enumerate(files):
        try:
            df = resample(load_drive(f))
            X, y = make_windows(df)
        except Exception as e:  # noqa: BLE001 - dataset CSVs are heterogeneous
            print(f"skip {f}: {e}")
            continue
        Xs.append(X)
        ys.append(y)
        drive_ids.append(np.full(len(y), i))
        print(f"{os.path.basename(f)}: {len(y)} windows")

    X = np.concatenate(Xs)
    y = np.concatenate(ys)
    d = np.concatenate(drive_ids)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez_compressed(args.out, X=X, y=y, drive=d)
    print(f"saved {X.shape} windows -> {args.out}")


if __name__ == "__main__":
    main()
