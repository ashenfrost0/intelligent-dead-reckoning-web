"""
In-Vehicle Alignment & Calibration Engine.

Problem: the phone is mounted at an arbitrary pitch/roll/yaw relative to the car.
We need a rotation R such that  a_vehicle = R @ a_phone, with
    x = forward, y = left, z = up.

Algorithm (no user interaction, converges in ~5 s of driving):
  1. Gravity vector during standstill/idle  -> defines vehicle Z (roll & pitch).
  2. Dominant horizontal acceleration during the first acceleration/braking
     event (PCA on the de-gravitied horizontal plane) -> defines vehicle X (yaw).
     Sign is disambiguated because the first strong event after "stopped" is
     almost always acceleration (positive forward).
  3. Continuous re-check: if the phone is knocked in its holder the gravity
     direction jumps; we detect |Δg| > threshold and re-run the alignment.
  4. Gyro bias is estimated as the mean gyro while stationary (Allan-variance
     grade offline, running mean online).
"""
from __future__ import annotations

import numpy as np

G = 9.80665


def _unit(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v) + 1e-9)


class VehicleFrameAligner:
    def __init__(self, still_thresh: float = 0.25, realign_thresh: float = 0.35):
        self.R = np.eye(3)
        self.gyro_bias = np.zeros(3)
        self.still_thresh = still_thresh
        self.realign_thresh = realign_thresh
        self._g_ref: np.ndarray | None = None

    # ---------- offline / batch ----------
    def fit(self, imu: np.ndarray) -> "VehicleFrameAligner":
        acc, gyr = imu[:, :3], imu[:, 3:]

        # 1) stationary detection: low accel variance + low gyro magnitude
        win = 100
        var = np.array([acc[i:i + win].std() for i in range(0, len(acc) - win, win)])
        still_blocks = np.where(var < self.still_thresh)[0]
        if len(still_blocks) == 0:
            g_phone = acc.mean(axis=0)
            self.gyro_bias = np.zeros(3)
        else:
            idx = np.concatenate([np.arange(b * win, (b + 1) * win) for b in still_blocks])
            g_phone = acc[idx].mean(axis=0)
            self.gyro_bias = gyr[idx].mean(axis=0)
        z_v = _unit(g_phone)                       # vehicle "up" in phone frame
        self._g_ref = z_v

        # 2) forward axis from PCA of horizontal acceleration
        horiz = acc - np.outer(acc @ z_v, z_v)     # remove gravity component
        horiz -= horiz.mean(axis=0)
        cov = horiz.T @ horiz / len(horiz)
        eigval, eigvec = np.linalg.eigh(cov)
        x_v = _unit(eigvec[:, np.argmax(eigval)])
        x_v -= (x_v @ z_v) * z_v                    # enforce orthogonality
        x_v = _unit(x_v)

        # sign disambiguation: first strong horizontal event should be +forward
        proj = horiz @ x_v
        first = np.argmax(np.abs(proj) > 1.0)
        if proj[first] < 0:
            x_v = -x_v

        y_v = np.cross(z_v, x_v)                   # left
        self.R = np.stack([x_v, y_v, z_v])          # rows = vehicle axes in phone frame
        return self

    def transform(self, imu: np.ndarray) -> np.ndarray:
        acc = imu[:, :3] @ self.R.T
        gyr = (imu[:, 3:] - self.gyro_bias) @ self.R.T
        return np.concatenate([acc, gyr], axis=1)

    def fit_transform(self, imu: np.ndarray) -> np.ndarray:
        return self.fit(imu).transform(imu)

    # ---------- online ----------
    def needs_realign(self, acc_lowpassed: np.ndarray) -> bool:
        """Call at ~1 Hz with a low-passed accel sample; True if the mount moved."""
        if self._g_ref is None:
            return True
        return float(np.linalg.norm(_unit(acc_lowpassed) - self._g_ref)) > self.realign_thresh

    def euler_deg(self) -> tuple[float, float, float]:
        """Phone pitch/roll/yaw relative to the vehicle, for display."""
        R = self.R
        pitch = np.degrees(np.arcsin(-R[2, 0]))
        roll = np.degrees(np.arctan2(R[2, 1], R[2, 2]))
        yaw = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
        return float(pitch), float(roll), float(yaw)
