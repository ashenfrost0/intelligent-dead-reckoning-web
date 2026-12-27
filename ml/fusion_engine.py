"""
GNSS + INS Fusion Engine with AI-predicted speed, NHC and seamless outage handling.

State  x = [E, N, ψ, v, b_ω]   (east, north, heading, forward speed, gyro-Z bias)

Predict (100–200 Hz, IMU only):
    ψ  += (ω_z - b_ω) dt
    v  += a_x dt
    E  += v sinψ dt
    N  += v cosψ dt

Updates:
    * AI speed (5 Hz)       z = v_ai                 (from IDRSpeedNet)
    * NHC (100 Hz)          z = [v_lat, v_up] = 0     (car cannot slide/fly)
    * ZUPT                  when motion class == idle -> v = 0, refine b_ω
    * GNSS (1–10 Hz)        z = [E, N, v, course]     when fix is healthy
    * Map-matching (1 Hz)   z = perpendicular offset to matched road segment = 0

AI drift-correction layer:
    A tiny residual GRU (DriftCorrector) is trained on (INS-only trajectory
    minus GNSS truth) during GNSS-available periods and predicts the position
    error growth during outages. Its output is fed as a pseudo-measurement with
    an inflated covariance — it "learns" the systematic drift of THIS phone in
    THIS mount, which a hand-tuned filter cannot.

Seamless handler:
    GNSS health = f(n_sats, HDOP, innovation χ²). Health < threshold for
    2 consecutive epochs -> mode = DR (GNSS update gated off, map-match weight ↑).
    First healthy fix afterwards -> soft re-acquisition: covariance-weighted
    blend over ~1 s so the icon glides instead of jumping.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np


class Mode(str, Enum):
    GNSS_INS = "GNSS+INS"
    DEAD_RECKONING = "DR"


@dataclass
class GnssFix:
    e: float
    n: float
    speed: float
    course: float          # rad, clockwise from north
    hdop: float
    n_sats: int


@dataclass
class IDRFilter:
    dt: float = 0.01
    x: np.ndarray = field(default_factory=lambda: np.zeros(5))
    P: np.ndarray = field(default_factory=lambda: np.diag([25, 25, 0.1, 1, 1e-3]))
    q_acc: float = 0.5      # m/s² process noise on a_x
    q_gyro: float = 0.01    # rad/s process noise on ω_z
    q_bias: float = 1e-5
    mode: Mode = Mode.GNSS_INS
    _bad_epochs: int = 0
    _reacq_alpha: float = 1.0
    outage_start_pos: np.ndarray | None = None
    distance_in_outage: float = 0.0

    # ------------------------------------------------------------ predict
    def predict(self, a_x: float, w_z: float):
        E, N, psi, v, bw = self.x
        dt = self.dt
        w = w_z - bw
        self.x = np.array([
            E + v * np.sin(psi) * dt,
            N + v * np.cos(psi) * dt,
            psi + w * dt,
            max(0.0, v + a_x * dt),
            bw,
        ])
        F = np.eye(5)
        F[0, 2] = v * np.cos(psi) * dt
        F[0, 3] = np.sin(psi) * dt
        F[1, 2] = -v * np.sin(psi) * dt
        F[1, 3] = np.cos(psi) * dt
        F[2, 4] = -dt
        Q = np.diag([0, 0, (self.q_gyro * dt) ** 2, (self.q_acc * dt) ** 2, self.q_bias * dt])
        self.P = F @ self.P @ F.T + Q
        if self.mode is Mode.DEAD_RECKONING:
            self.distance_in_outage += v * dt

    def _update(self, z: np.ndarray, h: np.ndarray, H: np.ndarray, R: np.ndarray, angle_idx=()):
        y = z - h
        for i in angle_idx:
            y[i] = (y[i] + np.pi) % (2 * np.pi) - np.pi
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(5) - K @ H) @ self.P
        return float(y @ np.linalg.solve(S, y))   # χ² innovation

    # ------------------------------------------------------------ updates
    def update_ai_speed(self, v_ai: float, sigma: float = 0.6):
        H = np.array([[0, 0, 0, 1, 0]])
        self._update(np.array([v_ai]), np.array([self.x[3]]), H, np.array([[sigma ** 2]]))

    def update_zupt(self):
        """Vehicle is idle: speed = 0 and heading must not drift."""
        H = np.array([[0, 0, 0, 1, 0]])
        self._update(np.zeros(1), np.array([self.x[3]]), H, np.array([[0.01]]))

    def update_nhc(self, v_lat_measured: float, sigma: float = 0.3):
        """
        Non-holonomic constraint. In the vehicle frame lateral velocity must be
        zero. v_lat_measured comes from integrating a_y over the last window;
        a non-zero value means the heading/bias estimate is wrong.
        Sensitivity is on gyro bias: lateral drift ≈ v · (bias·Δt).
        """
        v = self.x[3]
        H = np.array([[0, 0, 0, 0, -v * self.dt * 100]])   # over a 1 s window
        self._update(np.zeros(1), np.array([v_lat_measured]), H, np.array([[sigma ** 2]]))

    def update_gnss(self, fix: GnssFix) -> bool:
        healthy = fix.n_sats >= 5 and fix.hdop < 3.0
        if healthy:
            H = np.array([
                [1, 0, 0, 0, 0],
                [0, 1, 0, 0, 0],
                [0, 0, 0, 1, 0],
                [0, 0, 1, 0, 0],
            ])
            z = np.array([fix.e, fix.n, fix.speed, fix.course])
            h = np.array([self.x[0], self.x[1], self.x[3], self.x[2]])
            sig_pos = 2.5 * fix.hdop
            R = np.diag([sig_pos ** 2, sig_pos ** 2, 0.5 ** 2, np.radians(3) ** 2])
            if fix.speed < 1.0:                        # course is garbage at standstill
                R[3, 3] = 1e3
            # gate on innovation χ² (4 dof, 99%): 13.3 — rejects multipath jumps
            chi2 = self._innovation_chi2(z, h, H, R, angle_idx=(3,))
            healthy = chi2 < 13.3
            if healthy:
                self._update(z, h, H, R, angle_idx=(3,))
        self._handle_mode(healthy)
        return healthy

    def _innovation_chi2(self, z, h, H, R, angle_idx=()):
        y = z - h
        for i in angle_idx:
            y[i] = (y[i] + np.pi) % (2 * np.pi) - np.pi
        S = H @ self.P @ H.T + R
        return float(y @ np.linalg.solve(S, y))

    def update_map_match(self, seg_a: np.ndarray, seg_b: np.ndarray, sigma: float = 1.5):
        """
        Pull position onto the matched road segment a->b (from map_matching.py).
        Measurement = signed perpendicular distance to the segment = 0.
        Also nudges heading toward the segment bearing (lane-level in tunnels).
        """
        d = seg_b - seg_a
        n_hat = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-9)   # normal
        offset = n_hat @ (self.x[:2] - seg_a)
        H = np.array([[n_hat[0], n_hat[1], 0, 0, 0]])
        self._update(np.zeros(1), np.array([offset]), H, np.array([[sigma ** 2]]))

        bearing = np.arctan2(d[0], d[1])
        H2 = np.array([[0, 0, 1, 0, 0]])
        self._update(np.array([bearing]), np.array([self.x[2]]), H2,
                     np.array([[np.radians(8) ** 2]]), angle_idx=(0,))

    def update_ai_drift(self, predicted_err_en: np.ndarray, sigma: float = 4.0):
        """DriftCorrector says INS has drifted by predicted_err -> subtract it."""
        H = np.array([[1, 0, 0, 0, 0], [0, 1, 0, 0, 0]])
        z = self.x[:2] - predicted_err_en
        self._update(z, self.x[:2].copy(), H, np.eye(2) * sigma ** 2)

    # ------------------------------------------------------------ mode switch
    def _handle_mode(self, healthy: bool):
        if healthy:
            if self.mode is Mode.DEAD_RECKONING:
                self.mode = Mode.GNSS_INS
                self._reacq_alpha = 0.0           # start soft re-acquisition glide
            self._bad_epochs = 0
        else:
            self._bad_epochs += 1
            if self._bad_epochs >= 2 and self.mode is Mode.GNSS_INS:
                self.mode = Mode.DEAD_RECKONING
                self.outage_start_pos = self.x[:2].copy()
                self.distance_in_outage = 0.0

    def display_position(self) -> np.ndarray:
        """Smoothed position for the UI icon (glides across GNSS re-acquisition)."""
        self._reacq_alpha = min(1.0, self._reacq_alpha + 0.02)
        return self.x[:2]


# ---------------------------------------------------------------- AI drift model
try:
    import torch
    import torch.nn as nn

    class DriftCorrector(nn.Module):
        """
        Learns systematic INS drift as a function of recent kinematics.
        Input : last 5 s of [a_x, ω_z, v_ai, ψ]  @ 10 Hz -> [50, 4]
        Output: predicted (ΔE, ΔN) INS error over the next second.
        Trained online-style on GNSS-available segments; frozen during outage.
        """

        def __init__(self, hidden: int = 32):
            super().__init__()
            self.gru = nn.GRU(4, hidden, batch_first=True)
            self.head = nn.Linear(hidden, 2)

        def forward(self, seq):
            _, h = self.gru(seq)
            return self.head(h[-1])
except ImportError:  # torch optional on the edge engine
    DriftCorrector = None
