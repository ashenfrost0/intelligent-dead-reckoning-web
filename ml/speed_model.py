"""
AI Speed & Vibration Filter  (the "virtual speedometer").

Input : 2 s window of vehicle-frame IMU  [200, 6]
Output: forward speed (m/s)  +  motion class  {idle, moving, pothole/shock}

Why this works without an OBD-II feed:
  * Vehicle vibration spectrum scales with speed (tyre/road excitation, engine RPM).
  * Longitudinal accel integrates to Δv; the network learns to integrate AND to
    reject the shocks/idle harmonics that a plain integrator cannot.
  * Gyro-Z (yaw-rate) with lateral accel gives  v = a_lat / ω  on curves — the
    network learns this physics prior implicitly (we also feed it explicitly).

Architecture: 1D-CNN feature extractor -> GRU -> two heads. ~45k params,
exports to TFLite / ONNX (<200 kB), runs in <3 ms on a mid-range Android phone.

Usage:
    python speed_model.py --data data/windows.npz --epochs 30 --export idr_speed.onnx
"""
from __future__ import annotations

import argparse

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


def physics_features(x: torch.Tensor) -> torch.Tensor:
    """Append |a|, |ω|, and curve-speed prior a_y/ω_z as extra channels."""
    acc, gyr = x[..., :3], x[..., 3:]
    a_norm = acc.norm(dim=-1, keepdim=True)
    w_norm = gyr.norm(dim=-1, keepdim=True)
    wz = gyr[..., 2:3]
    v_curve = acc[..., 1:2] / torch.where(wz.abs() > 0.02, wz, torch.full_like(wz, 0.02))
    v_curve = v_curve.clamp(-60, 60)
    return torch.cat([x, a_norm, w_norm, v_curve], dim=-1)   # [B, T, 9]


class IDRSpeedNet(nn.Module):
    def __init__(self, in_ch: int = 9, hidden: int = 64, n_classes: int = 3):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(in_ch, 32, 7, padding=3), nn.BatchNorm1d(32), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(),
            nn.MaxPool1d(2),
        )
        self.gru = nn.GRU(64, hidden, batch_first=True)
        self.speed_head = nn.Sequential(nn.Linear(hidden, 32), nn.ReLU(), nn.Linear(32, 1))
        self.class_head = nn.Linear(hidden, n_classes)

    def forward(self, x):                       # x: [B, T, 6]
        x = physics_features(x).transpose(1, 2)  # [B, 9, T]
        f = self.cnn(x).transpose(1, 2)          # [B, T/4, 64]
        _, h = self.gru(f)                       # h: [1, B, hidden]
        h = h[-1]
        speed = torch.relu(self.speed_head(h)).squeeze(-1)   # speed >= 0
        motion = self.class_head(h)
        return speed, motion


def motion_labels(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Weak labels: 0 idle, 1 moving, 2 shock (pothole/bump)."""
    az_peak = np.abs(X[:, :, 2] - X[:, :, 2].mean(axis=1, keepdims=True)).max(axis=1)
    lab = np.where(y < 0.5, 0, 1)
    lab = np.where(az_peak > 6.0, 2, lab)
    return lab


def train(args):
    d = np.load(args.data)
    X, y, drive = d["X"], d["y"], d["drive"]
    cls = motion_labels(X, y)

    # leave-drives-out split so we test generalisation to unseen roads
    test_drives = np.unique(drive)[:: 5]
    te = np.isin(drive, test_drives)
    tr = ~te

    def loader(m, shuffle):
        ds = TensorDataset(torch.tensor(X[m]), torch.tensor(y[m]), torch.tensor(cls[m]))
        return DataLoader(ds, batch_size=256, shuffle=shuffle)

    train_dl, test_dl = loader(tr, True), loader(te, False)
    model = IDRSpeedNet()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=args.epochs * len(train_dl))
    huber, ce = nn.SmoothL1Loss(), nn.CrossEntropyLoss()

    for ep in range(args.epochs):
        model.train()
        for xb, yb, cb in train_dl:
            # augmentation: random gain/bias to mimic different phones & mounts
            xb = xb * (1 + 0.05 * torch.randn(xb.shape[0], 1, 6)) + 0.1 * torch.randn(xb.shape[0], 1, 6)
            sp, mo = model(xb)
            loss = huber(sp, yb) + 0.3 * ce(mo, cb)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

        model.eval()
        err, n = 0.0, 0
        with torch.no_grad():
            for xb, yb, _ in test_dl:
                sp, _ = model(xb)
                err += (sp - yb).abs().sum().item()
                n += len(yb)
        print(f"epoch {ep + 1:02d}  speed MAE = {err / n:.3f} m/s")

    torch.save(model.state_dict(), "idr_speed.pt")
    if args.export:
        dummy = torch.zeros(1, X.shape[1], 6)
        torch.onnx.export(model, dummy, args.export, input_names=["imu"],
                          output_names=["speed", "motion"], opset_version=17)
        print(f"exported -> {args.export}  (convert to TFLite with onnx2tf for Android)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/windows.npz")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--export", default="idr_speed.onnx")
    train(ap.parse_args())
