// In-browser port of ml/fusion_engine.py + a synthetic drive so the
// pipeline can be demonstrated end-to-end without a phone.

export type Vec2 = [number, number];

export interface RoadSegment {
  a: Vec2;
  b: Vec2;
  tunnel: boolean;
}

// A real-life style route: approach road → 1 km tunnel with a gentle S-curve
// (like the Pragati Maidan tunnel in Delhi) → exit road with a right turn.
export function buildRoute(): RoadSegment[] {
  const pts: { p: Vec2; tunnel: boolean }[] = [];
  let x = 0;
  let y = 0;
  const push = (dx: number, dy: number, tunnel: boolean) => {
    const a: Vec2 = [x, y];
    x += dx;
    y += dy;
    pts.push({ p: a, tunnel });
  };
  for (let i = 0; i < 8; i++) push(50, 0, false); // 400 m approach (bias converges here)
  for (let i = 0; i < 10; i++) push(50, 8, true); // tunnel curve left
  for (let i = 0; i < 10; i++) push(50, -8, true); // tunnel curve right
  for (let i = 0; i < 4; i++) push(50, 0, false); // exit straight
  for (let i = 0; i < 4; i++) push(35, 35, false); // right-hand turn
  for (let i = 0; i < 4; i++) push(0, 50, false);
  pts.push({ p: [x, y], tunnel: false });

  const segs: RoadSegment[] = [];
  for (let i = 0; i < pts.length - 1; i++) {
    segs.push({ a: pts[i].p, b: pts[i + 1].p, tunnel: pts[i].tunnel });
  }
  return segs;
}

export function routeLength(route: RoadSegment[]) {
  return route.reduce((s, r) => s + Math.hypot(r.b[0] - r.a[0], r.b[1] - r.a[1]), 0);
}

/** Position, heading (rad from +x ccw) and tunnel flag at arc-length s. */
export function poseAt(route: RoadSegment[], s: number) {
  let acc = 0;
  for (const seg of route) {
    const len = Math.hypot(seg.b[0] - seg.a[0], seg.b[1] - seg.a[1]);
    if (acc + len >= s) {
      const t = (s - acc) / len;
      return {
        pos: [seg.a[0] + t * (seg.b[0] - seg.a[0]), seg.a[1] + t * (seg.b[1] - seg.a[1])] as Vec2,
        heading: Math.atan2(seg.b[1] - seg.a[1], seg.b[0] - seg.a[0]),
        tunnel: seg.tunnel,
      };
    }
    acc += len;
  }
  const last = route[route.length - 1];
  return { pos: last.b, heading: Math.atan2(last.b[1] - last.a[1], last.b[0] - last.a[0]), tunnel: false };
}

// ----------------------------------------------------------------- 5x5 EKF
type Mat = number[][];
const eye = (n: number): Mat => Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)));
const mul = (A: Mat, B: Mat): Mat =>
  A.map((row) => B[0].map((_, j) => row.reduce((s, v, k) => s + v * B[k][j], 0)));
const T = (A: Mat): Mat => A[0].map((_, j) => A.map((r) => r[j]));
const add = (A: Mat, B: Mat): Mat => A.map((r, i) => r.map((v, j) => v + B[i][j]));
const sub = (A: Mat, B: Mat): Mat => A.map((r, i) => r.map((v, j) => v - B[i][j]));
const inv2 = (A: Mat): Mat => {
  if (A.length === 1) return [[1 / A[0][0]]];
  const [[a, b], [c, d]] = A;
  const det = a * d - b * c;
  return [[d / det, -b / det], [-c / det, a / det]];
};
const wrap = (a: number) => Math.atan2(Math.sin(a), Math.cos(a));

export type Mode = "GNSS+INS" | "DR";

export class IDRFilter {
  // state: [x, y, heading, v, gyroBias]
  x = [0, 0, 0, 0, 0];
  P: Mat = [
    [25, 0, 0, 0, 0],
    [0, 25, 0, 0, 0],
    [0, 0, 0.1, 0, 0],
    [0, 0, 0, 1, 0],
    [0, 0, 0, 0, 1e-3],
  ];
  mode: Mode = "GNSS+INS";
  private badEpochs = 0;
  outageDistance = 0;

  constructor(public dt: number) {}

  predict(ax: number, wz: number) {
    const [x, y, psi, v, bw] = this.x;
    const dt = this.dt;
    const w = wz - bw;
    this.x = [x + v * Math.cos(psi) * dt, y + v * Math.sin(psi) * dt, psi + w * dt, Math.max(0, v + ax * dt), bw];
    const F = eye(5);
    F[0][2] = -v * Math.sin(psi) * dt;
    F[0][3] = Math.cos(psi) * dt;
    F[1][2] = v * Math.cos(psi) * dt;
    F[1][3] = Math.sin(psi) * dt;
    F[2][4] = -dt;
    const Q = eye(5).map((r, i) => r.map((_, j) => (i === j ? [0, 0, (0.01 * dt) ** 2, (0.5 * dt) ** 2, 1e-6 * dt][i] : 0)));
    this.P = add(mul(mul(F, this.P), T(F)), Q);
    if (this.mode === "DR") this.outageDistance += v * dt;
  }

  private update(z: number[], h: number[], H: Mat, R: Mat, angleIdx: number[] = []) {
    const y = z.map((zi, i) => (angleIdx.includes(i) ? wrap(zi - h[i]) : zi - h[i]));
    const S = add(mul(mul(H, this.P), T(H)), R);
    const Si = inv2(S);
    const K = mul(mul(this.P, T(H)), Si);
    this.x = this.x.map((xi, i) => xi + K[i].reduce((s, k, j) => s + k * y[j], 0));
    this.P = mul(sub(eye(5), mul(K, H)), this.P);
    // innovation chi²
    return y.reduce((s, yi, i) => s + yi * Si[i].reduce((t, sij, j) => t + sij * y[j], 0), 0);
  }

  updateAiSpeed(v: number, sigma = 0.6) {
    this.update([v], [this.x[3]], [[0, 0, 0, 1, 0]], [[sigma * sigma]]);
  }

  updateZupt() {
    this.update([0], [this.x[3]], [[0, 0, 0, 1, 0]], [[0.01]]);
  }

  /** Non-holonomic constraint: measured lateral velocity should be 0. */
  updateNhc(vLat: number, sigma = 0.3) {
    const v = this.x[3];
    this.update([0], [vLat], [[0, 0, 0, 0, -v]], [[sigma * sigma]]);
  }

  updateGnss(fix: { pos: Vec2; speed: number; course: number; hdop: number; sats: number } | null) {
    let healthy = !!fix && fix.sats >= 5 && fix.hdop < 3;
    if (fix && healthy) {
      const H: Mat = [
        [1, 0, 0, 0, 0],
        [0, 1, 0, 0, 0],
      ];
      const sig = 2.5 * fix.hdop;
      const chi2 = this.update([fix.pos[0], fix.pos[1]], [this.x[0], this.x[1]], H, [[sig * sig, 0], [0, sig * sig]]);
      healthy = chi2 < 20;
      if (healthy) {
        this.update([fix.speed], [this.x[3]], [[0, 0, 0, 1, 0]], [[0.25]]);
        if (fix.speed > 1) this.update([fix.course], [this.x[2]], [[0, 0, 1, 0, 0]], [[(3 * Math.PI) / 180]], [0]);
      }
    }
    if (healthy) {
      if (this.mode === "DR") this.mode = "GNSS+INS";
      this.badEpochs = 0;
    } else if (++this.badEpochs >= 2 && this.mode === "GNSS+INS") {
      this.mode = "DR";
      this.outageDistance = 0;
    }
    return healthy;
  }

  /** Snap toward the matched road segment and its bearing. */
  updateMapMatch(seg: RoadSegment, sigma = 1.5) {
    const d: Vec2 = [seg.b[0] - seg.a[0], seg.b[1] - seg.a[1]];
    const len = Math.hypot(d[0], d[1]);
    const n: Vec2 = [-d[1] / len, d[0] / len];
    const offset = n[0] * (this.x[0] - seg.a[0]) + n[1] * (this.x[1] - seg.a[1]);
    this.update([0], [offset], [[n[0], n[1], 0, 0, 0]], [[sigma * sigma]]);
    const bearing = Math.atan2(d[1], d[0]);
    this.update([bearing], [this.x[2]], [[0, 0, 1, 0, 0]], [[(8 * Math.PI) / 180]], [0]);
  }

  posSigma() {
    return Math.sqrt(Math.max(this.P[0][0], this.P[1][1]));
  }
}

/** Nearest segment with heading agreement (emission part of the HMM matcher). */
export function matchSegment(route: RoadSegment[], pos: Vec2, heading: number, sigma: number) {
  let best: RoadSegment | null = null;
  let bestScore = -Infinity;
  for (const seg of route) {
    const d: Vec2 = [seg.b[0] - seg.a[0], seg.b[1] - seg.a[1]];
    const l2 = d[0] * d[0] + d[1] * d[1];
    const t = Math.max(0, Math.min(1, ((pos[0] - seg.a[0]) * d[0] + (pos[1] - seg.a[1]) * d[1]) / l2));
    const q: Vec2 = [seg.a[0] + t * d[0], seg.a[1] + t * d[1]];
    const dist = Math.hypot(pos[0] - q[0], pos[1] - q[1]);
    const dh = wrap(Math.atan2(d[1], d[0]) - heading);
    const score = -0.5 * (dist / sigma) ** 2 - 0.5 * (dh / (25 * Math.PI / 180)) ** 2;
    if (score > bestScore) {
      bestScore = score;
      best = seg;
    }
  }
  return best;
}

// ------------------------------------------------------------ synthetic IMU
export interface SimSample {
  t: number;
  truth: Vec2;
  truthHeading: number;
  truthSpeed: number;
  inTunnel: boolean;
  ax: number; // vehicle-frame forward accel (noisy, biased, with vibration)
  ay: number;
  wz: number; // yaw rate (noisy, biased)
  gnss: { pos: Vec2; speed: number; course: number; hdop: number; sats: number } | null;
  aiSpeed: number; // what IDRSpeedNet would output
  idle: boolean;
}

export function* simulateDrive(route: RoadSegment[], opts = { fs: 50, cruise: 60 / 3.6, accBias: 0.08, gyroBiasDeg: 0.6 }) {
  const { fs, cruise, accBias } = opts;
  const gyroBias = (opts.gyroBiasDeg * Math.PI) / 180;
  const dt = 1 / fs;
  const total = routeLength(route);
  let s = 0;
  let v = 0;
  let t = 0;
  let prevHeading = 0;
  let k = 0;
  const gauss = () => {
    let u = 0;
    let w = 0;
    while (u === 0) u = Math.random();
    while (w === 0) w = Math.random();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * w);
  };

  while (s < total - 1) {
    const { pos, heading, tunnel } = poseAt(route, s);
    // speed profile: accelerate, cruise, brake for the turn, stop at end
    const remaining = total - s;
    const target = remaining < 120 ? Math.max(0, cruise * (remaining / 120)) : s > 1300 && s < 1450 ? cruise * 0.6 : cruise;
    const aCmd = Math.max(-2.5, Math.min(1.8, (target - v) * 0.8));
    v = Math.max(0, v + aCmd * dt);
    s += v * dt;
    t += dt;
    k++;

    const trueWz = wrap(heading - prevHeading) / dt;
    prevHeading = heading;

    // realistic smartphone-IMU corruption
    const vibration = 0.35 * Math.sin(2 * Math.PI * 27 * t) * (v > 0.5 ? 1 : 0.4) + 0.25 * gauss();
    const pothole = Math.random() < 0.002 ? 6 * gauss() : 0;
    const ax = aCmd + accBias + vibration + pothole;
    const ay = v * trueWz + 0.3 * gauss() + pothole * 0.3;
    const wz = trueWz + gyroBias + 0.01 * gauss();

    // GNSS: 5 Hz, gone in tunnel, degraded 30 m before/after (urban canyon)
    let gnss: SimSample["gnss"] = null;
    if (k % (fs / 5) === 0 && !tunnel) {
      const hdop = 0.9 + 0.4 * Math.random();
      gnss = {
        pos: [pos[0] + 1.5 * hdop * gauss(), pos[1] + 1.5 * hdop * gauss()],
        speed: v + 0.3 * gauss(),
        course: heading + 0.03 * gauss(),
        hdop,
        sats: 9,
      };
    }

    // IDRSpeedNet output: ~0.4 m/s MAE with slight lag (model sees 2 s window)
    const aiSpeed = Math.max(0, v + 0.4 * gauss() - 0.15 * aCmd);

    yield {
      t,
      truth: pos,
      truthHeading: heading,
      truthSpeed: v,
      inTunnel: tunnel,
      ax,
      ay,
      wz,
      gnss,
      aiSpeed,
      idle: v < 0.3,
    } satisfies SimSample;
  }
}
