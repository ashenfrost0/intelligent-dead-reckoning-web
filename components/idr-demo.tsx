"use client";

import { useEffect, useRef, useState } from "react";
import { Pause, Play, RotateCcw, Satellite, SatelliteDish } from "lucide-react";
import { Button } from "@/components/ui/button";
import { buildRoute, IDRFilter, matchSegment, simulateDrive, type RoadSegment, type SimSample, type Vec2 } from "@/lib/idr-engine";

const FS = 50;

interface Telemetry {
  t: number;
  mode: "GNSS+INS" | "DR";
  speedKmh: number;
  aiSpeedKmh: number;
  idrError: number;
  rawError: number;
  outageDist: number;
  sigma: number;
  inTunnel: boolean;
  worstIdrErrInTunnel: number;
  tunnelDist: number;
  done: boolean;
}

const initialTel: Telemetry = {
  t: 0,
  mode: "GNSS+INS",
  speedKmh: 0,
  aiSpeedKmh: 0,
  idrError: 0,
  rawError: 0,
  outageDist: 0,
  sigma: 5,
  inTunnel: false,
  worstIdrErrInTunnel: 0,
  tunnelDist: 0,
  done: false,
};

export function IdrDemo() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [running, setRunning] = useState(true);
  const [mapMatch, setMapMatch] = useState(true);
  const [tel, setTel] = useState<Telemetry>(initialTel);
  const [resetKey, setResetKey] = useState(0);

  const routeRef = useRef<RoadSegment[]>(buildRoute());
  const stateRef = useRef<{
    gen: Generator<SimSample>;
    filt: IDRFilter;
    raw: number[];
    truthPath: Vec2[];
    idrPath: Vec2[];
    rawPath: Vec2[];
    last: SimSample | null;
    k: number;
    worst: number;
    tunnelDist: number;
    done: boolean;
  } | null>(null);

  useEffect(() => {
    const route = routeRef.current;
    const filt = new IDRFilter(1 / FS);
    filt.x = [0, 0, 0, 0, 0];
    stateRef.current = {
      gen: simulateDrive(route, { fs: FS, cruise: 60 / 3.6, accBias: 0.08, gyroBiasDeg: 0.6 }),
      filt,
      raw: [0, 0, 0, 0],
      truthPath: [],
      idrPath: [],
      rawPath: [],
      last: null,
      k: 0,
      worst: 0,
      tunnelDist: 0,
      done: false,
    };
    setTel(initialTel);
  }, [resetKey]);

  useEffect(() => {
    let raf = 0;
    const step = () => {
      const st = stateRef.current;
      const canvas = canvasRef.current;
      if (!st || !canvas) {
        raf = requestAnimationFrame(step);
        return;
      }
      if (running && !st.done) {
        // advance ~4x real time: 200 samples per frame at 60 fps ≈ 4 s/s -> keep it 2x
        for (let i = 0; i < FS / 30; i++) {
          const nx = st.gen.next();
          if (nx.done) {
            st.done = true;
            break;
          }
          const smp = nx.value;
          st.last = smp;
          st.k++;
          const { filt, raw } = st;

          filt.predict(smp.ax, smp.wz);

          raw[3] = Math.max(0, raw[3] + smp.ax / FS);
          raw[2] += smp.wz / FS;
          raw[0] += raw[3] * Math.cos(raw[2]) / FS;
          raw[1] += raw[3] * Math.sin(raw[2]) / FS;

          if (st.k % (FS / 5) === 0) {
            if (smp.idle) filt.updateZupt();
            else filt.updateAiSpeed(smp.aiSpeed);
            // lateral velocity from a_y - v·ω (what NHC says should be 0)
            filt.updateNhc((smp.ay - filt.x[3] * (smp.wz - filt.x[4])) * 0.2);
          }
          if (st.k % (FS / 5) === 0) {
            const healthy = filt.updateGnss(smp.gnss);
            if (healthy) {
              raw[0] = filt.x[0];
              raw[1] = filt.x[1];
              raw[2] = filt.x[2];
              raw[3] = filt.x[3];
            }
          }
          if (mapMatch && st.k % FS === 0 && filt.mode === "DR") {
            const seg = matchSegment(routeRef.current, [filt.x[0], filt.x[1]], filt.x[2], filt.posSigma() + 3);
            if (seg) filt.updateMapMatch(seg);
          }

          if (st.k % 5 === 0) {
            st.truthPath.push(smp.truth);
            st.idrPath.push([filt.x[0], filt.x[1]]);
            st.rawPath.push([raw[0], raw[1]]);
          }
          if (smp.inTunnel) {
            st.tunnelDist += smp.truthSpeed / FS;
            const err = Math.hypot(filt.x[0] - smp.truth[0], filt.x[1] - smp.truth[1]);
            st.worst = Math.max(st.worst, err);
          }
        }
        if (st.last) {
          const { filt, raw, last } = st;
          setTel({
            t: last.t,
            mode: filt.mode,
            speedKmh: last.truthSpeed * 3.6,
            aiSpeedKmh: filt.x[3] * 3.6,
            idrError: Math.hypot(filt.x[0] - last.truth[0], filt.x[1] - last.truth[1]),
            rawError: Math.hypot(raw[0] - last.truth[0], raw[1] - last.truth[1]),
            outageDist: filt.outageDistance,
            sigma: filt.posSigma(),
            inTunnel: last.inTunnel,
            worstIdrErrInTunnel: st.worst,
            tunnelDist: st.tunnelDist,
            done: st.done,
          });
        }
      }
      draw(canvas, routeRef.current, st);
      raf = requestAnimationFrame(step);
    };
    raf = requestAnimationFrame(step);
    return () => cancelAnimationFrame(raf);
  }, [running, mapMatch, resetKey]);

  const driftPct = tel.tunnelDist > 0 ? (tel.worstIdrErrInTunnel / tel.tunnelDist) * 100 : 0;

  return (
    <div className="grid gap-6 lg:grid-cols-[1fr_320px]">
      <div className="relative overflow-hidden rounded-xl border border-border bg-card">
        <canvas ref={canvasRef} width={900} height={560} className="h-auto w-full" aria-label="Map showing true path, naive INS drift and IDR estimate" />
        <div className="absolute left-4 top-4 flex items-center gap-2 rounded-full border border-border bg-background/90 px-3 py-1.5 text-sm font-medium backdrop-blur">
          {tel.mode === "DR" ? (
            <>
              <SatelliteDish className="size-4 text-amber-500" aria-hidden />
              <span className="text-amber-600 dark:text-amber-400">Dead Reckoning · GNSS lost</span>
            </>
          ) : (
            <>
              <Satellite className="size-4 text-emerald-500" aria-hidden />
              <span className="text-emerald-600 dark:text-emerald-400">GNSS + INS fused</span>
            </>
          )}
        </div>
        <div className="absolute bottom-4 left-4 flex flex-wrap gap-3 text-xs">
          <Legend color="#6b7280" label="Road / tunnel" />
          <Legend color="#0ea5e9" label="Ground truth" />
          <Legend color="#ef4444" label="Naive INS integration" />
          <Legend color="#22c55e" label="IDR (AI speed + EKF + NHC + map match)" />
        </div>
      </div>

      <aside className="flex flex-col gap-4">
        <div className="flex gap-2">
          <Button variant="outline" size="sm" onClick={() => setRunning((r) => !r)} aria-label={running ? "Pause" : "Play"}>
            {running ? <Pause className="size-4" /> : <Play className="size-4" />}
            {running ? "Pause" : "Play"}
          </Button>
          <Button variant="outline" size="sm" onClick={() => setResetKey((k) => k + 1)}>
            <RotateCcw className="size-4" /> Restart
          </Button>
        </div>
        <label className="flex items-center gap-2 text-sm">
          <input type="checkbox" checked={mapMatch} onChange={(e) => setMapMatch(e.target.checked)} className="size-4 accent-emerald-500" />
          Map-matching filter (OSM constraint)
        </label>

        <dl className="grid grid-cols-2 gap-3 rounded-xl border border-border bg-card p-4 font-mono text-sm">
          <Stat label="Time" value={`${tel.t.toFixed(1)} s`} />
          <Stat label="True speed" value={`${tel.speedKmh.toFixed(0)} km/h`} />
          <Stat label="AI speed est." value={`${tel.aiSpeedKmh.toFixed(0)} km/h`} />
          <Stat label="Position 1σ" value={`${tel.sigma.toFixed(1)} m`} />
          <Stat label="IDR error" value={`${tel.idrError.toFixed(1)} m`} accent="text-emerald-600 dark:text-emerald-400" />
          <Stat label="Naive INS error" value={`${tel.rawError.toFixed(0)} m`} accent="text-red-600 dark:text-red-400" />
          <Stat label="Outage distance" value={`${tel.outageDist.toFixed(0)} m`} />
          <Stat label="Tunnel drift" value={tel.tunnelDist > 0 ? `${driftPct.toFixed(1)} %` : "—"} accent={driftPct < 10 ? "text-emerald-600 dark:text-emerald-400" : "text-red-600 dark:text-red-400"} />
        </dl>

        <p className="text-xs leading-relaxed text-muted-foreground">
          Scenario: 60 km/h through a 1 km curved tunnel with a phone IMU carrying 0.08 m/s² accel bias, 0.6°/s gyro bias, 27 Hz engine vibration and random potholes.
          ISRO benchmark: drift &lt; 10% of distance travelled (&lt; 100 m over 1 km).
        </p>
      </aside>
    </div>
  );
}

function Stat({ label, value, accent }: { label: string; value: string; accent?: string }) {
  return (
    <div>
      <dt className="text-[11px] uppercase tracking-wide text-muted-foreground">{label}</dt>
      <dd className={`text-base font-semibold ${accent ?? ""}`}>{value}</dd>
    </div>
  );
}

function Legend({ color, label }: { color: string; label: string }) {
  return (
    <span className="flex items-center gap-1.5 rounded-full border border-border bg-background/90 px-2 py-1 backdrop-blur">
      <span className="inline-block h-1 w-4 rounded" style={{ background: color }} />
      {label}
    </span>
  );
}

interface DrawState {
  filt: IDRFilter;
  truthPath: Vec2[];
  idrPath: Vec2[];
  rawPath: Vec2[];
  last: SimSample | null;
}

function draw(canvas: HTMLCanvasElement, route: RoadSegment[], st: DrawState) {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const W = canvas.width;
  const H = canvas.height;
  ctx.clearRect(0, 0, W, H);

  // world -> screen: route spans roughly x 0..1500, y -40..300
  const pad = 50;
  const xs = route.flatMap((r) => [r.a[0], r.b[0]]);
  const ys = route.flatMap((r) => [r.a[1], r.b[1]]);
  const minX = Math.min(...xs) - 40;
  const maxX = Math.max(...xs) + 40;
  const minY = Math.min(...ys) - 60;
  const maxY = Math.max(...ys) + 60;
  const sc = Math.min((W - 2 * pad) / (maxX - minX), (H - 2 * pad) / (maxY - minY));
  const tx = (x: number) => pad + (x - minX) * sc;
  const ty = (y: number) => H - pad - (y - minY) * sc;

  // road
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  for (const seg of route) {
    ctx.beginPath();
    ctx.moveTo(tx(seg.a[0]), ty(seg.a[1]));
    ctx.lineTo(tx(seg.b[0]), ty(seg.b[1]));
    ctx.strokeStyle = seg.tunnel ? "#374151" : "#6b7280";
    ctx.lineWidth = seg.tunnel ? 18 : 12;
    ctx.stroke();
  }
  // tunnel label
  const tunnelSegs = route.filter((s) => s.tunnel);
  if (tunnelSegs.length) {
    const mid = tunnelSegs[Math.floor(tunnelSegs.length / 2)].a;
    ctx.fillStyle = "#9ca3af";
    ctx.font = "12px ui-sans-serif, system-ui";
    ctx.textAlign = "center";
    ctx.fillText("TUNNEL — no GNSS (1 km)", tx(mid[0]), ty(mid[1]) - 22);
  }

  const path = (pts: Vec2[], color: string, width: number, dash: number[] = []) => {
    if (pts.length < 2) return;
    ctx.beginPath();
    ctx.setLineDash(dash);
    ctx.moveTo(tx(pts[0][0]), ty(pts[0][1]));
    for (const p of pts) ctx.lineTo(tx(p[0]), ty(p[1]));
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.stroke();
    ctx.setLineDash([]);
  };
  path(st.truthPath, "#0ea5e9", 2);
  path(st.rawPath, "#ef4444", 1.5, [4, 4]);
  path(st.idrPath, "#22c55e", 2.5);

  if (st.last) {
    // uncertainty circle
    const s = st.filt.posSigma();
    ctx.beginPath();
    ctx.arc(tx(st.filt.x[0]), ty(st.filt.x[1]), Math.max(4, s * sc), 0, Math.PI * 2);
    ctx.fillStyle = "rgba(34,197,94,0.15)";
    ctx.fill();

    // vehicle icon (the smooth one the user sees)
    ctx.save();
    ctx.translate(tx(st.filt.x[0]), ty(st.filt.x[1]));
    ctx.rotate(-st.filt.x[2]);
    ctx.fillStyle = "#22c55e";
    ctx.beginPath();
    ctx.moveTo(10, 0);
    ctx.lineTo(-7, 6);
    ctx.lineTo(-4, 0);
    ctx.lineTo(-7, -6);
    ctx.closePath();
    ctx.fill();
    ctx.restore();

    // truth dot
    ctx.beginPath();
    ctx.arc(tx(st.last.truth[0]), ty(st.last.truth[1]), 3.5, 0, Math.PI * 2);
    ctx.fillStyle = "#0ea5e9";
    ctx.fill();
  }
}
