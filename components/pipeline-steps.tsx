import { Activity, Compass, GitMerge, Map, Radio, Smartphone } from "lucide-react";

const steps = [
  {
    icon: Compass,
    title: "1. Alignment & calibration",
    file: "ml/calibration.py",
    body: "Gravity vector at idle gives roll/pitch; PCA of horizontal acceleration during the first speed-up gives yaw. Re-runs automatically when the phone is knocked in its holder. Gyro bias learned while stationary.",
  },
  {
    icon: Activity,
    title: "2. AI speed & vibration filter",
    file: "ml/speed_model.py",
    body: "1D-CNN + GRU (45k params, <200 kB TFLite) turns a 2 s IMU window into forward speed and a motion class (idle / moving / shock). Learns vibration-to-speed spectra and rejects potholes. Trained on IO-VNBD with leave-drives-out validation.",
  },
  {
    icon: GitMerge,
    title: "3. GNSS + INS fusion EKF",
    file: "ml/fusion_engine.py",
    body: "State [E, N, heading, v, gyro bias]. Predict at 100–200 Hz from IMU; update with AI speed (5 Hz), NHC (no lateral/vertical velocity), ZUPT at idle, and χ²-gated GNSS (1–10 Hz). A residual GRU learns this phone's systematic drift while GNSS is healthy and corrects it during outages.",
  },
  {
    icon: Map,
    title: "4. HMM map matching (offline OSM)",
    file: "ml/map_matching.py",
    body: "Viterbi over candidate road segments; emission = distance + heading agreement, transition = route-vs-straight-line plausibility. The gyro heading term is what tells the matcher you stayed in the tunnel rather than taking the exit ramp.",
  },
  {
    icon: Radio,
    title: "5. Seamless deficit handler",
    file: "ml/fusion_engine.py",
    body: "GNSS health = sats, HDOP and innovation χ². Two bad epochs → DR mode within ~200 ms; the GNSS update is gated off, map-match weight increases. First healthy fix → covariance-weighted re-acquisition so the icon glides instead of jumping.",
  },
  {
    icon: Smartphone,
    title: "6. Mobile app & edge engine",
    file: "Flutter / Kotlin + Python",
    body: "Android SensorManager (accel, gyro, mag @ 100 Hz, GNSS @ 10 Hz) → TFLite speed model → Kotlin EKF (same equations as this page) → MapLibre with offline OSM tiles. The Python engine takes any IMU CSV (FOG @ 200 Hz included) for the edge deliverable.",
  },
];

export function PipelineSteps() {
  return (
    <section aria-labelledby="pipeline" className="flex flex-col gap-6">
      <h2 id="pipeline" className="text-xl font-semibold tracking-tight">
        How the engine works
      </h2>
      <ol className="grid gap-4 md:grid-cols-2 lg:grid-cols-3">
        {steps.map(({ icon: Icon, title, file, body }) => (
          <li key={title} className="flex flex-col gap-2 rounded-xl border border-border bg-card p-5">
            <div className="flex items-center gap-2">
              <Icon className="size-4 text-emerald-500" aria-hidden />
              <h3 className="font-semibold">{title}</h3>
            </div>
            <code className="w-fit rounded bg-muted px-1.5 py-0.5 text-[11px] text-muted-foreground">{file}</code>
            <p className="text-sm leading-relaxed text-muted-foreground">{body}</p>
          </li>
        ))}
      </ol>
    </section>
  );
}
