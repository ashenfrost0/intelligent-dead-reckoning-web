import { IdrDemo } from "@/components/idr-demo";
import { PipelineSteps } from "@/components/pipeline-steps";

export default function Page() {
  return (
    <main className="mx-auto flex min-h-screen max-w-6xl flex-col gap-10 px-4 py-10 md:px-8">
      <header className="flex flex-col gap-3">
        <p className="text-xs font-semibold uppercase tracking-widest text-emerald-600 dark:text-emerald-400">
          SIH 26168 · ISRO · Smart Vehicles
        </p>
        <h1 className="text-balance text-3xl font-bold tracking-tight md:text-4xl">
          Intelligent Dead Reckoning with GNSS + INS fusion
        </h1>
        <p className="max-w-3xl text-pretty text-muted-foreground">
          A smartphone-only navigation engine that keeps lane-level position through tunnels, underpasses and urban canyons.
          The live simulation below runs the same 5-state EKF, non-holonomic constraint and map-matching logic as the Python
          edge engine in <code className="rounded bg-muted px-1 py-0.5 text-xs">/ml</code>, fed by a synthetic phone IMU.
        </p>
      </header>

      <IdrDemo />

      <PipelineSteps />
    </main>
  );
}
