"use client";
import { useEffect, useRef, useState } from "react";

// Stages in order — parallel group shares progress range 44–54
const STAGES = [
  { key: "loading",          label: "Loading",       parallel: false },
  { key: "planning",         label: "Planning",      parallel: false },
  { key: "profiling",        label: "Profiling",     parallel: false },
  { key: "cleaning",         label: "Cleaning",      parallel: false },
  { key: "anomaly_detection",label: "Anomalies",     parallel: false },
  { key: "eda",              label: "EDA",           parallel: false },
  // Phase 1: these two run concurrently
  { key: "chart_generation", label: "Charts",        parallel: true  },
  { key: "ai_insights",      label: "AI Insights",   parallel: true  },
  { key: "model_training",   label: "Training",      parallel: false },
  { key: "model_comparison", label: "Comparing",     parallel: false },
  { key: "business_insights",label: "Insights",      parallel: false },
  { key: "pdf_export",       label: "PDF",           parallel: false },
  { key: "complete",         label: "Done",          parallel: false },
] as const;

type StageKey = typeof STAGES[number]["key"];

interface Props {
  stage: string | null;
  progress: number;
}

export function PipelineProgress({ stage, progress }: Props) {
  const currentIdx = STAGES.findIndex((s) => s.key === stage);

  // Wall-clock elapsed timer
  const startRef = useRef<number>(Date.now());
  const [elapsed, setElapsed] = useState(0);

  useEffect(() => {
    startRef.current = Date.now();
    setElapsed(0);
    const interval = setInterval(() => {
      setElapsed(Math.floor((Date.now() - startRef.current) / 1000));
    }, 1000);
    return () => clearInterval(interval);
  }, []); // starts once, stops when component unmounts

  const elapsedLabel =
    elapsed < 60
      ? `${elapsed}s`
      : `${Math.floor(elapsed / 60)}m ${elapsed % 60}s`;

  // Are we currently in the parallel section (44–54 progress)?
  const inParallel =
    stage === "chart_generation" || stage === "ai_insights";

  return (
    <div className="bg-white rounded-xl border border-gray-200 p-6">
      {/* Header */}
      <div className="flex items-center justify-between mb-1">
        <h3 className="font-semibold text-gray-900 flex items-center gap-2">
          🔄 Analysis in Progress
          {inParallel && (
            <span className="text-[10px] font-semibold bg-amber-100 text-amber-700 ring-1 ring-amber-300 px-1.5 py-0.5 rounded-full">
              ⚡ parallel
            </span>
          )}
        </h3>
        <div className="flex items-center gap-3">
          <span className="text-xs text-gray-400">{elapsedLabel}</span>
          <span className="text-sm font-medium text-brand-600">{progress}%</span>
        </div>
      </div>

      {/* Stage label */}
      {stage && stage !== "complete" && (
        <p className="text-xs text-gray-500 mb-3">
          Current:{" "}
          <span className="font-medium text-gray-700">
            {STAGES.find((s) => s.key === stage)?.label ?? stage}
          </span>
        </p>
      )}

      {/* Progress bar */}
      <div className="h-2 bg-gray-100 rounded-full mb-5 overflow-hidden">
        <div
          className="h-full bg-gradient-to-r from-brand-500 to-brand-600 rounded-full transition-all duration-500"
          style={{ width: `${progress}%` }}
        />
      </div>

      {/* Stage chips */}
      <div className="flex flex-wrap gap-2">
        {STAGES.map((s, i) => {
          const isActive = s.key === stage;
          const isDone = i < currentIdx;
          const isParallelActive =
            inParallel && s.parallel && !isDone;

          return (
            <span
              key={s.key}
              title={s.parallel ? "Runs in parallel with adjacent stage" : undefined}
              className={[
                "text-xs px-2 py-1 rounded-full font-medium transition",
                isActive
                  ? "bg-brand-100 text-brand-700 ring-1 ring-brand-400"
                  : isDone
                  ? "bg-green-100 text-green-700"
                  : isParallelActive
                  ? "bg-amber-50 text-amber-600 ring-1 ring-amber-300 animate-pulse"
                  : "bg-gray-100 text-gray-400",
              ].join(" ")}
            >
              {isDone
                ? "✓ "
                : isActive
                ? "⟳ "
                : isParallelActive
                ? "⚡ "
                : ""}
              {s.label}
              {s.parallel && !isDone && !isActive && (
                <span className="ml-1 opacity-50 text-[9px]">∥</span>
              )}
            </span>
          );
        })}
      </div>
    </div>
  );
}
