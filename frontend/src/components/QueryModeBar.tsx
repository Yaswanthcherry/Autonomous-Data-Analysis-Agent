"use client";

import type { QueryRoute } from "@/lib/api";
import { Zap, BarChart2, BrainCircuit, Clock } from "lucide-react";
import { clsx } from "clsx";

interface Props {
  route: QueryRoute;
  latencyMs: number;
  llmLatencyMs?: number | null;
  fromCache?: boolean;
}

const ROUTE_META: Record<
  QueryRoute,
  { label: string; icon: React.ReactNode; bg: string; text: string; ring: string }
> = {
  FAST_QUERY: {
    label: "Fast",
    icon: <Zap size={12} />,
    bg: "bg-emerald-50",
    text: "text-emerald-700",
    ring: "ring-emerald-300",
  },
  ANALYSIS: {
    label: "Analysis",
    icon: <BarChart2 size={12} />,
    bg: "bg-blue-50",
    text: "text-blue-700",
    ring: "ring-blue-300",
  },
  DEEP_ANALYSIS: {
    label: "Deep",
    icon: <BrainCircuit size={12} />,
    bg: "bg-purple-50",
    text: "text-purple-700",
    ring: "ring-purple-300",
  },
};

/**
 * Inline badge bar shown below each assistant message.
 * Displays the query route tier, execution time, and cache status.
 */
export function QueryModeBar({ route, latencyMs, llmLatencyMs, fromCache }: Props) {
  const meta = ROUTE_META[route] ?? ROUTE_META.ANALYSIS;

  return (
    <div className="flex items-center gap-2 mt-1.5 flex-wrap">
      {/* Route badge */}
      <span
        className={clsx(
          "inline-flex items-center gap-1 text-[10px] font-semibold px-1.5 py-0.5 rounded-full ring-1",
          meta.bg,
          meta.text,
          meta.ring
        )}
      >
        {meta.icon}
        {meta.label}
      </span>

      {/* Execution time */}
      <span className="inline-flex items-center gap-1 text-[10px] text-gray-400">
        <Clock size={10} />
        {latencyMs < 1000
          ? `${Math.round(latencyMs)}ms`
          : `${(latencyMs / 1000).toFixed(1)}s`}
      </span>

      {/* LLM sub-latency (only for AI tiers) */}
      {llmLatencyMs != null && llmLatencyMs > 0 && (
        <span className="text-[10px] text-gray-400">
          (LLM {Math.round(llmLatencyMs)}ms)
        </span>
      )}

      {/* Cache hit indicator */}
      {fromCache && (
        <span className="text-[10px] text-emerald-500 font-medium">⚡ cached</span>
      )}
    </div>
  );
}
