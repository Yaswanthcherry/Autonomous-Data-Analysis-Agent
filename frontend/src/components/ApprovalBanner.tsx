"use client";

import type { ProposedAction } from "@/lib/api";
import { ShieldAlert, Check, X, GitBranch } from "lucide-react";

interface ApprovalBannerProps {
  threadId: string;
  proposedAction: ProposedAction;
  isSubmitting?: boolean;
  onApprove: () => void;
  onReject: () => void;
}

/**
 * Human-in-the-Loop (HITL) approval card rendered when a LangGraph workflow
 * pauses on an `interrupt()` before executing a risky or state-mutating action.
 */
export function ApprovalBanner({
  threadId,
  proposedAction,
  isSubmitting = false,
  onApprove,
  onReject,
}: ApprovalBannerProps) {
  const isHighRisk = proposedAction.risk_level === "high";
  const targetCols = proposedAction.target_columns ?? [];

  return (
    <div
      role="region"
      aria-label="Approval required"
      className="rounded-xl border border-amber-300 bg-amber-50 p-4 shadow-sm space-y-3"
    >
      <div className="flex items-start gap-3">
        <div className="mt-0.5 rounded-lg bg-amber-100 p-2 text-amber-700">
          <ShieldAlert size={18} />
        </div>
        <div className="flex-1 min-w-0">
          <div className="flex items-center gap-2 flex-wrap">
            <h4 className="text-sm font-semibold text-amber-950">
              Human Approval Required
            </h4>
            <span
              className={`text-[11px] font-semibold px-2 py-0.5 rounded-full uppercase ${
                isHighRisk
                  ? "bg-red-100 text-red-700"
                  : "bg-amber-200 text-amber-900"
              }`}
            >
              {proposedAction.risk_level ?? "medium"} risk
            </span>
            <span className="text-[11px] font-mono text-amber-800 bg-amber-100 px-2 py-0.5 rounded">
              {proposedAction.action_type}
            </span>
          </div>

          <p className="text-sm text-amber-900 mt-1.5 leading-relaxed">
            {proposedAction.description}
          </p>

          <div className="mt-2 flex flex-wrap gap-3 text-xs text-amber-800">
            {targetCols.length > 0 && (
              <span>
                <strong>Columns:</strong> {targetCols.join(", ")}
              </span>
            )}
            {proposedAction.affected_rows_estimate != null && (
              <span>
                <strong>Rows in scope:</strong>{" "}
                {proposedAction.affected_rows_estimate.toLocaleString()}
              </span>
            )}
            {proposedAction.creates_versioned_copy && (
              <span className="inline-flex items-center gap-1 text-emerald-800 font-medium">
                <GitBranch size={12} />
                Runs on a versioned copy (original preserved)
              </span>
            )}
          </div>

          <p className="text-[11px] text-amber-700 font-mono mt-1.5 truncate">
            Thread: {threadId}
          </p>
        </div>
      </div>

      <div className="flex items-center justify-end gap-2 pt-1">
        <button
          type="button"
          onClick={onReject}
          disabled={isSubmitting}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium border border-gray-300 bg-white text-gray-700 hover:bg-gray-50 disabled:opacity-50 transition"
        >
          <X size={14} />
          Reject
        </button>
        <button
          type="button"
          onClick={onApprove}
          disabled={isSubmitting}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium bg-amber-600 hover:bg-amber-700 text-white disabled:opacity-50 transition"
        >
          <Check size={14} />
          {isSubmitting ? "Applying…" : "Approve & Execute"}
        </button>
      </div>
    </div>
  );
}
