"use client";
import { useState, useRef, useEffect } from "react";
import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query";
import { chatApi } from "@/lib/api";
import type { ChatResponse, CoordinationStatus, ProposedAction, QueryRoute } from "@/lib/api";
import { Send } from "lucide-react";
import { toast } from "sonner";
import { QueryModeBar } from "@/components/QueryModeBar";
import { ApprovalBanner } from "@/components/ApprovalBanner";

interface Message {
  role: "user" | "assistant";
  content: string;
  created_at?: string;
  // Phase 1 metadata — only present on assistant messages from the updated endpoint
  route?: QueryRoute;
  from_cache?: boolean;
  latency_ms?: number;
  llm_latency_ms?: number | null;
}

interface PendingApprovalState {
  threadId: string;
  proposedAction: ProposedAction;
}

export function ChatPanel({ jobId }: { jobId: string }) {
  const [input, setInput] = useState("");
  const [optimisticMessages, setOptimisticMessages] = useState<Message[]>([]);
  const [pendingApproval, setPendingApproval] = useState<PendingApprovalState | null>(null);
  const [coordinationNotice, setCoordinationNotice] = useState<{
    status: CoordinationStatus;
    conflictsCount: number;
  } | null>(null);
  const bottomRef = useRef<HTMLDivElement>(null);
  const queryClient = useQueryClient();

  const { data: history, isLoading } = useQuery({
    queryKey: ["chat-history", jobId],
    queryFn: () => chatApi.history(jobId).then((r) => r.data as Message[]),
  });

  const mutation = useMutation({
    mutationFn: async (message: string) => {
      const res = await chatApi.send(jobId, message, `job:${jobId}`);
      return res.data as ChatResponse;
    },
    onMutate: (message: string) => {
      // Immediately show the user message
      setOptimisticMessages((prev) => [...prev, { role: "user", content: message }]);
    },
    onSuccess: (response) => {
      setOptimisticMessages([]);
      if (
        response.coordination_status === "conflict_flagged" ||
        response.coordination_status === "degraded_partial"
      ) {
        setCoordinationNotice({
          status: response.coordination_status,
          conflictsCount: response.conflicts_detected?.length ?? 0,
        });
      } else {
        setCoordinationNotice(null);
      }
      if (
        response.status === "pending_approval" &&
        response.thread_id &&
        response.proposed_action
      ) {
        setPendingApproval({
          threadId: response.thread_id,
          proposedAction: response.proposed_action,
        });
      } else {
        setPendingApproval(null);
      }
      // Invalidate to re-fetch history (includes persisted messages)
      queryClient.invalidateQueries({ queryKey: ["chat-history", jobId] });
    },
    onError: () => {
      setOptimisticMessages([]);
      toast.error("Failed to send message");
    },
  });

  const resumeMutation = useMutation({
    mutationFn: async ({
      threadId,
      decision,
    }: {
      threadId: string;
      decision: "approved" | "rejected";
    }) => {
      const res = await chatApi.resume(jobId, threadId, decision);
      return res.data as ChatResponse;
    },
    onSuccess: (response) => {
      setPendingApproval(null);
      if (response.status === "rejected") {
        toast.info("Action rejected — no changes applied");
      } else {
        toast.success("Action approved and executed");
      }
      queryClient.invalidateQueries({ queryKey: ["chat-history", jobId] });
    },
    onError: () => {
      toast.error("Failed to submit approval decision");
    },
  });

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [history, optimisticMessages, mutation.isPending, pendingApproval]);

  const handleSend = () => {
    const msg = input.trim();
    if (!msg || mutation.isPending || pendingApproval) return;
    setInput("");
    mutation.mutate(msg);
  };

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  };

  const SUGGESTIONS = [
    "How many rows are in this dataset?",
    "What columns does this dataset have?",
    "Which model performed best and why?",
    "What data quality issues were found?",
    "What business actions do you recommend?",
    "What are the most important features?",
  ];

  // Combine persisted history + optimistic messages
  const displayMessages: Message[] = [
    ...(history ?? []),
    ...optimisticMessages,
  ];

  // Latest assistant response metadata (from mutation.data — most recent reply)
  const lastResponse = mutation.data as Message | undefined;

  return (
    <div className="bg-white rounded-xl border border-gray-200 flex flex-col h-[600px]">
      {/* Header */}
      <div className="p-5 border-b border-gray-100">
        <h3 className="font-semibold text-gray-900">💬 Ask the AI Analyst</h3>
        <p className="text-xs text-gray-500 mt-0.5">
          Ask any question — simple stats are answered instantly, complex questions use full AI
        </p>
      </div>

      {/* Messages */}
      <div className="flex-1 overflow-y-auto p-5 space-y-4">
        {isLoading && (
          <p className="text-gray-400 text-sm text-center">Loading history…</p>
        )}

        {!displayMessages.length && !isLoading && (
          <div className="text-center py-6">
            <p className="text-gray-400 text-sm mb-4">Start a conversation about your data</p>
            <div className="flex flex-wrap gap-2 justify-center">
              {SUGGESTIONS.map((s) => (
                <button
                  key={s}
                  onClick={() => setInput(s)}
                  className="text-xs bg-gray-100 hover:bg-brand-50 hover:text-brand-700 text-gray-600 px-3 py-1.5 rounded-full transition"
                >
                  {s}
                </button>
              ))}
            </div>
          </div>
        )}

        {displayMessages.map((msg, i) => (
          <div
            key={i}
            className={`flex flex-col ${msg.role === "user" ? "items-end" : "items-start"}`}
          >
            <div
              className={`max-w-[80%] rounded-2xl px-4 py-3 text-sm leading-relaxed ${
                msg.role === "user"
                  ? "bg-brand-600 text-white rounded-tr-sm"
                  : "bg-gray-100 text-gray-800 rounded-tl-sm"
              }`}
            >
              <p className="whitespace-pre-wrap">{msg.content}</p>
            </div>

            {/* Phase 1: show mode badge + timing for assistant messages */}
            {msg.role === "assistant" && msg.route && (
              <QueryModeBar
                route={msg.route}
                latencyMs={msg.latency_ms ?? 0}
                llmLatencyMs={msg.llm_latency_ms}
                fromCache={msg.from_cache}
              />
            )}
          </div>
        ))}

        {/* Typing indicator while waiting for response */}
        {mutation.isPending && (
          <div className="flex flex-col items-start">
            <div className="bg-gray-100 rounded-2xl rounded-tl-sm px-4 py-3">
              <div className="flex gap-1 items-center">
                {[0, 1, 2].map((i) => (
                  <div
                    key={i}
                    className="w-2 h-2 bg-gray-400 rounded-full animate-bounce"
                    style={{ animationDelay: `${i * 0.15}s` }}
                  />
                ))}
                <span className="text-xs text-gray-400 ml-2">thinking…</span>
              </div>
            </div>
          </div>
        )}

        {/* Day 14: Multi-agent coordination notice */}
        {coordinationNotice && (
          <div
            role="status"
            className={`rounded-lg border px-3 py-2 text-xs ${
              coordinationNotice.status === "conflict_flagged"
                ? "border-amber-200 bg-amber-50 text-amber-900"
                : "border-blue-200 bg-blue-50 text-blue-900"
            }`}
          >
            {coordinationNotice.status === "conflict_flagged"
              ? `Coordination notice: ${coordinationNotice.conflictsCount} cross-agent discrepancy flagged; deterministic metrics prioritized.`
              : "Partial coordination: one or more analysis branches were unavailable; healthy outputs preserved."}
          </div>
        )}

        {/* Day 12: Human-in-the-Loop approval gate banner */}
        {pendingApproval && (
          <ApprovalBanner
            threadId={pendingApproval.threadId}
            proposedAction={pendingApproval.proposedAction}
            isSubmitting={resumeMutation.isPending}
            onApprove={() =>
              resumeMutation.mutate({
                threadId: pendingApproval.threadId,
                decision: "approved",
              })
            }
            onReject={() =>
              resumeMutation.mutate({
                threadId: pendingApproval.threadId,
                decision: "rejected",
              })
            }
          />
        )}

        <div ref={bottomRef} />
      </div>

      {/* Input */}
      <div className="p-4 border-t border-gray-100">
        <div className="flex gap-2">
          <textarea
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={handleKeyDown}
            disabled={Boolean(pendingApproval)}
            placeholder={
              pendingApproval
                ? "Resolve the pending approval above to continue…"
                : "Ask about your dataset…"
            }
            rows={1}
            className="flex-1 resize-none border border-gray-300 rounded-xl px-4 py-2.5 text-sm focus:outline-none focus:ring-2 focus:ring-brand-500 disabled:bg-gray-50 disabled:text-gray-400"
          />
          <button
            onClick={handleSend}
            disabled={!input.trim() || mutation.isPending || Boolean(pendingApproval)}
            className="bg-brand-600 hover:bg-brand-500 text-white p-2.5 rounded-xl transition disabled:opacity-50"
            aria-label="Send message"
          >
            <Send size={18} />
          </button>
        </div>
        <p className="text-xs text-gray-400 mt-1.5 pl-1">
          Press Enter to send · Shift+Enter for new line
        </p>
      </div>
    </div>
  );
}
