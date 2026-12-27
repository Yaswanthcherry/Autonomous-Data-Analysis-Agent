import axios from "axios";

const RAW_API_URL = (
  process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000"
).replace(/\/+$/, "");
const API_BASE = RAW_API_URL.endsWith("/api/v1")
  ? RAW_API_URL
  : `${RAW_API_URL}/api/v1`;

export const api = axios.create({
  baseURL: API_BASE,
  headers: { "Content-Type": "application/json" },
});

// Attach JWT token from localStorage
api.interceptors.request.use((config) => {
  if (typeof window !== "undefined") {
    const token = localStorage.getItem("access_token");
    if (token) config.headers.Authorization = `Bearer ${token}`;
  }
  return config;
});

// Auto-refresh on 401
api.interceptors.response.use(
  (res) => res,
  async (error) => {
    const original = error.config;
    if (error.response?.status === 401 && !original._retry) {
      original._retry = true;
      try {
        const refresh = localStorage.getItem("refresh_token");
        const { data } = await axios.post(`${API_BASE}/auth/refresh`, {
          refresh_token: refresh,
        });
        localStorage.setItem("access_token", data.access_token);
        localStorage.setItem("refresh_token", data.refresh_token);
        original.headers.Authorization = `Bearer ${data.access_token}`;
        return api(original);
      } catch {
        localStorage.clear();
        window.location.href = "/login";
      }
    }
    return Promise.reject(error);
  }
);

// ── Auth ──
export const authApi = {
  register: (data: { email: string; full_name: string; password: string }) =>
    api.post("/auth/register", data),
  login: (data: { email: string; password: string }) =>
    api.post("/auth/login", data),
  me: () => api.get("/auth/me"),
};

// ── Datasets ──
export const datasetsApi = {
  upload: (file: File) => {
    const form = new FormData();
    form.append("file", file);
    return api.post("/datasets/upload", form, {
      headers: { "Content-Type": "multipart/form-data" },
    });
  },
  list: () => api.get("/datasets/"),
  get: (id: string) => api.get(`/datasets/${id}`),
  delete: (id: string) => api.delete(`/datasets/${id}`),
};

// ── Analysis ──
export const analysisApi = {
  start: (datasetId: string) => api.post(`/analysis/${datasetId}/start`),
  status: (jobId: string) => api.get(`/analysis/${jobId}/status`),
  results: (jobId: string) => api.get(`/analysis/${jobId}/results`),
  charts: (jobId: string) => api.get(`/analysis/${jobId}/charts`),
  models: (jobId: string) => api.get(`/analysis/${jobId}/models`),
};

// ── Chat & HITL Approval ──
export interface ProposedAction {
  action_type: string;
  risk_category?: string;
  risk_level?: "high" | "medium" | "low" | string;
  description: string;
  target_columns?: string[];
  sensitive_columns?: string[];
  affected_rows_estimate?: number | null;
  creates_versioned_copy?: boolean;
  requested_prompt?: string;
}

export type CoordinationStatus = "complete" | "degraded_partial" | "conflict_flagged";

export type ParseMode =
  | "llm_structured"
  | "repaired_json"
  | "deterministic_fallback"
  | "short_circuit_degraded";

export interface GroundedMetric {
  metric_name: string;
  value: number | string;
  source_agent: "profiler" | "eda" | "anomaly" | "cleaner";
  column?: string | null;
}

export interface StructuredAnalyticsResponse {
  dataset_id: string;
  dataset_version?: string | null;
  coordination_status: CoordinationStatus;
  summary: string;
  grounded_metrics: GroundedMetric[];
  key_findings: string[];
  risk_warnings: string[];
  unavailable_analyses: string[];
  conflicts: Array<Record<string, unknown>>;
  confidence: number;
  requires_human_approval: boolean;
  parse_mode: ParseMode;
  repair_attempts: number;
}

export interface ChatResponse {
  role: "assistant" | "user";
  content: string;
  route: QueryRoute;
  from_cache: boolean;
  latency_ms: number;
  llm_latency_ms: number | null;
  status?: "completed" | "partial" | "pending_approval" | "rejected" | "abstained" | "failed";
  coordination_status?: CoordinationStatus;
  thread_id?: string | null;
  session_id?: string | null;
  proposed_action?: ProposedAction | null;
  dataset_version?: number;
  charts?: Array<{ title: string; chart_type: string; plotly_json: Record<string, unknown> }>;
  data?: Record<string, unknown> | null;
  agent_messages?: Array<Record<string, unknown>>;
  conflicts_detected?: Array<Record<string, unknown>>;
  contract_violations?: Array<Record<string, unknown>>;
  final_report?: Record<string, unknown> | null;
  structured_output?: StructuredAnalyticsResponse | null;
  output_validation_errors?: Array<Record<string, unknown>>;
}

export const chatApi = {
  send: (jobId: string, message: string, sessionId?: string) =>
    api.post<ChatResponse>(`/chat/${jobId}/message`, { message, session_id: sessionId }),
  resume: (jobId: string, threadId: string, decision: "approved" | "rejected") =>
    api.post<ChatResponse>(`/chat/${jobId}/resume`, { thread_id: threadId, decision }),
  history: (jobId: string) => api.get(`/chat/${jobId}/history`),
};

// ── Query (Phase 1: Query Router) ──
export type QueryRoute = "FAST_QUERY" | "ANALYSIS" | "DEEP_ANALYSIS";

export interface QueryResult {
  answer: string;
  route: QueryRoute;
  from_cache: boolean;
  requires_pipeline: boolean;
  latency_ms: number;
  llm_latency_ms: number | null;
  data: Record<string, unknown> | null;
  request_id: string | null;
  status?: "completed" | "pending_approval" | "rejected";
  thread_id?: string | null;
  session_id?: string | null;
  proposed_action?: ProposedAction | null;
  dataset_version?: number;
}

export const queryApi = {
  ask: (jobId: string, question: string, datasetId?: string, sessionId?: string) =>
    api.post<QueryResult>(`/query/${jobId}`, { question, dataset_id: datasetId, session_id: sessionId }),
  resume: (jobId: string, threadId: string, decision: "approved" | "rejected") =>
    api.post<QueryResult>(`/query/${jobId}/resume`, { thread_id: threadId, decision }),
};

// ── Reports ──
export const reportsApi = {
  get: (jobId: string) => api.get(`/reports/${jobId}`),
  downloadUrl: (jobId: string) =>
    `${API_BASE}/reports/${jobId}/download`,
};

// ── Users ──
export const usersApi = {
  me: () => api.get("/users/me"),
  updateMe: (data: { full_name?: string; password?: string }) =>
    api.patch("/users/me", data),
  list: () => api.get("/users/"),
  setRole: (userId: string, role: string) =>
    api.patch(`/users/${userId}/role?role=${role}`),
  deactivate: (userId: string) =>
    api.patch(`/users/${userId}/deactivate`),
};
