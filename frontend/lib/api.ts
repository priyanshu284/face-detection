import type {
  DetectionResult,
  FeedbackLabel,
  HealthResponse,
  HistoryItem,
  HistoryListResponse,
  ResearchMetricsResponse,
  StatsResponse,
} from "./types";

export const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_URL?.replace(/\/$/, "") || "http://127.0.0.1:8000";

async function parseErrorMessage(res: Response): Promise<string> {
  try {
    const data = await res.json();
    if (typeof data?.detail === "string") return data.detail;
    if (typeof data?.message === "string") return data.message;
  } catch {
    // ignore JSON parse failure
  }
  return `Request failed with status ${res.status}`;
}

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch(`${API_BASE_URL}/api/health`, { cache: "no-store" });
  if (!res.ok) throw new Error(await parseErrorMessage(res));
  return res.json();
}

export async function detectImage(file: File): Promise<DetectionResult> {
  const formData = new FormData();
  formData.append("file", file);
  const res = await fetch(`${API_BASE_URL}/api/detect`, {
    method: "POST",
    body: formData,
  });
  if (!res.ok) throw new Error(await parseErrorMessage(res));
  return res.json();
}

export async function fetchHistory(params: {
  page?: number;
  pageSize?: number;
  verdict?: string;
  search?: string;
}): Promise<HistoryListResponse> {
  const query = new URLSearchParams();
  query.set("page", String(params.page ?? 1));
  query.set("page_size", String(params.pageSize ?? 12));
  if (params.verdict && params.verdict !== "all") query.set("verdict", params.verdict);
  if (params.search?.trim()) query.set("search", params.search.trim());

  const res = await fetch(`${API_BASE_URL}/api/history?${query.toString()}`, {
    cache: "no-store",
  });
  if (!res.ok) throw new Error(await parseErrorMessage(res));
  return res.json();
}

export async function fetchStats(): Promise<StatsResponse> {
  const res = await fetch(`${API_BASE_URL}/api/stats`, { cache: "no-store" });
  if (!res.ok) throw new Error(await parseErrorMessage(res));
  return res.json();
}

export async function submitFeedback(
  recordId: string,
  feedback: FeedbackLabel
): Promise<HistoryItem> {
  const res = await fetch(`${API_BASE_URL}/api/history/${recordId}/feedback`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ feedback }),
  });
  if (!res.ok) throw new Error(await parseErrorMessage(res));
  return res.json();
}

export async function deleteHistoryRecord(recordId: string): Promise<void> {
  const res = await fetch(`${API_BASE_URL}/api/history/${recordId}`, {
    method: "DELETE",
  });
  if (!res.ok) throw new Error(await parseErrorMessage(res));
}

export async function clearAllHistory(): Promise<{ deleted_count: number }> {
  const res = await fetch(`${API_BASE_URL}/api/history`, { method: "DELETE" });
  if (!res.ok) throw new Error(await parseErrorMessage(res));
  return res.json();
}

export async function fetchResearchMetrics(): Promise<ResearchMetricsResponse> {
  const res = await fetch(`${API_BASE_URL}/api/research/metrics`, {
    cache: "no-store",
  });
  if (!res.ok) throw new Error(await parseErrorMessage(res));
  return res.json();
}

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function formatPercent(val: number, digits = 1): string {
  return `${(val * 100).toFixed(digits)}%`;
}

export function formatDateTime(iso: string): string {
  try {
    return new Intl.DateTimeFormat("en-IN", {
      dateStyle: "medium",
      timeStyle: "short",
    }).format(new Date(iso));
  } catch {
    return iso;
  }
}
