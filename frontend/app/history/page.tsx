"use client";

import { useCallback, useEffect, useState } from "react";
import {
  clearAllHistory,
  deleteHistoryRecord,
  fetchHistory,
  fetchStats,
  formatBytes,
  formatDateTime,
  formatPercent,
  submitFeedback,
} from "@/lib/api";
import type { FeedbackLabel, HistoryItem, StatsResponse, VerdictLabel } from "@/lib/types";
import {
  DatabaseIcon,
  HelpCircleIcon,
  SearchIcon,
  ShieldAlertIcon,
  ShieldCheckIcon,
  TrashIcon,
  XIcon,
} from "@/components/Icons";

function verdictMeta(verdict: VerdictLabel) {
  if (verdict === "likely_ai_generated") {
    return {
      icon: ShieldAlertIcon,
      cls: "bg-rose-500/10 text-rose-700 border-rose-500/25 dark:text-rose-300",
    };
  }
  if (verdict === "likely_real") {
    return {
      icon: ShieldCheckIcon,
      cls: "bg-emerald-500/10 text-emerald-700 border-emerald-500/25 dark:text-emerald-300",
    };
  }
  return {
    icon: HelpCircleIcon,
    cls: "bg-amber-500/10 text-amber-700 border-amber-500/25 dark:text-amber-300",
  };
}

export default function HistoryPage() {
  const [items, setItems] = useState<HistoryItem[]>([]);
  const [stats, setStats] = useState<StatsResponse | null>(null);
  const [total, setTotal] = useState(0);
  const [page, setPage] = useState(1);
  const [verdictFilter, setVerdictFilter] = useState("all");
  const [search, setSearch] = useState("");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [selectedItem, setSelectedItem] = useState<HistoryItem | null>(null);
  const pageSize = 12;

  const loadData = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [histRes, statsRes] = await Promise.all([
        fetchHistory({ page, pageSize, verdict: verdictFilter, search }),
        fetchStats(),
      ]);
      setItems(histRes.items);
      setTotal(histRes.total);
      setStats(statsRes);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Unable to load history. Check that the FastAPI backend is running."
      );
    } finally {
      setLoading(false);
    }
  }, [page, verdictFilter, search]);

  useEffect(() => {
    const timer = setTimeout(() => {
      void loadData();
    }, 150);
    return () => clearTimeout(timer);
  }, [loadData]);

  const handleDelete = async (id: string) => {
    await deleteHistoryRecord(id);
    if (selectedItem?.id === id) setSelectedItem(null);
    void loadData();
  };

  const handleClearAll = async () => {
    if (!window.confirm("Clear all detection history records? This cannot be undone.")) return;
    await clearAllHistory();
    setSelectedItem(null);
    setPage(1);
    void loadData();
  };

  const handleFeedback = async (id: string, feedback: FeedbackLabel) => {
    const updated = await submitFeedback(id, feedback);
    setItems((prev) => prev.map((it) => (it.id === id ? updated : it)));
    setSelectedItem((prev) => (prev && prev.id === id ? updated : prev));
    void loadData();
  };

  const totalPages = Math.max(1, Math.ceil(total / pageSize));

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-slate-200/80 pb-5 dark:border-slate-800/80">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900 dark:text-white">
            Detection History
          </h1>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
            Review past predictions, filter by verdict, and track research feedback labels.
          </p>
        </div>

        <div className="flex items-center gap-2">
          {stats && (
            <span className="inline-flex items-center gap-1.5 rounded-full border border-slate-200 bg-white px-3 py-1 font-mono text-[11px] font-medium text-slate-600 dark:border-slate-800 dark:bg-slate-900 dark:text-slate-300">
              <DatabaseIcon className="h-3.5 w-3.5 text-indigo-500 dark:text-cyan-400" />
              Storage: {stats.storage_backend.toUpperCase()}
            </span>
          )}
          {total > 0 && (
            <button
              type="button"
              onClick={handleClearAll}
              className="inline-flex items-center gap-1.5 rounded-lg border border-rose-500/30 bg-rose-50 px-3 py-1.5 text-xs font-medium text-rose-700 transition hover:bg-rose-100 dark:bg-rose-950/30 dark:text-rose-300 dark:hover:bg-rose-950/60"
            >
              <TrashIcon className="h-3.5 w-3.5" />
              Clear All
            </button>
          )}
        </div>
      </div>

      {/* Summary KPIs */}
      {stats && (
        <div className="grid grid-cols-2 gap-3 lg:grid-cols-5">
          {[
            { label: "Total Scans", value: String(stats.total_scans), accent: "text-slate-900 dark:text-white" },
            { label: "Likely AI", value: String(stats.likely_ai_count), accent: "text-rose-600 dark:text-rose-400" },
            { label: "Likely Real", value: String(stats.likely_real_count), accent: "text-emerald-600 dark:text-emerald-400" },
            { label: "Inconclusive", value: String(stats.inconclusive_count), accent: "text-amber-600 dark:text-amber-400" },
            {
              label: "Avg Confidence",
              value: stats.total_scans ? formatPercent(stats.average_confidence) : "—",
              accent: "text-indigo-600 dark:text-cyan-400",
            },
          ].map((kpi) => (
            <div
              key={kpi.label}
              className="rounded-2xl border border-slate-200 bg-white p-4 shadow-xs dark:border-slate-800 dark:bg-slate-900/70"
            >
              <div className="text-[11px] font-medium uppercase tracking-wider text-slate-500 dark:text-slate-400">
                {kpi.label}
              </div>
              <div className={`mt-1 font-mono text-2xl font-bold ${kpi.accent}`}>
                {kpi.value}
              </div>
            </div>
          ))}
        </div>
      )}

      {/* Search + Verdict Filter */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="relative w-full max-w-xs">
          <SearchIcon className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-400" />
          <input
            type="text"
            value={search}
            onChange={(e) => {
              setPage(1);
              setSearch(e.target.value);
            }}
            placeholder="Search filename…"
            className="w-full rounded-xl border border-slate-200 bg-white py-2 pl-9 pr-3 text-sm text-slate-900 outline-none focus:border-indigo-500 dark:border-slate-800 dark:bg-slate-900 dark:text-slate-100"
          />
        </div>

        <div className="flex flex-wrap gap-1.5">
          {[
            { id: "all", label: "All" },
            { id: "likely_ai_generated", label: "Likely AI" },
            { id: "likely_real", label: "Likely Real" },
            { id: "inconclusive", label: "Inconclusive" },
          ].map((tab) => (
            <button
              key={tab.id}
              type="button"
              onClick={() => {
                setPage(1);
                setVerdictFilter(tab.id);
              }}
              className={`rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                verdictFilter === tab.id
                  ? "bg-indigo-600 text-white dark:bg-cyan-500 dark:text-slate-950"
                  : "border border-slate-200 bg-white text-slate-600 hover:bg-slate-50 dark:border-slate-800 dark:bg-slate-900 dark:text-slate-300"
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>
      </div>

      {error && (
        <div className="rounded-xl border border-rose-500/30 bg-rose-50 p-4 text-xs text-rose-800 dark:bg-rose-950/30 dark:text-rose-200">
          {error}
        </div>
      )}

      {loading ? (
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {Array.from({ length: 6 }).map((_, idx) => (
            <div
              key={idx}
              className="h-44 animate-pulse rounded-2xl border border-slate-200 bg-slate-100 dark:border-slate-800 dark:bg-slate-900"
            />
          ))}
        </div>
      ) : items.length === 0 ? (
        <div className="rounded-2xl border border-dashed border-slate-300 bg-white p-12 text-center text-sm text-slate-500 dark:border-slate-700 dark:bg-slate-900/50 dark:text-slate-400">
          No detection records found. Upload an image on the Detector page to build your history.
        </div>
      ) : (
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {items.map((item) => {
            const vm = verdictMeta(item.verdict);
            const Icon = vm.icon;
            return (
              <div
                key={item.id}
                onClick={() => setSelectedItem(item)}
                className="group flex cursor-pointer flex-col overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-xs transition hover:border-indigo-400/70 dark:border-slate-800 dark:bg-slate-900/70 dark:hover:border-cyan-500/50"
              >
                <div className="flex gap-3.5 p-4">
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img
                    src={item.thumbnail_base64}
                    alt={item.filename}
                    className="h-20 w-20 shrink-0 rounded-xl border border-slate-200 object-cover dark:border-slate-700"
                  />
                  <div className="min-w-0 flex-1">
                    <div className="flex items-start justify-between gap-2">
                      <h3 className="truncate text-sm font-semibold text-slate-900 dark:text-slate-100">
                        {item.filename}
                      </h3>
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          void handleDelete(item.id);
                        }}
                        aria-label={`Delete ${item.filename}`}
                        className="rounded-md p-1 text-slate-400 transition hover:bg-rose-50 hover:text-rose-600 dark:hover:bg-rose-950/40"
                      >
                        <TrashIcon className="h-3.5 w-3.5" />
                      </button>
                    </div>
                    <div
                      className={`mt-1.5 inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[11px] font-medium ${vm.cls}`}
                    >
                      <Icon className="h-3 w-3" />
                      <span>{item.verdict_label}</span>
                    </div>
                    <div className="mt-2 font-mono text-xs text-slate-600 dark:text-slate-300">
                      {formatPercent(item.confidence_score)} confidence · {item.latency_ms.toFixed(0)} ms
                    </div>
                  </div>
                </div>

                <div className="flex items-center justify-between border-t border-slate-100 bg-slate-50/70 px-4 py-2 text-[11px] text-slate-500 dark:border-slate-800 dark:bg-slate-950/40 dark:text-slate-400">
                  <span>{formatDateTime(item.created_at)}</span>
                  <span className="font-mono uppercase">{item.format} · {item.width}×{item.height}</span>
                </div>
              </div>
            );
          })}
        </div>
      )}

      {/* Pagination */}
      {totalPages > 1 && (
        <div className="flex items-center justify-between pt-2 text-xs text-slate-600 dark:text-slate-400">
          <span>
            Page {page} of {totalPages} ({total} records)
          </span>
          <div className="flex gap-2">
            <button
              type="button"
              disabled={page <= 1}
              onClick={() => setPage((p) => Math.max(1, p - 1))}
              className="rounded-lg border border-slate-200 bg-white px-3 py-1.5 font-medium disabled:opacity-40 dark:border-slate-800 dark:bg-slate-900"
            >
              Previous
            </button>
            <button
              type="button"
              disabled={page >= totalPages}
              onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
              className="rounded-lg border border-slate-200 bg-white px-3 py-1.5 font-medium disabled:opacity-40 dark:border-slate-800 dark:bg-slate-900"
            >
              Next
            </button>
          </div>
        </div>
      )}

      {/* Detail Modal */}
      {selectedItem && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/70 p-4 backdrop-blur-xs"
          onClick={() => setSelectedItem(null)}
        >
          <div
            className="max-h-[90vh] w-full max-w-xl overflow-y-auto rounded-2xl border border-slate-200 bg-white p-6 shadow-xl dark:border-slate-800 dark:bg-slate-900"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-start justify-between gap-4">
              <div className="min-w-0">
                <h2 className="truncate text-lg font-bold text-slate-900 dark:text-white">
                  {selectedItem.filename}
                </h2>
                <p className="text-xs text-slate-500 dark:text-slate-400">
                  {formatDateTime(selectedItem.created_at)} · {selectedItem.model_arch} ({selectedItem.inference_mode})
                </p>
              </div>
              <button
                type="button"
                onClick={() => setSelectedItem(null)}
                className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-100 hover:text-slate-700 dark:hover:bg-slate-800"
              >
                <XIcon className="h-5 w-5" />
              </button>
            </div>

            <div className="mt-4 flex flex-col gap-4 sm:flex-row">
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img
                src={selectedItem.thumbnail_base64}
                alt={selectedItem.filename}
                className="h-36 w-36 shrink-0 rounded-xl border border-slate-200 object-cover dark:border-slate-700"
              />
              <div className="space-y-2 text-xs text-slate-600 dark:text-slate-300">
                <div className="text-base font-bold text-slate-900 dark:text-white">
                  {selectedItem.verdict_label} ({formatPercent(selectedItem.confidence_score)})
                </div>
                <p className="leading-relaxed">{selectedItem.explanation}</p>
                <div className="font-mono text-[11px] text-slate-500 dark:text-slate-400">
                  AI: {formatPercent(selectedItem.probabilities.ai_generated)} · Real:{" "}
                  {formatPercent(selectedItem.probabilities.real)} · {formatBytes(selectedItem.file_size_bytes)}
                </div>
              </div>
            </div>

            <div className="mt-5 border-t border-slate-100 pt-4 dark:border-slate-800">
              <div className="mb-2 text-xs font-medium text-slate-700 dark:text-slate-300">
                Update ground-truth feedback:
              </div>
              <div className="flex flex-wrap gap-2">
                {(
                  [
                    { id: "correct", label: "Looks Correct" },
                    { id: "incorrect", label: "Looks Wrong" },
                    { id: "uncertain", label: "Not Sure" },
                  ] as const
                ).map((opt) => (
                  <button
                    key={opt.id}
                    type="button"
                    onClick={() => void handleFeedback(selectedItem.id, opt.id)}
                    className={`rounded-lg border px-3 py-1.5 text-xs font-medium transition ${
                      selectedItem.user_feedback === opt.id
                        ? "border-indigo-600 bg-indigo-600 text-white dark:border-cyan-500 dark:bg-cyan-500 dark:text-slate-950"
                        : "border-slate-200 bg-slate-50 text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
                    }`}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
