"use client";

import { useState } from "react";
import { formatBytes, formatPercent, submitFeedback } from "@/lib/api";
import type { DetectionResult, FeedbackLabel } from "@/lib/types";
import { DisclaimerBanner } from "./DisclaimerBanner";
import { HeatmapViewer } from "./HeatmapViewer";
import {
  CpuIcon,
  DatabaseIcon,
  HelpCircleIcon,
  ShieldAlertIcon,
  ShieldCheckIcon,
} from "./Icons";

interface ResultDashboardProps {
  result: DetectionResult;
  onFeedbackUpdated: (feedback: FeedbackLabel) => void;
}

export function ResultDashboard({ result, onFeedbackUpdated }: ResultDashboardProps) {
  const [savingFeedback, setSavingFeedback] = useState(false);

  const aiPct = result.probabilities.ai_generated * 100;
  const realPct = result.probabilities.real * 100;

  const theme =
    result.verdict === "likely_ai_generated"
      ? {
          icon: ShieldAlertIcon,
          border: "border-rose-500/30",
          bg: "bg-gradient-to-br from-rose-50 to-orange-50/50 dark:from-rose-950/40 dark:to-slate-900",
          text: "text-rose-700 dark:text-rose-300",
          pill: "bg-rose-600 text-white",
          ring: "bg-rose-500/15 text-rose-600 dark:text-rose-300",
        }
      : result.verdict === "likely_real"
        ? {
            icon: ShieldCheckIcon,
            border: "border-emerald-500/30",
            bg: "bg-gradient-to-br from-emerald-50 to-teal-50/50 dark:from-emerald-950/40 dark:to-slate-900",
            text: "text-emerald-700 dark:text-emerald-300",
            pill: "bg-emerald-600 text-white",
            ring: "bg-emerald-500/15 text-emerald-600 dark:text-emerald-300",
          }
        : {
            icon: HelpCircleIcon,
            border: "border-amber-500/30",
            bg: "bg-gradient-to-br from-amber-50 to-yellow-50/40 dark:from-amber-950/35 dark:to-slate-900",
            text: "text-amber-700 dark:text-amber-300",
            pill: "bg-amber-600 text-white",
            ring: "bg-amber-500/15 text-amber-600 dark:text-amber-300",
          };

  const VerdictIcon = theme.icon;

  const handleFeedback = async (choice: FeedbackLabel) => {
    setSavingFeedback(true);
    try {
      await submitFeedback(result.id, choice);
      onFeedbackUpdated(choice);
    } finally {
      setSavingFeedback(false);
    }
  };

  return (
    <div className="space-y-4">
      <DisclaimerBanner mode={result.model_info.inference_mode} />

      {/* Verdict Summary Card */}
      <div className={`rounded-2xl border p-5 shadow-xs ${theme.border} ${theme.bg}`}>
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="flex items-start gap-3.5">
            <div className={`flex h-12 w-12 shrink-0 items-center justify-center rounded-2xl ${theme.ring}`}>
              <VerdictIcon className="h-6 w-6" />
            </div>
            <div>
              <div className="flex flex-wrap items-center gap-2">
                <span className="text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
                  Detection Assessment
                </span>
                <span className={`rounded-full px-2.5 py-0.5 text-[11px] font-semibold capitalize ${theme.pill}`}>
                  {result.confidence_band} confidence
                </span>
              </div>
              <h2 className={`mt-1 text-2xl font-bold tracking-tight ${theme.text}`}>
                {result.verdict_label}
              </h2>
              <p className="mt-2 max-w-2xl text-sm leading-relaxed text-slate-700 dark:text-slate-300">
                {result.explanation}
              </p>
            </div>
          </div>

          <div className="rounded-xl border border-slate-200/80 bg-white/80 px-4 py-3 text-right dark:border-slate-700/70 dark:bg-slate-950/60">
            <div className="text-[11px] font-medium uppercase tracking-wide text-slate-500 dark:text-slate-400">
              Confidence
            </div>
            <div className={`font-mono text-2xl font-bold ${theme.text}`}>
              {formatPercent(result.confidence_score)}
            </div>
            <div className="font-mono text-[11px] text-slate-500 dark:text-slate-400">
              {result.latency_ms.toFixed(0)} ms
            </div>
          </div>
        </div>

        {/* Probability Split Bar */}
        <div className="mt-5">
          <div className="mb-1.5 flex items-center justify-between text-xs font-medium">
            <span className="text-rose-700 dark:text-rose-300">
              AI-generated likelihood: <strong className="font-mono">{aiPct.toFixed(1)}%</strong>
            </span>
            <span className="text-emerald-700 dark:text-emerald-300">
              Real photograph likelihood: <strong className="font-mono">{realPct.toFixed(1)}%</strong>
            </span>
          </div>
          <div className="flex h-3 w-full overflow-hidden rounded-full bg-slate-200 dark:bg-slate-800">
            <div
              className="h-full bg-gradient-to-r from-rose-500 to-orange-500 transition-all duration-500"
              style={{ width: `${aiPct}%` }}
            />
            <div
              className="h-full bg-gradient-to-r from-teal-500 to-emerald-500 transition-all duration-500"
              style={{ width: `${realPct}%` }}
            />
          </div>
          <div className="mt-1.5 flex items-center justify-between font-mono text-[10px] text-slate-500 dark:text-slate-400">
            <span>AI threshold ≥ {formatPercent(result.model_info.ai_threshold, 0)}</span>
            <span>Uncertainty band</span>
            <span>Real threshold ≤ {formatPercent(result.model_info.real_threshold, 0)}</span>
          </div>
        </div>
      </div>

      {/* Explainability Heatmap */}
      <HeatmapViewer
        originalBase64={result.original_preview_base64}
        heatmapBase64={result.heatmap_base64}
        overlayBase64={result.overlay_base64}
        heatmapMethod={result.model_info.heatmap_method}
      />

      {/* Forensic Signals + Image Metadata */}
      <div className="grid gap-4 lg:grid-cols-2">
        <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-xs dark:border-slate-800 dark:bg-slate-900/70">
          <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
            Forensic Signal Breakdown
          </h3>
          <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
            Higher scores lean toward synthetic artifacts; lower scores lean toward natural camera statistics.
          </p>
          <div className="mt-4 space-y-3.5">
            {result.forensic_signals.map((sig) => {
              const barColor =
                sig.score >= 0.62
                  ? "bg-rose-500"
                  : sig.score <= 0.40
                    ? "bg-emerald-500"
                    : "bg-amber-500";
              return (
                <div key={sig.name}>
                  <div className="mb-1 flex items-center justify-between gap-2 text-xs">
                    <span className="font-medium text-slate-800 dark:text-slate-200">{sig.name}</span>
                    <span className="font-mono text-[11px] text-slate-500 dark:text-slate-400">
                      {sig.raw_value} · {(sig.score * 100).toFixed(0)}
                    </span>
                  </div>
                  <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-200 dark:bg-slate-800">
                    <div
                      className={`h-full rounded-full ${barColor} transition-all duration-500`}
                      style={{ width: `${Math.round(sig.score * 100)}%` }}
                    />
                  </div>
                  <p className="mt-1 text-[11px] text-slate-500 dark:text-slate-400">
                    {sig.interpretation}
                  </p>
                </div>
              );
            })}
          </div>
        </div>

        <div className="space-y-4">
          <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-xs dark:border-slate-800 dark:bg-slate-900/70">
            <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
              Image &amp; Preprocessing Metadata
            </h3>
            <dl className="mt-3 grid grid-cols-2 gap-x-4 gap-y-2.5 text-xs">
              <div>
                <dt className="text-slate-500 dark:text-slate-400">Dimensions</dt>
                <dd className="font-mono font-medium text-slate-900 dark:text-slate-100">
                  {result.metadata.width} × {result.metadata.height} px
                </dd>
              </div>
              <div>
                <dt className="text-slate-500 dark:text-slate-400">Format / Mode</dt>
                <dd className="font-mono font-medium text-slate-900 dark:text-slate-100">
                  {result.metadata.format} · {result.metadata.color_mode}
                </dd>
              </div>
              <div>
                <dt className="text-slate-500 dark:text-slate-400">File Size</dt>
                <dd className="font-mono font-medium text-slate-900 dark:text-slate-100">
                  {formatBytes(result.metadata.file_size_bytes)}
                </dd>
              </div>
              <div>
                <dt className="text-slate-500 dark:text-slate-400">EXIF Metadata</dt>
                <dd className="font-medium text-slate-900 dark:text-slate-100">
                  {result.metadata.has_exif ? "Detected" : "Not present"}
                </dd>
              </div>
              <div className="col-span-2">
                <dt className="text-slate-500 dark:text-slate-400">SHA-256 Digest</dt>
                <dd className="truncate font-mono text-[11px] text-slate-700 dark:text-slate-300">
                  {result.metadata.sha256}
                </dd>
              </div>
            </dl>
          </div>

          <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-xs dark:border-slate-800 dark:bg-slate-900/70">
            <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
              Pipeline Context
            </h3>
            <div className="mt-3 space-y-2 text-xs text-slate-600 dark:text-slate-300">
              <div className="flex items-center gap-2">
                <CpuIcon className="h-4 w-4 text-indigo-500 dark:text-cyan-400" />
                <span>{result.model_info.mode_label}</span>
              </div>
              <div className="flex items-center gap-2">
                <DatabaseIcon className="h-4 w-4 text-indigo-500 dark:text-cyan-400" />
                <span>
                  Saved to <strong className="font-mono uppercase">{result.storage_backend}</strong> history
                </span>
              </div>
            </div>

            <div className="mt-4 border-t border-slate-100 pt-3.5 dark:border-slate-800">
              <div className="mb-2 text-xs font-medium text-slate-700 dark:text-slate-300">
                Research feedback — do you know this image&apos;s true origin?
              </div>
              <div className="flex flex-wrap gap-2">
                {(
                  [
                    { id: "correct", label: "Looks Correct" },
                    { id: "incorrect", label: "Looks Wrong" },
                    { id: "uncertain", label: "Not Sure" },
                  ] as const
                ).map((opt) => {
                  const selected = result.user_feedback === opt.id;
                  return (
                    <button
                      key={opt.id}
                      type="button"
                      disabled={savingFeedback}
                      onClick={() => handleFeedback(opt.id)}
                      className={`rounded-lg border px-3 py-1.5 text-xs font-medium transition ${
                        selected
                          ? "border-indigo-600 bg-indigo-600 text-white dark:border-cyan-500 dark:bg-cyan-500 dark:text-slate-950"
                          : "border-slate-200 bg-slate-50 text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-slate-700"
                      }`}
                    >
                      {opt.label}
                    </button>
                  );
                })}
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
