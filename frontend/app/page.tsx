"use client";

import { useEffect, useState } from "react";
import { DisclaimerBanner } from "@/components/DisclaimerBanner";
import { FlaskIcon, LayersIcon, ScanEyeIcon, ShieldCheckIcon } from "@/components/Icons";
import { ResultDashboard } from "@/components/ResultDashboard";
import { UploadDropzone } from "@/components/UploadDropzone";
import { detectImage } from "@/lib/api";
import type { DetectionResult, FeedbackLabel } from "@/lib/types";
import Link from "next/link";

export default function DetectorPage() {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<DetectionResult | null>(null);

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  const handleSelectFile = (file: File | null) => {
    setSelectedFile(file);
    setError(null);
    setPreviewUrl((prev) => {
      if (prev) URL.revokeObjectURL(prev);
      return file ? URL.createObjectURL(file) : null;
    });
    if (!file) setResult(null);
  };

  const handleAnalyze = async () => {
    if (!selectedFile) return;
    setIsAnalyzing(true);
    setError(null);
    try {
      const response = await detectImage(selectedFile);
      setResult(response);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Could not reach the detection backend. Make sure FastAPI is running on port 8000."
      );
    } finally {
      setIsAnalyzing(false);
    }
  };

  const handleFeedbackUpdated = (feedback: FeedbackLabel) => {
    setResult((prev) => (prev ? { ...prev, user_feedback: feedback } : prev));
  };

  return (
    <div className="space-y-6">
      {/* Compact Hero Header */}
      <div className="flex flex-col justify-between gap-4 border-b border-slate-200/80 pb-5 dark:border-slate-800/80 md:flex-row md:items-end">
        <div>
          <span className="inline-flex items-center gap-1.5 rounded-full border border-indigo-500/20 bg-indigo-50 px-2.5 py-0.5 text-[11px] font-semibold text-indigo-700 dark:bg-indigo-950/50 dark:text-cyan-300">
            <FlaskIcon className="h-3.5 w-3.5" />
            BCA AI/ML Semester Research Project
          </span>
          <h1 className="mt-2.5 text-2xl font-bold tracking-tight text-slate-900 dark:text-white sm:text-3xl">
            AI-Generated Image Detector
          </h1>
          <p className="mt-1.5 max-w-2xl text-sm text-slate-600 dark:text-slate-400">
            Upload a JPG, PNG, or WEBP image to estimate whether it is likely AI-generated or a real photograph using deep visual patterns, forensic signal analysis, and explainable activation heatmaps.
          </p>
        </div>

        <Link
          href="/research"
          className="inline-flex shrink-0 items-center gap-1.5 rounded-xl border border-slate-200 bg-white px-3.5 py-2 text-xs font-semibold text-slate-700 shadow-xs transition hover:border-indigo-300 hover:text-indigo-600 dark:border-slate-800 dark:bg-slate-900 dark:text-slate-200 dark:hover:border-cyan-500/50 dark:hover:text-cyan-300"
        >
          <FlaskIcon className="h-4 w-4" />
          <span>View Methodology &amp; Metrics</span>
        </Link>
      </div>

      {/* Main Workspace Grid */}
      <div className="grid items-start gap-6 lg:grid-cols-12">
        <div className="space-y-4 lg:col-span-5">
          <UploadDropzone
            selectedFile={selectedFile}
            previewUrl={previewUrl}
            isAnalyzing={isAnalyzing}
            onSelectFile={handleSelectFile}
            onAnalyze={handleAnalyze}
          />

          {error && (
            <div className="rounded-xl border border-rose-500/30 bg-rose-50 p-4 text-xs leading-relaxed text-rose-800 dark:bg-rose-950/40 dark:text-rose-200">
              <div className="font-semibold">Detection Error</div>
              <p className="mt-1">{error}</p>
            </div>
          )}
        </div>

        <div className="lg:col-span-7">
          {result ? (
            <ResultDashboard
              result={result}
              onFeedbackUpdated={handleFeedbackUpdated}
            />
          ) : (
            <div className="space-y-4">
              <DisclaimerBanner />

              <div className="rounded-2xl border border-dashed border-slate-300 bg-white/80 p-8 text-center dark:border-slate-700/80 dark:bg-slate-900/50">
                <div className="mx-auto mb-4 flex h-14 w-14 items-center justify-center rounded-2xl bg-gradient-to-br from-indigo-600/10 to-cyan-500/10 text-indigo-600 dark:text-cyan-300">
                  <ScanEyeIcon className="h-7 w-7" />
                </div>
                <h2 className="text-base font-semibold text-slate-900 dark:text-slate-100">
                  Ready to inspect an image
                </h2>
                <p className="mx-auto mt-1.5 max-w-md text-xs leading-relaxed text-slate-500 dark:text-slate-400">
                  Select an image on the left and click <strong>Run Detection &amp; Explain</strong>. You&apos;ll receive a probabilistic verdict, confidence split, interactive heatmap overlay, and forensic signal breakdown.
                </p>

                <div className="mt-6 grid gap-3 text-left sm:grid-cols-3">
                  <div className="rounded-xl border border-slate-200/80 bg-slate-50/80 p-3.5 dark:border-slate-800 dark:bg-slate-950/50">
                    <ShieldCheckIcon className="h-4 w-4 text-emerald-600 dark:text-emerald-400" />
                    <div className="mt-2 text-xs font-semibold text-slate-800 dark:text-slate-200">
                      Probabilistic Verdicts
                    </div>
                    <p className="mt-1 text-[11px] leading-relaxed text-slate-500 dark:text-slate-400">
                      Never claims absolute certainty. Separates likely AI, likely real, and inconclusive bands.
                    </p>
                  </div>
                  <div className="rounded-xl border border-slate-200/80 bg-slate-50/80 p-3.5 dark:border-slate-800 dark:bg-slate-950/50">
                    <LayersIcon className="h-4 w-4 text-indigo-600 dark:text-cyan-400" />
                    <div className="mt-2 text-xs font-semibold text-slate-800 dark:text-slate-200">
                      Grad-CAM Heatmaps
                    </div>
                    <p className="mt-1 text-[11px] leading-relaxed text-slate-500 dark:text-slate-400">
                      Highlights visual regions influencing model predictions with adjustable overlay strength.
                    </p>
                  </div>
                  <div className="rounded-xl border border-slate-200/80 bg-slate-50/80 p-3.5 dark:border-slate-800 dark:bg-slate-950/50">
                    <FlaskIcon className="h-4 w-4 text-amber-600 dark:text-amber-400" />
                    <div className="mt-2 text-xs font-semibold text-slate-800 dark:text-slate-200">
                      Research Tracking
                    </div>
                    <p className="mt-1 text-[11px] leading-relaxed text-slate-500 dark:text-slate-400">
                      Logs every scan in MongoDB/SQLite history with user feedback to evaluate real-world accuracy.
                    </p>
                  </div>
                </div>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
