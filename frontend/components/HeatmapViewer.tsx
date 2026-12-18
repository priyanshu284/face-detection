"use client";

import { useState } from "react";
import type { HeatmapMethod } from "@/lib/types";
import { LayersIcon } from "./Icons";

type ViewMode = "overlay" | "heatmap" | "original";

interface HeatmapViewerProps {
  originalBase64: string;
  heatmapBase64: string;
  overlayBase64: string;
  heatmapMethod: HeatmapMethod;
}

export function HeatmapViewer({
  originalBase64,
  heatmapBase64,
  overlayBase64,
  heatmapMethod,
}: HeatmapViewerProps) {
  const [view, setView] = useState<ViewMode>("overlay");
  const [opacity, setOpacity] = useState(85);

  const methodTitle =
    heatmapMethod === "grad_cam" ? "Grad-CAM Activation Map" : "Forensic Frequency Saliency Map";

  const tabs: { id: ViewMode; label: string }[] = [
    { id: "overlay", label: "Overlay" },
    { id: "heatmap", label: "Heatmap Only" },
    { id: "original", label: "Original" },
  ];

  return (
    <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-xs dark:border-slate-800 dark:bg-slate-900/70">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <LayersIcon className="h-4 w-4 text-indigo-600 dark:text-cyan-400" />
          <span className="text-sm font-semibold text-slate-900 dark:text-slate-100">
            Explainability View
          </span>
          <span className="rounded-full border border-slate-200 bg-slate-100 px-2 py-0.5 font-mono text-[10px] font-medium text-slate-600 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300">
            {methodTitle}
          </span>
        </div>

        <div className="inline-flex rounded-lg border border-slate-200 bg-slate-100 p-0.5 dark:border-slate-700 dark:bg-slate-950">
          {tabs.map((tab) => (
            <button
              key={tab.id}
              type="button"
              onClick={() => setView(tab.id)}
              className={`rounded-md px-2.5 py-1 text-xs font-medium transition ${
                view === tab.id
                  ? "bg-white text-indigo-600 shadow-xs dark:bg-slate-800 dark:text-cyan-300"
                  : "text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200"
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>
      </div>

      <div className="relative overflow-hidden rounded-xl border border-slate-200 bg-slate-950 dark:border-slate-800">
        {view === "overlay" ? (
          <div className="relative flex min-h-64 items-center justify-center">
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img
              src={originalBase64}
              alt="Original image"
              className="max-h-96 w-full object-contain"
            />
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img
              src={overlayBase64}
              alt="Heatmap overlay"
              style={{ opacity: opacity / 100 }}
              className="absolute inset-0 m-auto max-h-96 w-full object-contain transition-opacity duration-150"
            />
          </div>
        ) : (
          <div className="flex min-h-64 items-center justify-center">
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img
              src={view === "heatmap" ? heatmapBase64 : originalBase64}
              alt={view === "heatmap" ? methodTitle : "Original uploaded image"}
              className="max-h-96 w-full object-contain"
            />
          </div>
        )}
      </div>

      <div className="mt-3 flex flex-wrap items-center justify-between gap-3 text-xs text-slate-500 dark:text-slate-400">
        <div className="flex items-center gap-2">
          <span>Low influence</span>
          <span className="h-2 w-24 rounded-full bg-gradient-to-r from-blue-600 via-emerald-400 via-yellow-400 to-red-500" />
          <span>High influence</span>
        </div>

        {view === "overlay" && (
          <label className="flex items-center gap-2">
            <span>Overlay strength</span>
            <input
              type="range"
              min={15}
              max={100}
              value={opacity}
              onChange={(e) => setOpacity(Number(e.target.value))}
              className="h-1.5 w-24 cursor-pointer accent-indigo-600 dark:accent-cyan-400"
            />
            <span className="w-8 font-mono text-[11px]">{opacity}%</span>
          </label>
        )}
      </div>
    </div>
  );
}
