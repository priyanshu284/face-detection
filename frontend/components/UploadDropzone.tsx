"use client";

import { useCallback, useRef, useState } from "react";
import { formatBytes } from "@/lib/api";
import { SparklesIcon, UploadCloudIcon, XIcon } from "./Icons";

const ACCEPTED_TYPES = ["image/jpeg", "image/png", "image/webp"];
const MAX_SIZE_MB = 10;

interface UploadDropzoneProps {
  selectedFile: File | null;
  previewUrl: string | null;
  isAnalyzing: boolean;
  onSelectFile: (file: File | null) => void;
  onAnalyze: () => void;
}

export function UploadDropzone({
  selectedFile,
  previewUrl,
  isAnalyzing,
  onSelectFile,
  onAnalyze,
}: UploadDropzoneProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [dragging, setDragging] = useState(false);
  const [validationError, setValidationError] = useState<string | null>(null);

  const validateAndSet = useCallback(
    (file: File) => {
      setValidationError(null);
      if (!ACCEPTED_TYPES.includes(file.type)) {
        setValidationError("Unsupported format. Please choose a JPG, PNG, or WEBP image.");
        return;
      }
      if (file.size > MAX_SIZE_MB * 1024 * 1024) {
        setValidationError(`File exceeds ${MAX_SIZE_MB} MB limit.`);
        return;
      }
      onSelectFile(file);
    },
    [onSelectFile]
  );

  const handleDrop = useCallback(
    (e: React.DragEvent<HTMLDivElement>) => {
      e.preventDefault();
      setDragging(false);
      const file = e.dataTransfer.files?.[0];
      if (file) validateAndSet(file);
    },
    [validateAndSet]
  );

  return (
    <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs dark:border-slate-800 dark:bg-slate-900/70">
      <div className="mb-3 flex items-center justify-between">
        <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
          1. Upload Image
        </h2>
        <span className="font-mono text-[11px] text-slate-500 dark:text-slate-400">
          JPG · PNG · WEBP (≤{MAX_SIZE_MB} MB)
        </span>
      </div>

      <input
        ref={inputRef}
        type="file"
        accept=".jpg,.jpeg,.png,.webp,image/jpeg,image/png,image/webp"
        className="hidden"
        onChange={(e) => {
          const file = e.target.files?.[0];
          if (file) validateAndSet(file);
        }}
      />

      {!previewUrl || !selectedFile ? (
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={handleDrop}
          onClick={() => inputRef.current?.click()}
          role="button"
          tabIndex={0}
          onKeyDown={(e) => {
            if (e.key === "Enter" || e.key === " ") inputRef.current?.click();
          }}
          className={`flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed px-6 py-12 text-center transition-all ${
            dragging
              ? "border-indigo-500 bg-indigo-50/70 dark:bg-indigo-950/30"
              : "border-slate-300 bg-slate-50/70 hover:border-indigo-400 hover:bg-indigo-50/30 dark:border-slate-700 dark:bg-slate-950/40 dark:hover:border-indigo-500/70"
          }`}
        >
          <div className="mb-3 flex h-12 w-12 items-center justify-center rounded-2xl bg-indigo-600/10 text-indigo-600 dark:bg-cyan-500/15 dark:text-cyan-300">
            <UploadCloudIcon className="h-6 w-6" />
          </div>
          <p className="text-sm font-medium text-slate-900 dark:text-slate-100">
            Drop an image here, or <span className="text-indigo-600 dark:text-cyan-400">browse files</span>
          </p>
          <p className="mt-1.5 max-w-xs text-xs text-slate-500 dark:text-slate-400">
            Processed locally by the FastAPI pipeline. EXIF orientation is auto-corrected and resized to 224×224 for inference.
          </p>
        </div>
      ) : (
        <div className="space-y-4">
          <div className="relative overflow-hidden rounded-xl border border-slate-200 bg-slate-950 dark:border-slate-800">
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img
              src={previewUrl}
              alt="Selected upload preview"
              className="max-h-72 w-full object-contain"
            />
            <button
              type="button"
              onClick={() => {
                setValidationError(null);
                onSelectFile(null);
                if (inputRef.current) inputRef.current.value = "";
              }}
              aria-label="Remove selected image"
              className="absolute right-2.5 top-2.5 flex h-8 w-8 items-center justify-center rounded-full bg-slate-900/80 text-white backdrop-blur-xs transition hover:bg-rose-600"
            >
              <XIcon className="h-4 w-4" />
            </button>
          </div>

          <div className="flex items-center justify-between gap-2 rounded-lg bg-slate-50 px-3 py-2 text-xs dark:bg-slate-800/60">
            <span className="truncate font-medium text-slate-800 dark:text-slate-200">
              {selectedFile.name}
            </span>
            <span className="shrink-0 font-mono text-slate-500 dark:text-slate-400">
              {formatBytes(selectedFile.size)}
            </span>
          </div>
        </div>
      )}

      {validationError && (
        <p className="mt-3 rounded-lg border border-rose-500/30 bg-rose-50 px-3 py-2 text-xs text-rose-700 dark:bg-rose-950/40 dark:text-rose-300">
          {validationError}
        </p>
      )}

      <div className="mt-4 flex items-center gap-2.5">
        <button
          type="button"
          disabled={!selectedFile || isAnalyzing}
          onClick={onAnalyze}
          className="flex flex-1 items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-indigo-600 to-cyan-600 px-4 py-2.5 text-sm font-semibold text-white shadow-xs transition hover:from-indigo-500 hover:to-cyan-500 disabled:cursor-not-allowed disabled:opacity-45"
        >
          {isAnalyzing ? (
            <>
              <span className="h-4 w-4 animate-spin rounded-full border-2 border-white/40 border-t-white" />
              <span>Analyzing Patterns…</span>
            </>
          ) : (
            <>
              <SparklesIcon className="h-4 w-4" />
              <span>Run Detection &amp; Explain</span>
            </>
          )}
        </button>

        {selectedFile && !isAnalyzing && (
          <button
            type="button"
            onClick={() => inputRef.current?.click()}
            className="rounded-xl border border-slate-200 px-3.5 py-2.5 text-sm font-medium text-slate-700 transition hover:bg-slate-50 dark:border-slate-700 dark:text-slate-200 dark:hover:bg-slate-800"
          >
            Replace
          </button>
        )}
      </div>

      <div className="mt-5 grid grid-cols-3 gap-2 border-t border-slate-100 pt-4 text-[11px] dark:border-slate-800">
        <div className="rounded-lg bg-slate-50 p-2.5 dark:bg-slate-950/50">
          <div className="font-semibold text-slate-700 dark:text-slate-200">Preprocess</div>
          <div className="mt-0.5 text-slate-500 dark:text-slate-400">224×224 ImageNet norm</div>
        </div>
        <div className="rounded-lg bg-slate-50 p-2.5 dark:bg-slate-950/50">
          <div className="font-semibold text-slate-700 dark:text-slate-200">Analyze</div>
          <div className="mt-0.5 text-slate-500 dark:text-slate-400">CNN + 5 forensic cues</div>
        </div>
        <div className="rounded-lg bg-slate-50 p-2.5 dark:bg-slate-950/50">
          <div className="font-semibold text-slate-700 dark:text-slate-200">Explain</div>
          <div className="mt-0.5 text-slate-500 dark:text-slate-400">Grad-CAM / Saliency</div>
        </div>
      </div>
    </div>
  );
}
