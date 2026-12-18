"use client";

import { useEffect, useState } from "react";
import { fetchResearchMetrics, formatPercent } from "@/lib/api";
import type { ResearchMetricsResponse } from "@/lib/types";
import { CpuIcon, FlaskIcon, InfoIcon, LayersIcon, ShieldCheckIcon } from "@/components/Icons";

const PIPELINE_STEPS = [
  { step: "01", title: "Upload", desc: "JPG, PNG, or WEBP validated for type, integrity, and size." },
  { step: "02", title: "Preprocess", desc: "EXIF orientation fix, RGB convert, resize to 224×224, ImageNet normalization." },
  { step: "03", title: "CNN Inference", desc: "EfficientNet-B0 / ResNet-50 transfer-learned classifier outputs P(AI) and P(Real)." },
  { step: "04", title: "Grad-CAM", desc: "Final conv layer gradients highlight image regions driving the decision." },
  { step: "05", title: "Decision Band", desc: "Probabilistic thresholds emit Likely AI, Likely Real, or Inconclusive." },
  { step: "06", title: "History & Loop", desc: "Stores result, forensic cues, and user feedback in MongoDB or SQLite." },
];

export default function ResearchPage() {
  const [metricsRes, setMetricsRes] = useState<ResearchMetricsResponse | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    fetchResearchMetrics()
      .then((res) => setMetricsRes(res))
      .catch(() => setMetricsRes(null))
      .finally(() => setLoading(false));
  }, []);

  const m = metricsRes?.metrics;

  return (
    <div className="space-y-8">
      {/* Research Question Hero */}
      <section className="rounded-2xl border border-indigo-500/25 bg-gradient-to-br from-indigo-50 via-white to-cyan-50/70 p-6 shadow-xs dark:border-indigo-500/30 dark:from-indigo-950/40 dark:via-slate-900 dark:to-cyan-950/30 sm:p-8">
        <div className="inline-flex items-center gap-1.5 rounded-full bg-indigo-600/10 px-3 py-1 text-xs font-semibold text-indigo-700 dark:bg-cyan-500/15 dark:text-cyan-300">
          <FlaskIcon className="h-3.5 w-3.5" />
          Research Question
        </div>
        <h1 className="mt-3 max-w-4xl text-xl font-bold leading-snug tracking-tight text-slate-900 dark:text-white sm:text-2xl">
          &ldquo;How accurately can deep learning models distinguish between real photographs and AI-generated images across different image-generation models?&rdquo;
        </h1>
        <p className="mt-3 max-w-3xl text-sm leading-relaxed text-slate-600 dark:text-slate-300">
          Rather than acting as a black-box image uploader, VeriLens AI frames detection as a reproducible computer vision experiment emphasizing transfer learning, probability calibration (Expected Calibration Error), Grad-CAM visual explainability, and cross-generator generalization testing.
        </p>
      </section>

      {/* Architecture Pipeline */}
      <section className="space-y-4">
        <div className="flex items-center gap-2">
          <LayersIcon className="h-5 w-5 text-indigo-600 dark:text-cyan-400" />
          <h2 className="text-lg font-bold text-slate-900 dark:text-white">
            System Architecture &amp; Pipeline
          </h2>
        </div>
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-6">
          {PIPELINE_STEPS.map((s) => (
            <div
              key={s.step}
              className="rounded-2xl border border-slate-200 bg-white p-4 shadow-xs dark:border-slate-800 dark:bg-slate-900/70"
            >
              <span className="font-mono text-xs font-bold text-indigo-600 dark:text-cyan-400">
                {s.step}
              </span>
              <h3 className="mt-1.5 text-sm font-semibold text-slate-900 dark:text-slate-100">
                {s.title}
              </h3>
              <p className="mt-1 text-xs leading-relaxed text-slate-500 dark:text-slate-400">
                {s.desc}
              </p>
            </div>
          ))}
        </div>
      </section>

      {/* Live Training & Evaluation Metrics */}
      <section className="space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <CpuIcon className="h-5 w-5 text-indigo-600 dark:text-cyan-400" />
            <h2 className="text-lg font-bold text-slate-900 dark:text-white">
              Model Evaluation Benchmarks
            </h2>
          </div>
          {m && (
            <span className="rounded-full border border-emerald-500/30 bg-emerald-50 px-3 py-1 font-mono text-[11px] font-medium text-emerald-700 dark:bg-emerald-950/40 dark:text-emerald-300">
              {m.model_arch} · {m.dataset} · {m.test_samples} test images
            </span>
          )}
        </div>

        {loading ? (
          <div className="h-40 animate-pulse rounded-2xl border border-slate-200 bg-slate-100 dark:border-slate-800 dark:bg-slate-900" />
        ) : m ? (
          <div className="space-y-5">
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
              {[
                { label: "Accuracy", value: formatPercent(m.test_metrics.accuracy) },
                { label: "Precision", value: formatPercent(m.test_metrics.precision) },
                { label: "Recall", value: formatPercent(m.test_metrics.recall) },
                { label: "F1 Score", value: formatPercent(m.test_metrics.f1) },
                { label: "ROC-AUC", value: m.test_metrics.roc_auc.toFixed(4) },
                { label: "ECE (Calib.)", value: m.test_metrics.ece.toFixed(4) },
              ].map((stat) => (
                <div
                  key={stat.label}
                  className="rounded-2xl border border-slate-200 bg-white p-4 shadow-xs dark:border-slate-800 dark:bg-slate-900/70"
                >
                  <div className="text-[11px] font-medium uppercase tracking-wide text-slate-500 dark:text-slate-400">
                    {stat.label}
                  </div>
                  <div className="mt-1 font-mono text-xl font-bold text-indigo-600 dark:text-cyan-400">
                    {stat.value}
                  </div>
                </div>
              ))}
            </div>

            {/* Confusion Matrix + Cross-generator Table */}
            <div className="grid gap-4 lg:grid-cols-2">
              <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs dark:border-slate-800 dark:bg-slate-900/70">
                <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                  Test Confusion Matrix
                </h3>
                <div className="mt-4 grid grid-cols-3 gap-2 text-center text-xs">
                  <div />
                  <div className="font-semibold text-slate-500 dark:text-slate-400">Pred Real</div>
                  <div className="font-semibold text-slate-500 dark:text-slate-400">Pred AI</div>

                  <div className="flex items-center justify-end pr-2 font-semibold text-slate-500 dark:text-slate-400">
                    True Real
                  </div>
                  <div className="rounded-xl bg-emerald-500/15 py-4 font-mono text-lg font-bold text-emerald-700 dark:text-emerald-300">
                    {m.test_metrics.confusion_matrix[0]?.[0] ?? 0}
                  </div>
                  <div className="rounded-xl bg-rose-500/10 py-4 font-mono text-lg font-bold text-rose-700 dark:text-rose-300">
                    {m.test_metrics.confusion_matrix[0]?.[1] ?? 0}
                  </div>

                  <div className="flex items-center justify-end pr-2 font-semibold text-slate-500 dark:text-slate-400">
                    True AI
                  </div>
                  <div className="rounded-xl bg-amber-500/10 py-4 font-mono text-lg font-bold text-amber-700 dark:text-amber-300">
                    {m.test_metrics.confusion_matrix[1]?.[0] ?? 0}
                  </div>
                  <div className="rounded-xl bg-indigo-500/15 py-4 font-mono text-lg font-bold text-indigo-700 dark:text-cyan-300">
                    {m.test_metrics.confusion_matrix[1]?.[1] ?? 0}
                  </div>
                </div>
              </div>

              <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs dark:border-slate-800 dark:bg-slate-900/70">
                <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                  Cross-Generator Generalization
                </h3>
                {m.cross_generator_results.length === 0 ? (
                  <p className="mt-3 text-xs leading-relaxed text-slate-500 dark:text-slate-400">
                    No external generator benchmarks added yet. Run{" "}
                    <code className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[11px] dark:bg-slate-800">
                      python ml/evaluate.py --weights backend/weights/best_model.pt --eval-dir path/to/genimage_subset
                    </code>{" "}
                    to populate cross-generator rows.
                  </p>
                ) : (
                  <div className="mt-3 overflow-x-auto">
                    <table className="w-full text-left text-xs">
                      <thead className="border-b border-slate-200 text-slate-500 dark:border-slate-800 dark:text-slate-400">
                        <tr>
                          <th className="py-2 pr-3 font-medium">Generator</th>
                          <th className="py-2 pr-3 font-medium">Acc</th>
                          <th className="py-2 pr-3 font-medium">F1</th>
                          <th className="py-2 font-medium">AUC</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100 font-mono dark:divide-slate-800">
                        {m.cross_generator_results.map((row) => (
                          <tr key={row.generator}>
                            <td className="py-2 pr-3 font-sans font-medium text-slate-800 dark:text-slate-200">
                              {row.generator}
                            </td>
                            <td className="py-2 pr-3">{formatPercent(row.accuracy)}</td>
                            <td className="py-2 pr-3">{formatPercent(row.f1)}</td>
                            <td className="py-2">{row.roc_auc.toFixed(4)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            </div>
          </div>
        ) : (
          <div className="rounded-2xl border border-amber-500/30 bg-amber-50/70 p-6 dark:bg-amber-950/25">
            <div className="flex items-start gap-3">
              <InfoIcon className="mt-0.5 h-5 w-5 shrink-0 text-amber-600 dark:text-amber-400" />
              <div className="space-y-2 text-sm text-amber-950 dark:text-amber-100">
                <div className="font-semibold">Pending Training Run</div>
                <p className="text-xs leading-relaxed opacity-90">
                  No evaluation metrics file (<code className="font-mono">ml/outputs/metrics.json</code>) was found yet. To generate real benchmark figures without fabricating results, run the included Google Colab notebook or CLI script:
                </p>
                <pre className="overflow-x-auto rounded-xl bg-slate-950 p-3 font-mono text-[11px] text-cyan-200">
{`# Option 1: Open ml/cifake_efficientnet_gradcam.ipynb in Google Colab (free T4 GPU)
# Option 2: Train locally with PyTorch
python ml/train_cifake.py --data-dir path/to/cifake --arch efficientnet_b0 --epochs 8`}
                </pre>
                <p className="text-[11px] opacity-80">
                  Copy the generated <code>best_model.pt</code> into <code>backend/weights/</code> and <code>metrics.json</code> into <code>ml/outputs/</code> — this page updates automatically.
                </p>
              </div>
            </div>
          </div>
        )}
      </section>

      {/* Datasets & Limitations */}
      <section className="grid gap-4 lg:grid-cols-2">
        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs dark:border-slate-800 dark:bg-slate-900/70">
          <h2 className="text-base font-bold text-slate-900 dark:text-white">
            Recommended Research Datasets
          </h2>
          <div className="mt-4 space-y-3 text-xs leading-relaxed text-slate-600 dark:text-slate-300">
            <div className="rounded-xl border border-slate-100 bg-slate-50 p-3.5 dark:border-slate-800 dark:bg-slate-950/50">
              <div className="font-semibold text-slate-900 dark:text-slate-100">
                CIFAKE (Primary Training Set)
              </div>
              <p className="mt-1">
                120,000 images (60,000 real CIFAR-10 photographs + 60,000 Stable Diffusion v1.4 images). Fast to train and ideal for establishing baseline CNN metrics and Grad-CAM visualizations.
              </p>
            </div>
            <div className="rounded-xl border border-slate-100 bg-slate-50 p-3.5 dark:border-slate-800 dark:bg-slate-950/50">
              <div className="font-semibold text-slate-900 dark:text-slate-100">
                GenImage (Cross-Generator Benchmark)
              </div>
              <p className="mt-1">
                Multi-generator benchmark covering Midjourney, SDXL/SDv1.5, ADM, BigGAN, Glide, and Wukong — essential for testing whether a detector generalizes beyond its training generator.
              </p>
            </div>
          </div>
        </div>

        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs dark:border-slate-800 dark:bg-slate-900/70">
          <div className="flex items-center gap-2">
            <ShieldCheckIcon className="h-5 w-5 text-emerald-600 dark:text-emerald-400" />
            <h2 className="text-base font-bold text-slate-900 dark:text-white">
              Limitations &amp; Responsible Framing
            </h2>
          </div>
          <ul className="mt-3 space-y-2.5 text-xs leading-relaxed text-slate-600 dark:text-slate-300">
            <li>• <strong>Domain Shift:</strong> High accuracy on Stable Diffusion v1.4 (CIFAKE) does not guarantee the same accuracy on newer models like Flux or Midjourney v6.</li>
            <li>• <strong>Compression &amp; Edits:</strong> Social media resizing, heavy JPEG re-compression, screenshots, and beauty filters degrade high-frequency artifacts used by detectors.</li>
            <li>• <strong>Probabilistic Output:</strong> Confidence scores are estimates, not legal or journalistic proof. VeriLens AI intentionally uses <em>Likely AI-generated</em>, <em>Likely real</em>, and <em>Inconclusive</em>.</li>
            <li>• <strong>Future Scope:</strong> The modular <code className="font-mono">ImageDetector</code> interface allows extending the platform to frame-by-frame AI video detection in a future semester.</li>
          </ul>
        </div>
      </section>
    </div>
  );
}
