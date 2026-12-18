import { InfoIcon } from "./Icons";
import type { InferenceMode } from "@/lib/types";

interface DisclaimerBannerProps {
  mode?: InferenceMode;
}

export function DisclaimerBanner({ mode }: DisclaimerBannerProps) {
  const isFallback = mode && mode !== "fine_tuned_pytorch";

  return (
    <div
      className={`flex items-start gap-3 rounded-xl border px-4 py-3 text-xs leading-relaxed ${
        isFallback
          ? "border-amber-500/30 bg-amber-50/90 text-amber-900 dark:bg-amber-950/30 dark:text-amber-200"
          : "border-indigo-500/20 bg-indigo-50/70 text-indigo-950 dark:bg-indigo-950/30 dark:text-indigo-200"
      }`}
    >
      <InfoIcon className="mt-0.5 h-4 w-4 shrink-0 opacity-80" />
      <div>
        <span className="font-semibold">Probabilistic Research Output: </span>
        {isFallback ? (
          <span>
            Fine-tuned model weights (<code className="font-mono text-[11px]">backend/weights/best_model.pt</code>) are not loaded yet, so predictions currently use the transparent forensic baseline. Train on CIFAKE via{" "}
            <code className="font-mono text-[11px]">ml/train_cifake.py</code> or the Colab notebook for full CNN + Grad-CAM accuracy.
          </span>
        ) : (
          <span>
            AI image detection is never 100% certain. Results are expressed as likelihoods (<em>Likely AI-generated</em>, <em>Likely real</em>, or <em>Inconclusive</em>) and should be interpreted alongside context and provenance.
          </span>
        )}
      </div>
    </div>
  );
}
