export type VerdictLabel = "likely_ai_generated" | "likely_real" | "inconclusive";
export type ConfidenceBand = "high" | "moderate" | "low";
export type InferenceMode =
  | "fine_tuned_pytorch"
  | "pretrained_backbone_only"
  | "forensic_fallback";
export type HeatmapMethod = "grad_cam" | "forensic_frequency_map";
export type FeedbackLabel = "correct" | "incorrect" | "uncertain";

export interface ImageMetadata {
  filename: string;
  content_type: string;
  file_size_bytes: number;
  width: number;
  height: number;
  aspect_ratio: number;
  format: string;
  color_mode: string;
  sha256: string;
  has_exif: boolean;
  exif_summary: Record<string, string>;
}

export interface ForensicSignal {
  name: string;
  score: number;
  raw_value: string;
  interpretation: string;
}

export interface ModelInfo {
  architecture: string;
  inference_mode: InferenceMode;
  mode_label: string;
  heatmap_method: HeatmapMethod;
  weights_loaded: boolean;
  device: string;
  input_size: number;
  ai_threshold: number;
  real_threshold: number;
}

export interface DetectionResult {
  id: string;
  media_type: "image";
  created_at: string;
  verdict: VerdictLabel;
  verdict_label: string;
  confidence_score: number;
  confidence_band: ConfidenceBand;
  probabilities: {
    ai_generated: number;
    real: number;
  };
  explanation: string;
  limitations_note: string;
  latency_ms: number;
  metadata: ImageMetadata;
  forensic_signals: ForensicSignal[];
  model_info: ModelInfo;
  thumbnail_base64: string;
  original_preview_base64: string;
  heatmap_base64: string;
  overlay_base64: string;
  user_feedback: FeedbackLabel | null;
  storage_backend: string;
}

export interface HistoryItem {
  id: string;
  media_type: "image";
  created_at: string;
  filename: string;
  verdict: VerdictLabel;
  verdict_label: string;
  confidence_score: number;
  confidence_band: ConfidenceBand;
  probabilities: {
    ai_generated: number;
    real: number;
  };
  explanation: string;
  latency_ms: number;
  width: number;
  height: number;
  format: string;
  file_size_bytes: number;
  sha256: string;
  has_exif: boolean;
  model_arch: string;
  inference_mode: InferenceMode;
  heatmap_method: HeatmapMethod;
  thumbnail_base64: string;
  user_feedback: FeedbackLabel | null;
  forensic_signals: ForensicSignal[];
}

export interface HistoryListResponse {
  items: HistoryItem[];
  total: number;
  page: number;
  page_size: number;
  storage_backend: string;
}

export interface StatsResponse {
  total_scans: number;
  likely_ai_count: number;
  likely_real_count: number;
  inconclusive_count: number;
  average_confidence: number;
  average_latency_ms: number;
  feedback_counts: {
    correct: number;
    incorrect: number;
    uncertain: number;
  };
  storage_backend: string;
  model_mode: InferenceMode;
}

export interface HealthResponse {
  status: string;
  app_name: string;
  version: string;
  storage_backend: string;
  mongo_configured: boolean;
  pytorch_available: boolean;
  weights_loaded: boolean;
  model_arch: string;
  inference_mode: InferenceMode;
  heatmap_method: HeatmapMethod;
  device: string;
}

export interface CrossGeneratorMetric {
  generator: string;
  num_samples: number;
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  roc_auc: number;
  ece: number;
}

export interface ResearchMetricsPayload {
  model_arch: string;
  dataset: string;
  image_size: number;
  epochs: number;
  train_samples: number;
  val_samples: number;
  test_samples: number;
  device: string;
  training_minutes: number;
  completed_at?: string;
  test_metrics: {
    loss: number;
    accuracy: number;
    precision: number;
    recall: number;
    f1: number;
    roc_auc: number;
    ece: number;
    confusion_matrix: number[][];
    num_samples: number;
  };
  history: {
    train_loss: number[];
    val_loss: number[];
    train_acc: number[];
    val_acc: number[];
  };
  cross_generator_results: CrossGeneratorMetric[];
}

export interface ResearchMetricsResponse {
  trained: boolean;
  message: string;
  expected_path: string;
  metrics: ResearchMetricsPayload | null;
}
