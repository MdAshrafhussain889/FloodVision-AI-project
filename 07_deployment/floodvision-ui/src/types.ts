export interface ClassificationResult {
  is_flood: boolean
  flood_probability: number
  non_flood_probability: number
  confidence: number
  entropy: number
  time_ms: number
}

export interface SegmentationResult {
  water_coverage_pct: number
  water_pixels: number
  total_pixels: number
  max_sigmoid: number
  overlay_image_b64: string
  time_ms: number
}

export interface Person {
  bbox: number[]
  detector_confidence: number
  is_victim: boolean
  victim_probability: number
  water_overlap: number
  person_size: number
  risk_score: number
  priority: 'CRITICAL' | 'HIGH' | 'MEDIUM' | 'LOW'
}

export interface DetectionResult {
  total_detections: number
  victims: number
  safe: number
  avg_confidence: number
  persons: Person[]
  annotated_image_b64: string
  time_ms: number
}

export interface PrioritizationResult {
  ranked_persons: Person[]
}

export interface InferenceResult {
  classification: ClassificationResult
  segmentation?: SegmentationResult
  detection?: DetectionResult
  prioritization?: PrioritizationResult
  times: Record<string, number>
  total_time_ms: number
  image_width: number
  image_height: number
}

export interface HealthResponse {
  status: string
  device: string
  models: Record<string, boolean>
  models_loaded: string
}

export interface VideoFrameResult {
  frame_index: number
  timestamp_sec: number
  image_b64: string
  classification: ClassificationResult
  segmentation?: SegmentationResult
  detection?: DetectionResult
  prioritization?: PrioritizationResult
  times: Record<string, number>
  total_time_ms: number
}

export interface VideoInferenceResult {
  frames: VideoFrameResult[]
  total_frames: number
  processed_frames: number
  total_time_ms: number
  video_width: number
  video_height: number
  fps: number
}
