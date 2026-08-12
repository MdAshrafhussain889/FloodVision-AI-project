import type { InferenceResult, HealthResponse, VideoInferenceResult } from './types'

const BASE = '/api'

export async function checkHealth(): Promise<HealthResponse> {
  const res = await fetch(`${BASE}/health`)
  if (!res.ok) throw new Error('API unavailable')
  return res.json()
}

export async function runInference(file: File): Promise<InferenceResult> {
  const form = new FormData()
  form.append('file', file)
  const res = await fetch(`${BASE}/inference`, { method: 'POST', body: form })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Inference failed' }))
    throw new Error(err.detail || 'Inference failed')
  }
  return res.json()
}

export async function runVideoInference(file: File): Promise<VideoInferenceResult> {
  const form = new FormData()
  form.append('file', file)
  const res = await fetch(`${BASE}/inference/video`, { method: 'POST', body: form })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Video inference failed' }))
    throw new Error(err.detail || 'Video inference failed')
  }
  return res.json()
}
