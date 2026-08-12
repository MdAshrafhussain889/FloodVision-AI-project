import type { InferenceResult, VideoInferenceResult } from './types'

interface ImageResultEntry {
  type: 'image'
  result: InferenceResult
  fileName: string
  imagePreview: string
}

interface VideoResultEntry {
  type: 'video'
  result: VideoInferenceResult
  fileName: string
}

type ResultEntry = ImageResultEntry | VideoResultEntry

const store = new Map<string, ResultEntry>()

export function storeResult(entry: ResultEntry): string {
  const id = Date.now().toString(36) + Math.random().toString(36).slice(2, 6)
  store.set(id, entry)
  if (store.size > 20) {
    const first = store.keys().next().value
    if (first) store.delete(first)
  }
  return id
}

export function getResult(id: string): ResultEntry | undefined {
  return store.get(id)
}
