import { useState } from 'react'
import { motion } from 'framer-motion'
import {
  ArrowLeft, Clock, Film, AlertTriangle, CheckCircle,
  Users, Droplets,
} from 'lucide-react'
import type { VideoInferenceResult } from '../types'

interface VideoResultsPageProps {
  result: VideoInferenceResult
  fileName: string
  onBack: () => void
}

const fadeUp = { hidden: { opacity: 0, y: 16 }, visible: { opacity: 1, y: 0, transition: { duration: 0.4, ease: 'easeOut' as const } } }
const containerStagger = { visible: { transition: { staggerChildren: 0.06, delayChildren: 0.08 } } }

export function VideoResultsPage({ result, fileName, onBack }: VideoResultsPageProps) {
  const [selectedFrame, setSelectedFrame] = useState<number>(0)
  const [showFloodOnly, setShowFloodOnly] = useState(false)

  const frames = showFloodOnly
    ? result.frames.filter(f => f.classification.is_flood)
    : result.frames

  const current = frames[selectedFrame] || result.frames[0]

  const n_flood = result.frames.filter(f => f.classification.is_flood).length
  const n_total_detections = result.frames.reduce((s, f) => s + (f.detection?.total_detections || 0), 0)
  return (
    <main className="w-full max-w-[1400px] mx-auto p-3 sm:p-4 lg:p-8 overflow-x-hidden">
      <motion.div
        className="space-y-4 sm:space-y-6"
        initial="hidden"
        animate="visible"
        variants={containerStagger}
      >
        {/* Header */}
        <motion.div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3" variants={fadeUp}>
          <button onClick={onBack} className="flex items-center gap-2 text-sm text-gray-400 hover:text-gray-700 transition-colors self-start">
            <ArrowLeft size={16} /> Back
          </button>
          <div className="flex items-center gap-3 flex-wrap">
            <span className="text-xs text-gray-500 truncate max-w-[200px] sm:max-w-none">{fileName}</span>
          </div>
        </motion.div>

        {/* Summary stats */}
        <motion.div className="bg-white border border-gray-200 rounded-2xl p-4 sm:p-6 transition-all duration-300 hover:shadow-[0_8px_24px_rgba(0,0,0,0.06)]" variants={fadeUp}>
          <div className="flex items-center gap-2 mb-4">
            <Film className="text-blue-600" size={18} />
            <h2 className="text-lg font-semibold text-gray-900">Video Summary</h2>
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 sm:gap-4">
            <div>
              <p className="text-[11px] sm:text-xs text-gray-500">Duration</p>
              <p className="text-lg sm:text-xl font-bold text-gray-900">{(result.total_frames / result.fps).toFixed(1)}s</p>
            </div>
            <div>
              <p className="text-[11px] sm:text-xs text-gray-500">Frames Processed</p>
              <p className="text-lg sm:text-xl font-bold text-gray-900">{result.processed_frames}</p>
            </div>
            <div>
              <p className="text-[11px] sm:text-xs text-gray-500">Flood Frames</p>
              <p className="text-lg sm:text-xl font-bold text-orange-600">{n_flood}</p>
            </div>
            <div>
              <p className="text-[11px] sm:text-xs text-gray-500">Total Detections</p>
              <p className="text-lg sm:text-xl font-bold text-gray-900">{n_total_detections}</p>
            </div>
          </div>
          <div className="flex gap-3 mt-4">
            <span className="text-[10px] text-gray-400">{result.video_width}&times;{result.video_height}</span>
            <span className="text-[10px] text-gray-400">{result.fps.toFixed(1)} fps</span>
            <span className="text-[10px] text-gray-400">{result.total_time_ms} ms total</span>
          </div>
        </motion.div>

        {/* Filter toggle */}
        <motion.div className="flex items-center gap-3" variants={fadeUp}>
          <button
            onClick={() => { setShowFloodOnly(!showFloodOnly); setSelectedFrame(0) }}
            className={`text-xs px-3 py-1.5 rounded-lg transition-all ${
              showFloodOnly
                ? 'bg-orange-50 text-orange-700 border border-orange-300'
                : 'bg-gray-100 text-gray-500 border border-gray-300 hover:border-gray-400'
            }`}
          >
            {showFloodOnly ? 'Showing flood frames only' : 'Show all frames'}
          </button>
          <span className="text-xs text-gray-500">{frames.length} frames</span>
        </motion.div>

        {/* Frame timeline */}
        <motion.div className="bg-white border border-gray-200 rounded-2xl p-4 sm:p-6 transition-all duration-300 hover:shadow-[0_8px_24px_rgba(0,0,0,0.06)]" variants={fadeUp}>
          <div className="flex items-center gap-2 mb-4">
            <Clock className="text-blue-600" size={18} />
            <h2 className="text-lg font-semibold text-gray-900">Frame Timeline</h2>
          </div>
          <div className="flex gap-2 overflow-x-auto pb-2 scrollbar-thin">
            {frames.map((f, i) => {
              const isFlood = f.classification.is_flood
              return (
                <button
                  key={f.frame_index}
                  onClick={() => setSelectedFrame(i)}
                  className={`flex-shrink-0 w-24 rounded-lg overflow-hidden border-2 transition-all ${
                    i === selectedFrame
                      ? 'border-blue-400 ring-1 ring-blue-400/30'
                      : isFlood
                      ? 'border-orange-400'
                      : 'border-gray-200'
                  }`}
                >
                  <img
                    src={`data:image/png;base64,${f.image_b64}`}
                    alt={`Frame ${f.frame_index}`}
                    className="w-full h-16 object-cover"
                  />
                  <div className={`text-[9px] text-center py-0.5 font-medium ${
                    isFlood ? 'bg-orange-50 text-orange-700' : 'bg-gray-100 text-gray-500'
                  }`}>
                    {f.timestamp_sec}s
                  </div>
                </button>
              )
            })}
          </div>
        </motion.div>

        {/* Selected frame detail */}
        {current && (
          <motion.div className="bg-white border border-gray-200 rounded-2xl p-4 sm:p-6 transition-all duration-300 hover:shadow-[0_8px_24px_rgba(0,0,0,0.06)]" variants={fadeUp}>
            <div className="flex items-center gap-2 mb-3">
              <span className="text-xs text-gray-500">Frame at</span>
              <span className="text-sm font-bold text-gray-900">{current.timestamp_sec}s</span>
              {current.classification.is_flood ? (
                <span className="flex items-center gap-1 text-xs text-orange-700 bg-orange-50 px-2 py-0.5 rounded border border-orange-200">
                  <AlertTriangle size={12} /> FLOOD
                </span>
              ) : (
                <span className="flex items-center gap-1 text-xs text-emerald-700 bg-emerald-50 px-2 py-0.5 rounded border border-emerald-200">
                  <CheckCircle size={12} /> NON-FLOOD
                </span>
              )}
            </div>

            <div className="flex flex-col md:flex-row gap-4">
              <div className="flex-1 min-w-0">
                <div className="h-44 overflow-hidden rounded-lg border border-gray-200">
                  <img
                    src={`data:image/png;base64,${current.image_b64}`}
                    alt={`Frame ${current.frame_index}`}
                    className="w-full h-full object-cover"
                  />
                </div>
              </div>
              <div className="flex-1 min-w-0 space-y-3">
                <div>
                  <p className="text-[11px] text-gray-500">Flood Probability</p>
                  <p className="text-lg font-bold text-gray-900">{(current.classification.flood_probability * 100).toFixed(1)}%</p>
                </div>
                {current.segmentation && (
                  <>
                    <div className="flex items-center gap-1">
                      <Droplets size={14} className="text-blue-600" />
                      <p className="text-[11px] text-gray-500">Water Coverage: {current.segmentation.water_coverage_pct}%</p>
                    </div>
                    <div className="aspect-[16/9] overflow-hidden rounded-lg border border-blue-200">
                      <img
                        src={`data:image/png;base64,${current.segmentation.overlay_image_b64}`}
                        alt="Water overlay"
                        className="w-full h-full object-cover"
                      />
                    </div>
                  </>
                )}
                {current.detection && (
                  <div className="flex items-center gap-1">
                    <Users size={14} className="text-blue-600" />
                    <p className="text-[11px] text-gray-500">
                      {current.detection.total_detections} people ({current.detection.victims} victims)
                    </p>
                  </div>
                )}
                {current.detection && (
                  <div className="aspect-[16/9] overflow-hidden rounded-lg border border-red-200">
                    <img
                      src={`data:image/png;base64,${current.detection.annotated_image_b64}`}
                      alt="Detections"
                      className="w-full h-full object-cover"
                    />
                  </div>
                )}
                <p className="text-[10px] text-gray-400">{current.total_time_ms} ms</p>
              </div>
            </div>
          </motion.div>
        )}
      </motion.div>
    </main>
  )
}
