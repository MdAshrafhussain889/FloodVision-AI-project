import { useState, useRef, useCallback, useEffect } from 'react'
import { motion } from 'framer-motion'
import {
  Image as ImageIcon, Shield, ArrowRight,
  Camera, Video,
} from 'lucide-react'
import { LifecycleGraphic } from '../components/LifecycleGraphic'
import { runInference, runVideoInference } from '../api'
import type { InferenceResult, VideoInferenceResult } from '../types'

type SourceMode = 'image' | 'webcam' | 'video'

interface HomePageProps {
  onResult: (result: InferenceResult, fileName: string, imagePreview: string) => void
  onVideoResult: (result: VideoInferenceResult, fileName: string) => void
}

const fadeUp = { hidden: { opacity: 0, y: 15 }, visible: { opacity: 1, y: 0 } }

const tabs: { mode: SourceMode; label: string; icon: typeof ImageIcon }[] = [
  { mode: 'image', label: 'Upload Image', icon: ImageIcon },
  { mode: 'webcam', label: 'Webcam', icon: Camera },
  { mode: 'video', label: 'Video', icon: Video },
]

export function HomePage({ onResult, onVideoResult }: HomePageProps) {
  const [source, setSource] = useState<SourceMode>('image')
  const [dragOver, setDragOver] = useState(false)
  const [preview, setPreview] = useState<string | null>(null)
  const [file, setFile] = useState<File | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const inputRef = useRef<HTMLInputElement>(null)
  const videoRef = useRef<HTMLVideoElement>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const streamRef = useRef<MediaStream | null>(null)
  const [webcamActive, setWebcamActive] = useState(false)
  const [webcamPreview, setWebcamPreview] = useState<string | null>(null)

  const [progressStep, setProgressStep] = useState(-1)
  const progressRef = useRef<ReturnType<typeof setInterval> | null>(null)

  const clearProgress = () => {
    if (progressRef.current) { clearInterval(progressRef.current); progressRef.current = null }
  }

  useEffect(() => {
    if (loading && progressStep < 5) {
      progressRef.current = setInterval(() => {
        setProgressStep(p => Math.min(p + 1, 5))
      }, 1200)
    }
    if (!loading) {
      clearProgress()
      if (progressStep >= 0) {
        setProgressStep(5)
        const t = setTimeout(() => setProgressStep(-1), 400)
        return () => clearTimeout(t)
      }
    }
    return clearProgress
  }, [loading])

  const autoRunRef = useRef<ReturnType<typeof setTimeout> | null>(null)

  const triggerAutoRun = () => {
    if (autoRunRef.current) clearTimeout(autoRunRef.current)
    autoRunRef.current = setTimeout(() => {
      handleSubmit()
    }, 100)
  }

  const stopWebcam = useCallback(() => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach(t => t.stop())
      streamRef.current = null
    }
    setWebcamActive(false)
  }, [])

  const startWebcam = useCallback(async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: true })
      streamRef.current = stream
      if (videoRef.current) {
        videoRef.current.srcObject = stream
      }
      setWebcamActive(true)
      setError('')
    } catch {
      setError('Webcam access denied or unavailable')
    }
  }, [])

  const captureWebcam = useCallback(() => {
    if (!videoRef.current || !canvasRef.current) return
    const video = videoRef.current
    const canvas = canvasRef.current
    canvas.width = video.videoWidth
    canvas.height = video.videoHeight
    const ctx = canvas.getContext('2d')
    if (!ctx) return
    ctx.drawImage(video, 0, 0)
    canvas.toBlob((blob) => {
      if (!blob) return
      const f = new File([blob], `webcam_${Date.now()}.png`, { type: 'image/png' })
      setFile(f)
      setWebcamPreview(canvas.toDataURL('image/png'))
      stopWebcam()
      setError('')
      triggerAutoRun()
    }, 'image/png')
  }, [stopWebcam, triggerAutoRun])

  const handleFile = (f: File) => {
    if (source === 'image' && !f.type.startsWith('image/')) return
    if (source === 'video' && !f.type.startsWith('video/')) return
    setFile(f)
    if (f.type.startsWith('image/')) {
      setPreview(URL.createObjectURL(f))
    } else {
      setPreview(null)
    }
    setError('')
    triggerAutoRun()
  }

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault()
    setDragOver(false)
    const f = e.dataTransfer.files[0]
    if (f) handleFile(f)
  }

  const handleSubmit = async () => {
    if (!file) return
    setLoading(true)
    setProgressStep(0)
    setError('')
    try {
      if (source === 'video') {
        const result = await runVideoInference(file)
        onVideoResult(result, file.name)
      } else {
        const imagePreview = source === 'webcam' ? webcamPreview! : preview!
        const result = await runInference(file)
        onResult(result, file.name, imagePreview)
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Inference failed')
    } finally {
      setLoading(false)
    }
  }

  const switchSource = (mode: SourceMode) => {
    if (mode !== source) {
      stopWebcam()
      setFile(null)
      setPreview(null)
      setWebcamPreview(null)
      setError('')
      setSource(mode)
    }
  }

  const acceptType = source === 'video' ? 'video/*' : 'image/*'
  const title = source === 'video' ? 'Analyze Video' : 'Analyze Image'
  const desc = source === 'video'
    ? 'Upload a video file for flood analysis'
    : 'Upload or capture an image to begin flood analysis'

  return (
    <main className="relative flex flex-col lg:flex-row w-full max-w-[1700px] mx-auto min-h-[calc(100vh-64px)]">
      <aside className="flex-1 relative hidden lg:flex flex-col justify-center p-6 xl:p-12 z-10">
        <motion.div
          className="w-full max-w-2xl"
          initial="hidden"
          animate="visible"
          variants={{ visible: { transition: { staggerChildren: 0.05 } } }}
        >
          <motion.div variants={fadeUp} className="mb-4">
            <div className="inline-flex items-center gap-2 mb-3">
              <span className="p-1.5 bg-blue-100 border border-blue-200 rounded-lg text-blue-600">
                <Shield size={18} />
              </span>
              <span className="font-semibold tracking-widest text-[10px] uppercase text-gray-400">
                FLOODVISION AI
              </span>
            </div>
            <h1 className="text-gray-900 font-extrabold text-[clamp(2.5rem,4vw+1rem,4.5rem)] leading-[0.95] tracking-[-0.05em] mb-2">
              Detect. <br />Prioritize. <br />Rescue.
            </h1>
            <p className="text-transparent bg-clip-text bg-gradient-to-r from-blue-600 to-emerald-600 text-[clamp(1rem,1vw+0.8rem,1.5rem)] font-semibold">
              AI-powered flood mapping, victim detection &amp; rescue prioritization
            </p>
          </motion.div>
          <motion.div variants={fadeUp}>
            <LifecycleGraphic activeStep={loading && progressStep >= 0 ? Math.min(progressStep, 5) : -1} />
          </motion.div>
        </motion.div>
      </aside>

      <section className="flex-1 flex flex-col items-center justify-center p-4 lg:p-8 z-10">
        <motion.div
          className="w-full max-w-[480px] bg-white rounded-3xl border border-gray-100 shadow-lg p-4 sm:p-6 md:p-8"
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
        >
          {/* Source tabs */}
          <div className="flex bg-gray-100 p-1 rounded-xl mb-5">
            {tabs.map((t) => (
              <button
                key={t.mode}
                onClick={() => switchSource(t.mode)}
                className={`flex-1 flex items-center justify-center gap-1.5 py-2 text-xs font-medium rounded-lg transition-all ${
                  source === t.mode
                    ? 'bg-blue-600 text-white font-semibold'
                    : 'text-gray-500 hover:text-gray-700'
                }`}
              >
                <t.icon size={14} />
                <span className="hidden sm:inline">{t.label}</span>
              </button>
            ))}
          </div>

          <div className="text-center mb-5">
            <h2 className="text-xl sm:text-2xl font-semibold text-gray-900 mb-1">{title}</h2>
            <p className="text-sm text-gray-500">{desc}</p>
          </div>

          {loading && progressStep >= 0 ? (
            /* ── Live progress stepper ── */
            <motion.div
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              className="py-2"
            >
              <LifecycleGraphic activeStep={Math.min(progressStep, 5)} />
              <div className="flex items-center justify-center gap-2 mt-5 text-sm text-blue-600">
                Processing...
              </div>
            </motion.div>
          ) : (
            /* ── Normal input UI ── */
            <>
              {/* Webcam mode */}
              {source === 'webcam' && (
                <div className="space-y-4">
                  {!webcamActive && !webcamPreview && (
                    <button
                      onClick={startWebcam}
                      className="w-full flex items-center justify-center gap-2 bg-gray-100 hover:bg-gray-200 text-gray-700 py-8 rounded-xl border-2 border-dashed border-gray-300 transition-all"
                    >
                      <Camera size={24} />
                      <span className="text-sm font-medium">Start Webcam</span>
                    </button>
                  )}
                  {webcamActive && (
                    <div className="space-y-3">
                      <video
                        ref={videoRef}
                        autoPlay
                        playsInline
                        className="w-full rounded-lg border border-gray-300"
                      />
                      <div className="flex gap-2">
                        <button
                          onClick={captureWebcam}
                          className="flex-1 bg-blue-600 hover:bg-blue-500 text-white py-2.5 rounded-lg text-sm font-semibold transition-all"
                        >
                          Capture Frame
                        </button>
                        <button
                          onClick={stopWebcam}
                          className="px-4 bg-gray-100 hover:bg-gray-200 text-gray-700 py-2.5 rounded-lg text-sm transition-all"
                        >
                          Cancel
                        </button>
                      </div>
                    </div>
                  )}
                  {webcamPreview && (
                    <div className="space-y-3">
                      <img src={webcamPreview} alt="Captured" className="w-full rounded-lg border border-gray-300" />
                      <button
                        onClick={() => { setWebcamPreview(null); setFile(null) }}
                        className="w-full text-xs text-gray-400 hover:text-gray-700 transition-colors"
                      >
                        Retake
                      </button>
                    </div>
                  )}
                  <canvas ref={canvasRef} className="hidden" />
                </div>
              )}

              {/* Upload mode (image or video) */}
              {source !== 'webcam' && (
                <div
                  className={`relative group border-2 border-dashed rounded-2xl p-4 sm:p-8 text-center cursor-pointer transition-all duration-200 ${
                    dragOver
                      ? 'border-blue-500 bg-blue-50'
                      : 'border-gray-300 hover:border-gray-400 bg-gray-50'
                  }`}
                  onDragOver={(e) => { e.preventDefault(); setDragOver(true) }}
                  onDragLeave={() => setDragOver(false)}
                  onDrop={handleDrop}
                  onClick={() => inputRef.current?.click()}
                >
                  <input
                    ref={inputRef}
                    type="file"
                    accept={acceptType}
                    className="hidden"
                    onChange={(e) => e.target.files?.[0] && handleFile(e.target.files[0])}
                  />
                  {preview ? (
                    <img src={preview} alt="Preview" className="max-h-[250px] w-full max-w-full h-auto mx-auto rounded-lg object-contain" />
                  ) : file && source === 'video' ? (
                    <div className="flex flex-col items-center gap-3 py-6">
                      <Video className="h-10 w-10 text-blue-600" />
                      <p className="text-sm text-gray-700 font-medium">{file.name}</p>
                      <p className="text-xs text-gray-400">{(file.size / 1024 / 1024).toFixed(1)} MB</p>
                    </div>
                  ) : (
                    <div className="flex flex-col items-center gap-2.5 py-6">
                      <div className="p-3.5 bg-blue-50 border border-blue-200/70 rounded-2xl flex items-center justify-center">
                        {source === 'video' ? <Video className="h-7 w-7 text-blue-600" /> : <img src="/upload-icon.svg" alt="Upload" className="h-7 w-7" />}
                      </div>
                      <p className="text-sm text-gray-700 font-semibold mt-1">
                        Drag &amp; Drop {source === 'video' ? 'Video' : 'Image'}
                      </p>
                      <p className="text-xs text-gray-400">
                        or <span className="text-blue-600 font-semibold">Browse Files</span>
                      </p>
                      <div className="flex items-center gap-1.5 mt-1">
                        {(source === 'video' ? ['MP4', 'AVI', 'MOV'] : ['PNG', 'JPG', 'JPEG']).map((f) => (
                          <span key={f} className="px-2 py-0.5 rounded-md bg-gray-100 text-[10px] font-semibold text-gray-500 tracking-wide">{f}</span>
                        ))}
                      </div>
                      <p className="text-[11px] text-gray-400">Max {source === 'video' ? '200 MB' : '10 MB'}</p>
                    </div>
                  )}
                </div>
              )}

              {error && (
                <motion.p
                  initial={{ opacity: 0, height: 0 }}
                  animate={{ opacity: 1, height: 'auto' }}
                  className="flex items-center gap-2 text-xs text-red-600 bg-red-50 p-3 rounded-xl border border-red-200 mt-4"
                >
                  <Shield size={16} />{error}
                </motion.p>
              )}

              <button
                onClick={handleSubmit}
                disabled={!file || loading}
                className="w-full flex items-center justify-center gap-2 py-3 rounded-xl text-base font-semibold mt-4 transition-all active:scale-[0.98] disabled:cursor-not-allowed bg-gray-100 text-gray-400 enabled:bg-blue-600 enabled:text-white enabled:hover:bg-blue-500"
              >
                {file ? (source === 'video' ? 'Analyze Flood Video' : 'Analyze Flood Scene') : `Select ${source === 'video' ? 'Video' : 'Image'}`} <ArrowRight size={18} />
              </button>
            </>
          )}
        </motion.div>
      </section>
    </main>
  )
}
