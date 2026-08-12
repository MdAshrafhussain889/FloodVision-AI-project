import { useEffect, useState } from 'react'
import { Check } from 'lucide-react'

const steps = [
  { id: 'upload', title: 'Upload', desc: 'Image received', icon: '/upload-icon.svg' },
  { id: 'classify', title: 'Classify', desc: 'Flood detection', icon: '/icon-classify.svg' },
  { id: 'segment', title: 'Segment', desc: 'Water mapping', icon: '/icon-segment.svg' },
  { id: 'detect', title: 'Detect', desc: 'Person detection', icon: '/icon-detect.svg' },
  { id: 'prioritize', title: 'Prioritize', desc: 'Risk scoring', icon: '/icon-prioritize.svg' },
  { id: 'report', title: 'Report', desc: 'Summary generated', icon: '/icon-report.svg' },
]

export function LifecycleGraphic({ activeStep = -1 }: { activeStep?: number }) {
  const [autoStep, setAutoStep] = useState(0)

  useEffect(() => {
    if (activeStep >= 0) return
    const t = setInterval(() => setAutoStep((p) => (p + 1) % steps.length), 700)
    return () => clearInterval(t)
  }, [activeStep])

  const current = activeStep >= 0 ? activeStep : autoStep

  return (
    <div className="relative flex flex-col gap-2 w-full max-w-md">
      {/* Background track */}
      <div className="absolute left-[19px] top-4 bottom-4 w-0.5 bg-gray-200 rounded-full" />
      {/* Progress fill */}
      <div className="absolute left-[19px] top-4 bottom-4 w-0.5 rounded-full">
        <div
          className="w-full bg-blue-500 rounded-full"
          style={{ height: `${(current / (steps.length - 1)) * 100}%` }}
        />
      </div>

      {steps.map((s, i) => {
        const isActive = i === current
        const isPast = i < current
        return (
          <div key={s.id} className="relative flex items-center gap-4 z-10">
            <div
              className={`flex items-center justify-center w-10 h-10 rounded-full border-2 shrink-0 ${
                isPast
                  ? 'bg-blue-500 border-blue-500 text-white'
                  : isActive
                  ? 'bg-white border-blue-500 text-blue-600'
                  : 'bg-white border-gray-300 text-gray-400'
              }`}
            >
              {isPast ? (
                <Check size={16} strokeWidth={3} />
              ) : (
                <img
                  src={s.icon}
                  alt={s.title}
                  draggable={false}
                  className={`w-4 h-4 ${isActive ? '' : 'opacity-40'}`}
                />
              )}
            </div>

            {/* Label */}
            <div className={`flex flex-col ${isPast || isActive ? 'opacity-100' : 'opacity-50'}`}>
              <h3 className={`text-[14px] tracking-wide ${
                isActive ? 'font-bold text-blue-600' : isPast ? 'font-semibold text-gray-800' : 'font-medium text-gray-400'
              }`}>
                {s.title}
              </h3>
              <p className={`text-[11px] leading-snug mt-0.5 ${
                isPast || isActive ? 'text-gray-500' : 'text-gray-400'
              }`}>{s.desc}</p>
            </div>
          </div>
        )
      })}
    </div>
  )
}
