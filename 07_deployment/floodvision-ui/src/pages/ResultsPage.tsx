import { useState, useMemo } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import {
  ArrowLeft, Droplets, Users, TriangleAlert, Clock,
  AlertTriangle, CheckCircle, Shield, ChevronDown, Info, FileText,
} from 'lucide-react'
import {
  BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer,
  PieChart, Pie, Cell, Legend,
} from 'recharts'
import type { InferenceResult } from '../types'

interface ResultsPageProps {
  result: InferenceResult
  fileName: string
  imagePreview: string
  onBack: () => void
}

type Priority = 'CRITICAL' | 'HIGH' | 'MEDIUM' | 'LOW'

const COLORS: Record<Priority, string> = { CRITICAL: '#7c0000', HIGH: '#dc2626', MEDIUM: '#f59e0b', LOW: '#16a34a' }
const PIE_COLORS = ['#dc2626', '#16a34a']

function priorityColor(level: Priority): string {
  return COLORS[level]
}

const cardHover = 'transition-all duration-300 hover:scale-[1.01] hover:shadow-[0_12px_32px_rgba(0,0,0,0.3)]'

const fadeUp = { hidden: { opacity: 0, y: 16 }, visible: { opacity: 1, y: 0, transition: { duration: 0.4, ease: 'easeOut' as const } } }
const containerStagger = { visible: { transition: { staggerChildren: 0.06, delayChildren: 0.08 } } }

export function ResultsPage({ result, fileName, imagePreview, onBack }: ResultsPageProps) {
  const { classification, segmentation, detection, prioritization, times, total_time_ms } = result
  const [limitationsOpen, setLimitationsOpen] = useState(false)
  const [sortKey, setSortKey] = useState<string | null>(null)
  const [sortDir, setSortDir] = useState<'asc' | 'desc'>('desc')
  const [page, setPage] = useState(0)
  const ROWS_PER_PAGE = 5

  const handleSort = (key: string) => {
    if (sortKey === key) {
      setSortDir(d => d === 'asc' ? 'desc' : 'asc')
    } else {
      setSortKey(key)
      setSortDir(key === 'index' ? 'asc' : 'desc')
    }
  }

  const sortedPersons = useMemo(() => {
    const data = prioritization?.ranked_persons ?? []
    if (!sortKey) return data
    const priorityRank: Record<string, number> = { CRITICAL: 0, HIGH: 1, MEDIUM: 2, LOW: 3 }
    return [...data].sort((a, b) => {
      let cmp = 0
      switch (sortKey) {
        case 'index': cmp = 0; break
        case 'priority': cmp = priorityRank[a.priority] - priorityRank[b.priority]; break
        case 'risk_score': cmp = a.risk_score - b.risk_score; break
        case 'victim_probability': cmp = a.victim_probability - b.victim_probability; break
        case 'water_overlap': cmp = a.water_overlap - b.water_overlap; break
        case 'detector_confidence': cmp = a.detector_confidence - b.detector_confidence; break
        case 'person_size': cmp = a.person_size - b.person_size; break
      }
      return sortDir === 'asc' ? cmp : -cmp
    })
  }, [prioritization, sortKey, sortDir])

  const totalPages = Math.ceil(sortedPersons.length / ROWS_PER_PAGE)
  const paginated = sortedPersons.slice(page * ROWS_PER_PAGE, (page + 1) * ROWS_PER_PAGE)

  const SortIcon = ({ column }: { column: string }) => {
    if (sortKey !== column) return <span className="ml-1 text-gray-400">&#x2195;</span>
    return <span className="ml-1 text-gray-700">{sortDir === 'asc' ? '\u2191' : '\u2193'}</span>
  }

  const SortTh = ({ column, children, className = '', title }: { column: string; children: React.ReactNode; className?: string; title?: string }) => (
    <th
      className={`text-left py-3 px-2 text-gray-500 font-medium cursor-pointer hover:text-gray-700 select-none transition-colors ${className}`}
      onClick={() => handleSort(column)}
      title={title}
    >
      <span className="inline-flex items-center">{children}<SortIcon column={column} /></span>
    </th>
  )

  const banner = useMemo(() => {
    const hasFlood = classification.is_flood
    const victims = detection?.victims ?? 0
    const totalPeople = detection?.total_detections ?? 0
    const order: Priority[] = ['CRITICAL', 'HIGH', 'MEDIUM', 'LOW']
    let highestPriority: Priority = 'LOW'
    if (prioritization?.ranked_persons?.length) {
      for (const p of order) {
        if (prioritization.ranked_persons.some(rp => rp.priority === p)) {
          highestPriority = p
          break
        }
      }
    }
    if (!hasFlood) return {
      bg: 'bg-emerald-50',
      border: 'border-emerald-200',
      accent: 'bg-emerald-500',
      icon: <CheckCircle size={28} className="text-emerald-600" />,
      title: 'All Clear',
      subtitle: 'No flooding detected in this image.',
      titleClass: 'text-emerald-900',
      subClass: 'text-emerald-700',
    }
    if (victims > 0) return {
      bg: 'bg-red-50',
      border: 'border-red-200',
      accent: 'bg-red-500',
      icon: <TriangleAlert size={28} className="text-red-600" />,
      title: `${victims} ${victims === 1 ? 'person' : 'people'} stranded in water — ${highestPriority} priority`,
      subtitle: `Water coverage: ${segmentation?.water_coverage_pct ?? '?'}% · ${totalPeople} ${totalPeople === 1 ? 'person' : 'people'} total detected`,
      titleClass: 'text-red-900',
      subClass: 'text-red-700',
    }
    if (totalPeople > 0) return {
      bg: 'bg-orange-50',
      border: 'border-orange-200',
      accent: 'bg-orange-500',
      icon: <TriangleAlert size={28} className="text-orange-600" />,
      title: `Flooding — ${totalPeople} ${totalPeople === 1 ? 'person' : 'people'} present, none in water`,
      subtitle: `Water coverage: ${segmentation?.water_coverage_pct ?? '?'}% · All persons classified as safe`,
      titleClass: 'text-orange-900',
      subClass: 'text-orange-700',
    }
    return {
      bg: 'bg-orange-50',
      border: 'border-orange-200',
      accent: 'bg-orange-500',
      icon: <AlertTriangle size={28} className="text-orange-600" />,
      title: 'Flooding detected — no persons in frame',
      subtitle: `Water coverage: ${segmentation?.water_coverage_pct ?? '?'}%`,
      titleClass: 'text-orange-900',
      subClass: 'text-orange-700',
    }
  }, [classification, detection, segmentation, prioritization])

  const handleExportPDF = async () => {
    const base = fileName.replace(/\.[^.]+$/, '')
    const { jsPDF } = await import('jspdf')
    const doc = new jsPDF('p', 'mm', 'a4')
    const pw = doc.internal.pageSize.getWidth()
    const victims = detection?.victims ?? 0
    const total = detection?.total_detections ?? 0
    const waterPct = segmentation?.water_coverage_pct ?? 0
    const avgConf = detection?.avg_confidence ?? 0
    const order: Priority[] = ['CRITICAL', 'HIGH', 'MEDIUM', 'LOW']
    let hp: Priority = 'LOW'
    if (prioritization?.ranked_persons?.length) {
      for (const p of order) { if (prioritization.ranked_persons.some(rp => rp.priority === p)) { hp = p; break } }
    }
    const hpLabel = hp.charAt(0) + hp.slice(1).toLowerCase()

    let y = 20

    // 1. Header
    doc.setFont('helvetica', 'bold')
    doc.setFontSize(18)
    doc.setTextColor(37, 99, 235)
    doc.text('FLOODVISION AI', pw / 2, y, { align: 'center' })
    y += 7
    doc.setFont('helvetica', 'normal')
    doc.setFontSize(13)
    doc.setTextColor(107, 114, 128)
    doc.text('RESCUE ALERT', pw / 2, y, { align: 'center' })
    y += 12

    // Horizontal rule
    doc.setDrawColor(229, 231, 235)
    doc.line(20, y, pw - 20, y)
    y += 8

    // 2. Image — composite detection + water overlay via canvas
    const imgSrc = detection?.annotated_image_b64 || segmentation?.overlay_image_b64
    if (imgSrc) {
      const img = await new Promise<HTMLImageElement>((res, rej) => {
        const i = new Image(); i.onload = () => res(i); i.onerror = rej; i.src = `data:image/png;base64,${imgSrc}`
      })
      const iw = img.naturalWidth || 600
      const ih = img.naturalHeight || 400
      const maxW = pw - 40
      const maxH = 120
      const scale = Math.min(maxW / iw, maxH / ih)
      const dw = iw * scale
      const dh = ih * scale
      try { doc.addImage(img, 'PNG', (pw - dw) / 2, y, dw, dh) } catch { /* skip image on failure */ }
      y += dh + 10
    }

    // 3. Priority line
    const priorityText = victims > 0
      ? `${hpLabel.toUpperCase()} PRIORITY - ${victims} ${victims === 1 ? 'person' : 'people'} stranded in water`
      : total > 0
      ? `FLOODING - ${total} ${total === 1 ? 'person' : 'people'} present, none in water`
      : classification.is_flood ? 'FLOODING DETECTED - no persons in frame' : 'ALL CLEAR - no flooding detected'

    let pR = 22, pG = 163, pB = 74
    if (hp === 'CRITICAL') { pR = 124; pG = 0; pB = 0 }
    else if (hp === 'HIGH') { pR = 220; pG = 38; pB = 38 }
    else if (hp === 'MEDIUM') { pR = 245; pG = 158; pB = 11 }
    doc.setFont('helvetica', 'bold')
    doc.setFontSize(16)
    doc.setTextColor(pR, pG, pB)
    doc.text(priorityText, 20, y)
    y += 9

    // 4. Supporting line
    doc.setFont('helvetica', 'normal')
    doc.setFontSize(10)
    doc.setTextColor(107, 114, 128)
    doc.text(`Detected with ${(avgConf * 100).toFixed(1)}% confidence · Water coverage ${waterPct}%`, 20, y)
    y += 7

    // 5. Metadata
    doc.setFontSize(9)
    doc.setTextColor(156, 163, 175)
    const now = new Date().toISOString().slice(0, 19).replace('T', ' ')
    doc.text(`Image: ${fileName} · Analyzed: ${now}`, 20, y)
    y += 14

    // 6. Disclaimer
    doc.setFont('helvetica', 'italic')
    doc.setFontSize(9)
    doc.setTextColor(217, 119, 6)
    doc.text('WARNING: Research prototype - verify before dispatching a response.', 20, y)

    doc.save(`floodvision-report-${base}-${now.slice(0, 10)}.pdf`)
  }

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
        <button
          onClick={onBack}
          className="flex items-center gap-2 text-sm text-gray-500 hover:text-gray-700 transition-colors self-start"
        >
          <ArrowLeft size={16} /> Back
        </button>
        <div className="flex items-center gap-3 flex-wrap">
          <span className="text-xs text-gray-400 truncate max-w-[200px] sm:max-w-none">{fileName}</span>
          <span className="text-[10px] text-gray-400 hidden sm:inline">{result.image_width}&times;{result.image_height}</span>
          <button
            onClick={handleExportPDF}
            className="flex items-center gap-2 bg-blue-600 hover:bg-blue-500 text-white text-sm px-4 py-2 rounded-lg transition-colors"
          >
            <FileText size={14} /> Export PDF Report
          </button>
        </div>
      </motion.div>

      {/* Triage Banner */}
      <motion.div
        variants={fadeUp}
        className={`relative overflow-hidden rounded-2xl border ${banner.border} bg-gradient-to-br ${banner.bg} p-4 sm:p-6`}
      >
        <div className={`absolute left-0 top-0 bottom-0 w-1 ${banner.accent}`} />
        <div className="flex items-start gap-4">
          <div className="flex-shrink-0 mt-0.5">{banner.icon}</div>
          <div className="min-w-0">
            <h1 className={`text-xl sm:text-2xl font-bold leading-tight ${!classification.is_flood ? 'text-emerald-900' : (detection?.victims ?? 0) > 0 ? 'text-red-900' : 'text-orange-900'}`}>{banner.title}</h1>
            <p className={`text-sm mt-1 ${!classification.is_flood ? 'text-emerald-700' : (detection?.victims ?? 0) > 0 ? 'text-red-700' : 'text-orange-700'}`}>{banner.subtitle}</p>
          </div>
        </div>
      </motion.div>

      {/* Original Image */}
      <motion.div className={`backdrop-blur-[18px] bg-white border border-gray-200 rounded-2xl p-4 sm:p-6 ${cardHover}`} variants={fadeUp}>
        <div className="flex items-center gap-3">
          <div className="flex-shrink-0">
            <img src={imagePreview} alt="Original" className="h-20 w-auto rounded-lg border border-gray-300 object-contain" />
          </div>
        </div>
      </motion.div>

      {/* 1. Classification */}
      <motion.div className={`backdrop-blur-[18px] bg-white border border-gray-200 rounded-2xl p-4 sm:p-6 ${cardHover}`} variants={fadeUp}>
        <div className="flex items-center gap-2 mb-4">
<Shield className="text-blue-600" size={18} />
            <h2 className="text-lg font-semibold text-gray-900">1. Flood Classification</h2>
        </div>
        <div className="flex flex-col md:flex-row gap-3 sm:gap-6">
          <div className="flex-1 min-w-0">
            <div className={`inline-flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-semibold ${
              classification.is_flood
                ? 'bg-orange-100 text-orange-700 border border-orange-200'
                : 'bg-emerald-100 text-emerald-700 border border-emerald-200'
            }`}>
              {classification.is_flood ? <AlertTriangle size={16} /> : <CheckCircle size={16} />}
              {classification.is_flood ? 'FLOOD DETECTED' : 'NON-FLOOD'}
            </div>
            <div className="grid grid-cols-2 sm:grid-cols-3 gap-2 sm:gap-4 mt-4">
              <div>
                <p className="text-[11px] sm:text-xs text-gray-400">Flood Probability</p>
                <p className="text-lg sm:text-xl font-bold text-gray-900">{(classification.flood_probability * 100).toFixed(1)}%</p>
              </div>
              <div>
                <p className="text-[11px] sm:text-xs text-gray-400">Non-Flood Probability</p>
                <p className="text-lg sm:text-xl font-bold text-gray-900">{(classification.non_flood_probability * 100).toFixed(1)}%</p>
              </div>
              <div>
                <p className="text-[11px] sm:text-xs text-gray-400">Confidence</p>
                <p className="text-lg sm:text-xl font-bold text-gray-900">{(classification.confidence * 100).toFixed(1)}%</p>
              </div>
              <div title="Entropy measures prediction uncertainty. Higher values indicate the model is less confident in its prediction.">
                <p className="text-[11px] sm:text-xs text-gray-400">Uncertainty (Entropy)</p>
                <p className="text-lg sm:text-xl font-bold text-gray-900">{classification.entropy.toFixed(3)}</p>
              </div>
              <div>
                <p className="text-[11px] sm:text-xs text-gray-400">Time</p>
                <p className="text-lg sm:text-xl font-bold text-gray-900">{classification.time_ms} ms</p>
              </div>
            </div>
          </div>
          <div className="flex-1 h-[180px] sm:h-[200px] min-w-0">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={[
                { name: 'Flood', value: +(classification.flood_probability * 100).toFixed(1) },
                { name: 'Non-Flood', value: +(classification.non_flood_probability * 100).toFixed(1) },
              ]}>
                <XAxis dataKey="name" tick={{ fill: '#6B7280', fontSize: 12 }} />
                <YAxis domain={[0, 100]} tick={{ fill: '#6B7280', fontSize: 12 }} />
                <Tooltip
                  contentStyle={{ background: '#FFFFFF', border: '1px solid #E5E7EB', borderRadius: 8, color: '#111827' }}
                />
                <Bar dataKey="value" fill="#2563eb" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </motion.div>

      {!classification.is_flood && (
        <motion.div className="text-center py-6 sm:py-8 px-4 text-sm sm:text-base text-gray-400" variants={fadeUp}>
          Non-flood image — segmentation and detection skipped.
        </motion.div>
      )}

      {/* 2. Segmentation */}
      {segmentation && (
        <motion.div className={`backdrop-blur-[18px] bg-white border border-gray-200 rounded-2xl p-4 sm:p-6 ${cardHover}`} variants={fadeUp}>
          <div className="flex items-center gap-2 mb-4">
            <Droplets className="text-blue-600" size={18} />
            <h2 className="text-lg font-semibold text-gray-900">2. Water Segmentation</h2>
          </div>
          <div className="flex flex-col md:flex-row gap-3 sm:gap-6">
            <div className="flex-1 min-w-0">
              <div className="grid grid-cols-2 gap-2 sm:gap-3">
                <div>
                  <p className="text-[10px] text-gray-400 mb-1">Original</p>
                  <div className="h-44 overflow-hidden rounded-lg border border-gray-200 bg-gray-50">
                    <img
                      src={imagePreview}
                      alt="Original"
                      className="w-full h-full object-contain"
                    />
                  </div>
                </div>
                <div>
                  <p className="text-[10px] text-gray-400 mb-1">Water Overlay</p>
                  <div className="h-44 overflow-hidden rounded-lg border border-blue-200 bg-blue-50">
                    <img
                      src={`data:image/png;base64,${segmentation.overlay_image_b64}`}
                      alt="Water overlay"
                      className="w-full h-full object-contain"
                    />
                  </div>
                </div>
              </div>
            </div>
            <div className="flex-1 flex flex-col justify-center min-w-0">
              <div className="grid grid-cols-2 sm:grid-cols-3 gap-2 sm:gap-4">
                <div>
                  <p className="text-[11px] sm:text-xs text-gray-400">Water Coverage</p>
                  <p className="text-lg sm:text-xl font-bold text-gray-900">{segmentation.water_coverage_pct}%</p>
                </div>
                <div>
                  <p className="text-[11px] sm:text-xs text-gray-400">Water Pixels</p>
                  <p className="text-lg sm:text-xl font-bold text-gray-900">{segmentation.water_pixels.toLocaleString('en-US')}</p>
                </div>
                <div>
                  <p className="text-[11px] sm:text-xs text-gray-400">Total Pixels</p>
                  <p className="text-lg sm:text-xl font-bold text-gray-900">{segmentation.total_pixels.toLocaleString('en-US')}</p>
                </div>
                <div>
                  <p className="text-[11px] sm:text-xs text-gray-400">Max Sigmoid</p>
                  <p className="text-lg sm:text-xl font-bold text-gray-900">{segmentation.max_sigmoid.toFixed(4)}</p>
                </div>
                <div>
                  <p className="text-[11px] sm:text-xs text-gray-400">Time</p>
                  <p className="text-lg sm:text-xl font-bold text-gray-900">{segmentation.time_ms} ms</p>
                </div>
              </div>
              <div className="relative h-[180px] sm:h-[200px] mt-4">
                <ResponsiveContainer width="100%" height="100%">
                  <PieChart>
                    <Pie
                      data={[
                        { name: 'Water', value: segmentation.water_coverage_pct },
                        { name: 'Land', value: +(100 - segmentation.water_coverage_pct).toFixed(1) },
                      ]}
                      cx="50%" cy="50%" innerRadius={40} outerRadius={65}
                      dataKey="value"
                    >
                      {[0, 1].map((i) => (
                        <Cell key={i} fill={['#2563eb', '#e5e7eb'][i]} />
                      ))}
                    </Pie>
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                  </PieChart>
                </ResponsiveContainer>
                <div className="absolute inset-0 flex items-center justify-center pointer-events-none">
                  <div className="text-center">
                    <p className="text-2xl font-bold text-gray-900">{segmentation.water_coverage_pct}%</p>
                    <p className="text-[11px] text-blue-600 -mt-1">Water</p>
                  </div>
                </div>
              </div>
            </div>
          </div>
        </motion.div>
      )}

      {/* 3. Detection */}
      {detection && (
        <motion.div className={`backdrop-blur-[18px] bg-white border border-gray-200 rounded-2xl p-4 sm:p-6 ${cardHover}`} variants={fadeUp}>
          <div className="flex items-center gap-2 mb-4">
            <Users className="text-blue-600" size={18} />
            <h2 className="text-lg font-semibold text-gray-900">3. Person Detection</h2>
          </div>
          <div className="flex flex-col md:flex-row gap-3 sm:gap-6">
            <div className="flex-1 min-w-0">
              <div className="grid grid-cols-2 gap-2 sm:gap-3">
                <div>
                  <p className="text-[10px] text-gray-400 mb-1">Original</p>
                  <div className="h-44 overflow-hidden rounded-lg border border-gray-200 bg-gray-50">
                    <img
                      src={imagePreview}
                      alt="Original"
                      className="w-full h-full object-contain"
                    />
                  </div>
                </div>
                <div>
                  <p className="text-[10px] text-gray-400 mb-1">Detections</p>
                  <div className="h-44 overflow-hidden rounded-lg border border-red-200 bg-red-50/30">
                    <img
                      src={`data:image/png;base64,${detection.annotated_image_b64}`}
                      alt="Detection results"
                      className="w-full h-full object-contain"
                    />
                  </div>
                </div>
              </div>
            </div>
            <div className="flex-1 min-w-0">
              <div className="grid grid-cols-2 gap-2 sm:gap-4">
                <div>
                  <p className="text-[11px] sm:text-xs text-gray-400">People Detected</p>
                  <p className="text-xl sm:text-2xl font-bold text-gray-900">{detection.total_detections}</p>
                </div>
                <div>
                  <p className="text-[11px] sm:text-xs text-gray-400">Stranded Victims</p>
                  <p className="text-xl sm:text-2xl font-bold text-red-600">{detection.victims}</p>
                </div>
                <div>
                  <p className="text-[11px] sm:text-xs text-gray-400">Safe Persons</p>
                  <p className="text-xl sm:text-2xl font-bold text-emerald-600">{detection.safe}</p>
                </div>
                <div>
                  <p className="text-[11px] sm:text-xs text-gray-400">Avg Confidence</p>
                  <p className="text-xl sm:text-2xl font-bold text-gray-900">{detection.avg_confidence.toFixed(2)}</p>
                </div>
              </div>
              <div className="relative h-[180px] sm:h-[200px] mt-4">
                <ResponsiveContainer width="100%" height="100%">
                  <PieChart>
                    <Pie
                      data={[
                        { name: 'Victims', value: detection.victims },
                        { name: 'Safe', value: detection.safe },
                      ]}
                      cx="50%" cy="50%" innerRadius={40} outerRadius={65}
                      dataKey="value"
                    >
                      {[0, 1].map((i) => (
                        <Cell key={i} fill={PIE_COLORS[i]} />
                      ))}
                    </Pie>
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                  </PieChart>
                </ResponsiveContainer>
                <div className="absolute inset-0 flex items-center justify-center pointer-events-none">
                  <div className="text-center">
                    <p className="text-2xl font-bold text-red-600">{detection.victims}</p>
                    <p className="text-[11px] text-gray-400 -mt-1">Victims</p>
                  </div>
                </div>
              </div>
            </div>
          </div>
        </motion.div>
      )}

      {/* 4. Prioritization */}
      {prioritization && sortedPersons.length > 0 && (
        <motion.div className={`backdrop-blur-[18px] bg-white border border-gray-200 rounded-2xl p-4 sm:p-6 ${cardHover}`} variants={fadeUp}>
          <div className="flex items-center gap-2 mb-4">
            <TriangleAlert className="text-blue-600" size={18} />
            <h2 className="text-lg font-semibold text-gray-900">4. Rescue Prioritization</h2>
          </div>

          <div className="overflow-auto max-h-[420px] rounded-lg border border-gray-200">
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b border-gray-200 bg-gray-50 sticky top-0 z-10">
                  <SortTh column="index">#</SortTh>
                  <SortTh column="priority">Priority</SortTh>
                  <SortTh column="risk_score">Risk Score</SortTh>
                  <SortTh column="victim_probability">Victim Prob.</SortTh>
                  <SortTh column="water_overlap" title="Ratio of water pixels within the detected person's bounding box">Water Overlap</SortTh>
                  <SortTh column="detector_confidence" title="Confidence score from the YOLO object detector (0-1)">Det. Confidence</SortTh>
                  <SortTh column="person_size" title="Bounding-box area as a percentage of the full image frame">% of Frame</SortTh>
                </tr>
              </thead>
              <tbody>
                {paginated.map((p, i) => (
                  <tr key={page * ROWS_PER_PAGE + i} className="border-b border-gray-100 hover:bg-gray-50">
                    <td className="py-3 px-2 text-gray-900">{page * ROWS_PER_PAGE + i + 1}</td>
                    <td className="py-3 px-2">
                      <span
                        className="px-2 py-0.5 rounded text-xs font-bold"
                        style={{
                          background: `${priorityColor(p.priority)}20`,
                          color: priorityColor(p.priority),
                        }}
                      >
                        {p.priority}
                      </span>
                    </td>
                    <td className="py-3 px-2 text-gray-900 font-semibold">{p.risk_score}</td>
                    <td className="py-3 px-2 text-gray-600">{(p.victim_probability * 100).toFixed(0)}%</td>
                    <td className="py-3 px-2 text-gray-600">{(p.water_overlap * 100).toFixed(0)}%</td>
                    <td className="py-3 px-2 text-gray-600">{(p.detector_confidence * 100).toFixed(0)}%</td>
                    <td className="py-3 px-2 text-gray-600">{(p.person_size * 100).toFixed(0)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {/* Pagination */}
          {totalPages > 1 && (
            <div className="flex items-center justify-between mt-3 text-sm text-gray-500">
              <span>{sortedPersons.length} total</span>
              <div className="flex items-center gap-2">
                <button
                  onClick={() => setPage(p => Math.max(0, p - 1))}
                  disabled={page === 0}
                  className="px-3 py-1 rounded bg-gray-200 hover:bg-gray-300 disabled:opacity-30 disabled:cursor-not-allowed transition-colors text-gray-700"
                >
                  Prev
                </button>
                {Array.from({ length: totalPages }, (_, i) => (
                  <button
                    key={i}
                    onClick={() => setPage(i)}
                    className={`w-7 h-7 rounded text-xs font-medium transition-colors ${
                      i === page ? 'bg-blue-600 text-white' : 'bg-gray-200 text-gray-600 hover:bg-gray-300'
                    }`}
                  >
                    {i + 1}
                  </button>
                ))}
                <button
                  onClick={() => setPage(p => Math.min(totalPages - 1, p + 1))}
                  disabled={page === totalPages - 1}
                  className="px-3 py-1 rounded bg-gray-200 hover:bg-gray-300 disabled:opacity-30 disabled:cursor-not-allowed transition-colors text-gray-700"
                >
                  Next
                </button>
              </div>
            </div>
          )}

          {/* Risk score chart */}
          <div className="h-[200px] sm:h-[250px] mt-4 sm:mt-6">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={sortedPersons.map((p, i) => ({
                name: `#${i + 1}`,
                score: p.risk_score,
                priority: p.priority,
              }))}>
                <XAxis dataKey="name" tick={{ fill: '#6B7280', fontSize: 12 }} />
                <YAxis domain={[0, 100]} tick={{ fill: '#6B7280', fontSize: 12 }} />
                <Tooltip
                  contentStyle={{ background: '#FFFFFF', border: '1px solid #E5E7EB', borderRadius: 8, color: '#111827' }}
                />
                <Bar dataKey="score" radius={[6, 6, 0, 0]}>
                  {sortedPersons.map((_, i) => (
                    <Cell key={i} fill={
                      sortedPersons[i].priority === 'CRITICAL' ? '#7c0000'
                        : sortedPersons[i].priority === 'HIGH' ? '#dc2626'
                        : sortedPersons[i].priority === 'MEDIUM' ? '#f59e0b'
                        : '#16a34a'
                    } />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </motion.div>
      )}

      {/* Performance */}
      <motion.div className={`backdrop-blur-[18px] bg-white border border-gray-200 rounded-2xl p-4 sm:p-6 ${cardHover}`} variants={fadeUp}>
        <div className="flex items-center gap-2 mb-4">
          <Clock className="text-blue-600" size={18} />
          <h2 className="text-lg font-semibold text-gray-900">Performance</h2>
        </div>
        <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-5 gap-3 sm:gap-4">
          {Object.entries(times).map(([stage, ms]) => (
            <div key={stage} className="bg-gray-100 rounded-lg p-3 text-center">
              <p className="text-xs text-gray-400 capitalize">{stage}</p>
              <p className="text-lg font-bold text-gray-900">{ms} ms</p>
            </div>
          ))}
          <div className="bg-blue-50 rounded-lg p-3 text-center border border-blue-200">
            <p className="text-xs text-gray-400">Total</p>
            <p className="text-lg font-bold text-blue-600">{total_time_ms} ms</p>
          </div>
        </div>
      </motion.div>

      {/* 5. Model Limitations */}
      <motion.div
        className="rounded-2xl border border-amber-200 bg-amber-50 overflow-hidden"
        variants={fadeUp}
      >
        <button
          onClick={() => setLimitationsOpen(!limitationsOpen)}
          className="w-full flex items-center justify-between p-4 sm:p-6 text-left cursor-pointer"
        >
          <div className="flex items-center gap-2">
            <Info className="text-amber-600" size={18} />
            <h2 className="text-lg font-semibold text-amber-800">Model Limitations & Disclaimers</h2>
          </div>
          <motion.div
            animate={{ rotate: limitationsOpen ? 180 : 0 }}
            transition={{ duration: 0.25 }}
          >
            <ChevronDown className="text-amber-600" size={20} />
          </motion.div>
        </button>
        <AnimatePresence initial={false}>
          {limitationsOpen && (
            <motion.div
              initial={{ height: 0, opacity: 0 }}
              animate={{ height: 'auto', opacity: 1 }}
              exit={{ height: 0, opacity: 0 }}
              transition={{ duration: 0.3, ease: 'easeInOut' }}
              className="overflow-hidden"
            >
              <div className="px-4 sm:px-6 pb-4 sm:pb-6 space-y-3 text-sm text-gray-600 leading-relaxed border-t border-amber-100 pt-4">
                <p>
                  <strong className="text-amber-700">Research prototype.</strong> FloodVision AI is a research
                  demonstration system. It is <strong className="text-amber-700">not</strong> certified or
                  approved for operational use in life-safety, emergency response, or mission-critical
                  decision-making.
                </p>
                <p>
                  <strong className="text-amber-700">Domain gap.</strong> The models perform reliably on imagery
                  similar to their training distribution (aerial flood scenes from benchmark datasets) but may
                  degrade significantly on domain-shifted imagery such as ground-level photos, different camera
                  angles, or non-flood water bodies.
                </p>
                <p>
                  <strong className="text-amber-700">Segmentation accuracy.</strong> The water segmentation model
                  achieves a moderate IoU of approximately 0.45 on corrected evaluations. Predictions near water
                  boundaries or on thin / reflective water surfaces may be unreliable.
                </p>
                <p>
                  <strong className="text-amber-700">Risk scores are heuristic.</strong> The rescue
                  prioritization score combines five weighted factors (victim probability, water overlap,
                  detection confidence, flood probability, person size). These weights are pre-defined and
                  have not been validated against real-world rescue outcomes. All risk assessments must be
                  reviewed by qualified human operators before any action is taken.
                </p>
                <p className="text-xs text-gray-400 pt-2">
                  v3.0.0 &mdash; Built with PyTorch, YOLO, UNet, EfficientNet, and Streamlit &middot;
                  FloodVision AI &copy; 2026
                </p>
              </div>
            </motion.div>
          )}
        </AnimatePresence>
      </motion.div>
      </motion.div>
    </main>
  )
}
