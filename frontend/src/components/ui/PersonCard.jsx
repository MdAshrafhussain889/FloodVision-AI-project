import { useState } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import { ChevronDown, AlertTriangle, Droplets, Target, Maximize2, Shield } from 'lucide-react';
import Badge from './Badge';
import ProgressBar from './ProgressBar';

const priorityConfig = {
  CRITICAL: { color: '#EF4444', glow: 'rgba(239,68,68,0.06)', border: 'border-red-200' },
  HIGH: { color: '#F97316', glow: 'rgba(249,115,22,0.06)', border: 'border-orange-200' },
  MEDIUM: { color: '#F59E0B', glow: 'rgba(245,158,11,0.06)', border: 'border-amber-200' },
  LOW: { color: '#22C55E', glow: 'rgba(34,197,94,0.06)', border: 'border-green-200' },
};

export default function PersonCard({ person, rank }) {
  const [expanded, setExpanded] = useState(false);
  const pc = priorityConfig[person.priority] || priorityConfig.LOW;
  const bbox = person.bbox || [];
  const bboxW = bbox.length === 4 ? bbox[2] - bbox[0] : 0;
  const bboxH = bbox.length === 4 ? bbox[3] - bbox[1] : 0;

  return (
    <motion.div
      layout
      whileHover={{ y: -2 }}
      className={`rounded-2xl border overflow-hidden transition-colors bg-white ${pc.border}`}
    >
      <div className="flex items-center gap-3 p-4">
        <div className="flex items-center justify-center w-9 h-9 rounded-xl font-bold text-sm font-mono"
          style={{ background: pc.glow, color: pc.color }}>
          #{rank}
        </div>
        <Badge priority={person.priority} className="text-xs" />
        <div className="flex-1 min-w-0">
          <span className={`text-sm font-semibold ${person.is_victim ? 'text-red-600' : 'text-slate-800'}`}>
            {person.is_victim ? 'Flood Victim' : 'Affected Person'}
          </span>
        </div>
        <div className="text-right shrink-0">
          <span className="text-xl font-bold font-mono text-slate-800">{person.risk_score}</span>
          <p className="text-[10px] text-slate-400 uppercase tracking-wider">risk</p>
        </div>
      </div>

      <div className="px-4 pb-3 space-y-1.5">
        <ProgressBar value={Math.min(person.water_overlap, 1) * 100} color="#0EA5E9" height={4} label="Water Overlap" showValue />
        <ProgressBar value={person.victim_probability * 100} color="#A855F7" height={4} label="Classifier Score" showValue />
      </div>

      <button
        onClick={() => setExpanded(!expanded)}
        className="w-full flex items-center justify-center gap-1 py-2 text-xs text-slate-400 hover:text-slate-700 hover:bg-slate-50 transition-colors border-t border-slate-100"
      >
        Details
        <motion.div animate={{ rotate: expanded ? 180 : 0 }} transition={{ duration: 0.15 }}>
          <ChevronDown className="w-3.5 h-3.5" />
        </motion.div>
      </button>

      <AnimatePresence>
        {expanded && (
          <motion.div
            initial={{ height: 0, opacity: 0 }}
            animate={{ height: 'auto', opacity: 1 }}
            exit={{ height: 0, opacity: 0 }}
            transition={{ duration: 0.2 }}
            className="overflow-hidden"
          >
            <div className="px-4 pb-4 space-y-3 border-t border-slate-100 pt-3">
              <DetailRow icon={Target} label="Detector Confidence" value={`${(person.detector_confidence * 100).toFixed(1)}%`} />
              <DetailRow icon={Droplets} label="Water Overlap" value={`${(Math.min(person.water_overlap, 1) * 100).toFixed(1)}%`} />
              <DetailRow icon={Shield} label="Classifier Score" value={`${(person.victim_probability * 100).toFixed(1)}%`} />
              <DetailRow icon={Maximize2} label="Bounding Box" value={`${bboxW}×${bboxH}px`} />
              <DetailRow icon={AlertTriangle} label="Priority" value={person.priority} color={pc.color} />
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </motion.div>
  );
}

function DetailRow({ icon: Icon, label, value, color }) {
  return (
    <div className="flex items-center justify-between">
      <div className="flex items-center gap-2 text-slate-500">
        <Icon className="w-3.5 h-3.5" />
        <span className="text-xs">{label}</span>
      </div>
      <span className="text-xs font-mono font-medium" style={{ color: color || '#1E293B' }}>{value}</span>
    </div>
  );
}
