import { motion } from 'framer-motion';

export default function ProgressBar({ value, max = 100, color = '#3B82F6', height = 8, label, showValue = true, className = '' }) {
  const pct = Math.min((value / max) * 100, 100);
  return (
    <div className={`w-full ${className}`}>
      {(label || showValue) && (
        <div className="flex justify-between items-center mb-1">
          {label && <span className="text-xs text-slate-400">{label}</span>}
          {showValue && <span className="text-xs font-mono text-slate-300">{value.toFixed?.(1) ?? value}{max === 100 ? '%' : ''}</span>}
        </div>
      )}
      <div className="w-full rounded-full overflow-hidden" style={{ height, background: '#1E293B' }}>
        <motion.div
          className="h-full rounded-full"
          style={{ background: color }}
          initial={{ width: 0 }}
          animate={{ width: `${pct}%` }}
          transition={{ duration: 0.8, ease: 'easeOut' }}
        />
      </div>
    </div>
  );
}
