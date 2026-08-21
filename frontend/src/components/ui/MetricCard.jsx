import { motion } from 'framer-motion';

const colorMap = {
  blue: { ring: '#3B82F6', bg: 'rgba(59,130,246,0.06)', glow: 'rgba(59,130,246,0.08)' },
  sky: { ring: '#0EA5E9', bg: 'rgba(14,165,233,0.06)', glow: 'rgba(14,165,233,0.08)' },
  green: { ring: '#22C55E', bg: 'rgba(34,197,94,0.06)', glow: 'rgba(34,197,94,0.08)' },
  red: { ring: '#EF4444', bg: 'rgba(239,68,68,0.06)', glow: 'rgba(239,68,68,0.08)' },
  amber: { ring: '#F59E0B', bg: 'rgba(245,158,11,0.06)', glow: 'rgba(245,158,11,0.08)' },
  purple: { ring: '#A855F7', bg: 'rgba(168,85,247,0.06)', glow: 'rgba(168,85,247,0.08)' },
  cyan: { ring: '#06B6D4', bg: 'rgba(6,182,212,0.06)', glow: 'rgba(6,182,212,0.08)' },
  orange: { ring: '#F97316', bg: 'rgba(249,115,22,0.06)', glow: 'rgba(249,115,22,0.08)' },
};

export default function MetricCard({ label, value, unit = '%', color = 'blue', icon: Icon, subtitle, className = '' }) {
  const c = colorMap[color] || colorMap.blue;

  return (
    <motion.div
      whileHover={{ y: -2, boxShadow: `0 8px 32px ${c.glow}` }}
      transition={{ duration: 0.2 }}
      className={`relative overflow-hidden rounded-2xl p-5 border border-slate-200 bg-white ${className}`}
    >
      <div className="absolute top-0 right-0 w-24 h-24 opacity-[0.06]"
        style={{ background: `radial-gradient(circle, ${c.ring}, transparent)` }} />

      <div className="flex items-start justify-between mb-3">
        <span className="text-xs font-medium uppercase tracking-wider text-slate-400">{label}</span>
        {Icon && (
          <div className="w-8 h-8 rounded-lg flex items-center justify-center" style={{ background: c.bg }}>
            <Icon className="w-4 h-4" style={{ color: c.ring }} />
          </div>
        )}
      </div>

      <div className="flex items-baseline gap-1">
        <span className="text-3xl font-bold text-slate-800 font-mono tracking-tight">{value}</span>
        {unit && <span className="text-sm font-medium text-slate-400">{unit}</span>}
      </div>

      {subtitle && (
        <p className="text-xs text-slate-500 mt-2">{subtitle}</p>
      )}
    </motion.div>
  );
}
