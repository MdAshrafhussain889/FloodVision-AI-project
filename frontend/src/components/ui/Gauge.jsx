import { motion } from 'framer-motion';

const colorMap = {
  blue: '#3B82F6',
  sky: '#38BDF8',
  green: '#22C55E',
  red: '#EF4444',
  amber: '#F59E0B',
  purple: '#A855F7',
  gray: '#64748B',
};

export default function Gauge({ value, max = 100, label, color = 'blue', size = 120, unit = '%', showValue = true }) {
  const radius = (size - 12) / 2;
  const circumference = 2 * Math.PI * radius;
  const pct = Math.min(value / max, 1);
  const offset = circumference * (1 - pct);
  const strokeColor = colorMap[color] || color;

  return (
    <div className="flex flex-col items-center gap-2">
      <div className="relative" style={{ width: size, height: size }}>
        <svg width={size} height={size} className="-rotate-90">
          <circle cx={size / 2} cy={size / 2} r={radius} fill="none" stroke="#1E293B" strokeWidth="8" />
          <motion.circle
            cx={size / 2}
            cy={size / 2}
            r={radius}
            fill="none"
            stroke={strokeColor}
            strokeWidth="8"
            strokeLinecap="round"
            strokeDasharray={circumference}
            initial={{ strokeDashoffset: circumference }}
            animate={{ strokeDashoffset: offset }}
            transition={{ duration: 1, ease: 'easeOut' }}
          />
        </svg>
        {showValue && (
          <div className="absolute inset-0 flex flex-col items-center justify-center">
            <span className="text-xl font-bold text-white font-mono">
              {typeof value === 'number' ? (max === 100 ? value.toFixed(1) : value) : value}
            </span>
            <span className="text-xs text-slate-400">{unit}</span>
          </div>
        )}
      </div>
      {label && <span className="text-sm text-slate-400 text-center">{label}</span>}
    </div>
  );
}
