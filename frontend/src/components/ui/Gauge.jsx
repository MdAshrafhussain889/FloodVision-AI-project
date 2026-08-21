import { motion } from 'framer-motion';

const colorMap = {
  blue: '#3B82F6',
  sky: '#0EA5E9',
  green: '#22C55E',
  red: '#EF4444',
  amber: '#F59E0B',
  purple: '#A855F7',
  cyan: '#06B6D4',
  orange: '#F97316',
  gray: '#64748B',
};

export default function Gauge({ value, max = 100, label, color = 'blue', size = 120, unit = '%', showValue = true }) {
  const radius = (size - 14) / 2;
  const circumference = 2 * Math.PI * radius;
  const pct = Math.min(value / max, 1);
  const offset = circumference * (1 - pct);
  const strokeColor = colorMap[color] || color;

  const displayValue = typeof value === 'number'
    ? (Number.isInteger(value) ? value.toString() : value.toFixed(1))
    : value;

  return (
    <div className="flex flex-col items-center gap-2">
      <div className="relative" style={{ width: size, height: size }}>
        <svg width={size} height={size} className="-rotate-90">
          <circle cx={size / 2} cy={size / 2} r={radius} fill="none" stroke="#E2E8F0" strokeWidth="7" />
          <motion.circle
            cx={size / 2}
            cy={size / 2}
            r={radius}
            fill="none"
            stroke={strokeColor}
            strokeWidth="7"
            strokeLinecap="round"
            strokeDasharray={circumference}
            initial={{ strokeDashoffset: circumference }}
            animate={{ strokeDashoffset: offset }}
            transition={{ duration: 1.2, ease: 'easeOut' }}
          />
        </svg>
        {showValue && (
          <div className="absolute inset-0 flex flex-col items-center justify-center">
            <span className="text-xl font-bold text-slate-800 font-mono tracking-tight">
              {displayValue}
            </span>
            <span className="text-[10px] text-slate-400 uppercase tracking-wider">{unit}</span>
          </div>
        )}
      </div>
      {label && <span className="text-xs text-slate-500 text-center font-medium">{label}</span>}
    </div>
  );
}
