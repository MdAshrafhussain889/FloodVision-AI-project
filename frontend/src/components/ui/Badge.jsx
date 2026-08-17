const variants = {
  critical: 'bg-red-500/20 text-red-400 border-red-500/30',
  high: 'bg-orange-500/20 text-orange-400 border-orange-500/30',
  medium: 'bg-amber-500/20 text-amber-400 border-amber-500/30',
  low: 'bg-green-500/20 text-green-400 border-green-500/30',
  blue: 'bg-blue-500/20 text-blue-400 border-blue-500/30',
  sky: 'bg-sky-500/20 text-sky-400 border-sky-500/30',
  gray: 'bg-slate-500/20 text-slate-400 border-slate-500/30',
  red: 'bg-red-500/20 text-red-400 border-red-500/30',
  green: 'bg-green-500/20 text-green-400 border-green-500/30',
  amber: 'bg-amber-500/20 text-amber-400 border-amber-500/30',
};

const priorityMap = {
  CRITICAL: 'critical',
  HIGH: 'high',
  MEDIUM: 'medium',
  LOW: 'low',
};

export default function Badge({ children, variant = 'blue', priority, className = '' }) {
  const v = priority ? priorityMap[priority] || 'gray' : variant;
  return (
    <span className={`inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-semibold border ${variants[v] || variants.blue} ${className}`}>
      {children || priority}
    </span>
  );
}
