import { motion } from 'framer-motion';

export default function Card({ children, className = '', hover = true, onClick, accent }) {
  const accentStyle = accent
    ? { borderColor: `${accent}30`, background: `linear-gradient(135deg, ${accent}08, #FFFFFF)` }
    : {};

  return (
    <motion.div
      whileHover={hover ? { y: -3, boxShadow: '0 8px 40px rgba(0,0,0,0.08)' } : undefined}
      transition={{ duration: 0.2 }}
      onClick={onClick}
      className={`rounded-2xl border border-slate-200 shadow-sm p-5 ${onClick ? 'cursor-pointer' : ''} ${className}`}
      style={accentStyle || { background: '#FFFFFF' }}
    >
      {children}
    </motion.div>
  );
}
