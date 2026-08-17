import { motion } from 'framer-motion';

export default function Card({ children, className = '', hover = true, onClick }) {
  return (
    <motion.div
      whileHover={hover ? { y: -4, boxShadow: '0 4px 24px rgba(59,130,246,0.12)' } : undefined}
      transition={{ duration: 0.2 }}
      onClick={onClick}
      className={`bg-dark-card border border-dark-border rounded-xl p-5 ${onClick ? 'cursor-pointer' : ''} ${className}`}
    >
      {children}
    </motion.div>
  );
}
