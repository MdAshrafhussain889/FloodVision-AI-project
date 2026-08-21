import { motion } from 'framer-motion';

export default function TabBar({ tabs, activeTab, onTabChange }) {
  return (
    <div className="inline-flex rounded-2xl bg-slate-100 border border-slate-200 p-1">
      {tabs.map(({ id, label, icon: Icon }) => (
        <button
          key={id}
          onClick={() => onTabChange(id)}
          className={`relative flex items-center gap-2 px-5 py-2.5 rounded-xl text-sm font-medium transition-colors duration-200 ${
            activeTab === id ? 'text-sky-700' : 'text-slate-500 hover:text-slate-700'
          }`}
        >
          {activeTab === id && (
            <motion.div
              layoutId="tab-indicator"
              className="absolute inset-0 rounded-xl bg-white shadow-sm border border-slate-200"
              transition={{ type: 'spring', stiffness: 400, damping: 30 }}
            />
          )}
          <span className="relative flex items-center gap-2">
            <Icon className="w-4 h-4" />
            {label}
          </span>
        </button>
      ))}
    </div>
  );
}
