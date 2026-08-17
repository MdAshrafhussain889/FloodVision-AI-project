import { Link } from 'react-router-dom';
import { motion } from 'framer-motion';
import { Search, Shield, Droplets, Users, AlertTriangle, ArrowRight } from 'lucide-react';
import PageWrapper from '../components/layout/PageWrapper';
import Gauge from '../components/ui/Gauge';
import Card from '../components/ui/Card';

const stats = [
  { value: 88.0, label: 'Flood Detection F1', color: 'blue' },
  { value: 75.8, label: 'Water Segmentation IoU', color: 'sky' },
  { value: 83.9, label: 'Person Detection mAP', color: 'green' },
];

const stages = [
  { icon: Shield, title: 'Classify', model: 'EFV2-S', metric: 'F1: 0.880', color: 'text-blue-400' },
  { icon: Droplets, title: 'Segment', model: 'UNet-EFB4', metric: 'IoU: 0.758', color: 'text-sky-400' },
  { icon: Users, title: 'Detect', model: 'YOLO11m', metric: 'mAP: 0.839', color: 'text-green-400' },
  { icon: AlertTriangle, title: 'Prioritize', model: 'Risk Scoring', metric: '4 Levels', color: 'text-amber-400' },
];

const container = { hidden: {}, show: { transition: { staggerChildren: 0.1 } } };
const item = { hidden: { opacity: 0, y: 20 }, show: { opacity: 1, y: 0 } };

export default function Home() {
  return (
    <PageWrapper>
      {/* Hero */}
      <section className="relative overflow-hidden">
        <div className="absolute inset-0 bg-gradient-to-br from-dark-bg via-[#1E3A5F] to-[#0EA5E9]/30" />
        <div className="absolute inset-0 opacity-10">
          {[...Array(5)].map((_, i) => (
            <div
              key={i}
              className="absolute rounded-full border border-sky-400/30"
              style={{
                width: `${200 + i * 150}px`,
                height: `${200 + i * 150}px`,
                top: '50%',
                left: '50%',
                transform: 'translate(-50%, -50%)',
              }}
            />
          ))}
        </div>
        <div className="relative max-w-4xl mx-auto px-4 sm:px-6 lg:px-8 py-24 sm:py-32 text-center">
          <motion.div initial={{ opacity: 0, y: 30 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.6 }}>
            <span className="inline-flex items-center gap-2 px-4 py-1.5 rounded-full bg-sky-500/10 border border-sky-500/20 text-sky-400 text-sm mb-6">
              AI-Powered Disaster Response
            </span>
            <h1 className="text-4xl sm:text-6xl font-extrabold text-white mb-4 tracking-tight">
              FloodVision AI
            </h1>
            <p className="text-xl sm:text-2xl text-sky-200/80 font-light mb-4">
              Intelligent Flood Victim Prioritization System
            </p>
            <p className="text-base text-slate-400 max-w-2xl mx-auto mb-8">
              Deep learning pipeline that detects floods, segments water, identifies victims, and prioritizes rescue — all in real-time.
            </p>
            <div className="flex flex-wrap justify-center gap-4">
              <Link
                to="/analyze"
                className="inline-flex items-center gap-2 px-8 py-3 bg-primary text-white font-semibold rounded-lg hover:bg-blue-600 transition-all hover:shadow-lg hover:shadow-primary/25 no-underline"
              >
                <Search className="w-4 h-4" /> Try Live Demo <ArrowRight className="w-4 h-4" />
              </Link>
              <Link
                to="/research"
                className="inline-flex items-center gap-2 px-8 py-3 border border-slate-600 text-white rounded-lg hover:bg-white/5 transition-all no-underline"
              >
                Read the Research
              </Link>
            </div>
          </motion.div>
        </div>
      </section>

      {/* Stats */}
      <section className="max-w-5xl mx-auto px-4 sm:px-6 lg:px-8 -mt-8 relative z-10">
        <motion.div variants={container} initial="hidden" whileInView="show" viewport={{ once: true }} className="grid grid-cols-1 sm:grid-cols-3 gap-4">
          {stats.map((s) => (
            <motion.div key={s.label} variants={item}>
              <Card className="flex flex-col items-center py-8">
                <Gauge value={s.value} color={s.color} size={120} label={s.label} />
              </Card>
            </motion.div>
          ))}
        </motion.div>
      </section>

      {/* How It Works */}
      <section className="max-w-5xl mx-auto px-4 sm:px-6 lg:px-8 py-20">
        <h2 className="text-2xl sm:text-3xl font-bold text-white text-center mb-12">How It Works</h2>
        <motion.div variants={container} initial="hidden" whileInView="show" viewport={{ once: true }} className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          {stages.map((s, i) => (
            <motion.div key={s.title} variants={item}>
              <Card className="text-left relative">
                {i < 3 && (
                  <div className="hidden lg:block absolute -right-4 top-1/2 -translate-y-1/2 z-10">
                    <ArrowRight className="w-4 h-4 text-slate-600" />
                  </div>
                )}
                <s.icon className={`w-10 h-10 ${s.color} mb-3`} />
                <h3 className="text-white font-semibold text-lg mb-1">{s.title}</h3>
                <p className="text-slate-400 text-sm mb-3">{s.model}</p>
                <span className="text-xs font-mono px-2 py-1 rounded bg-white/5 text-slate-300">{s.metric}</span>
              </Card>
            </motion.div>
          ))}
        </motion.div>
      </section>

      {/* Architecture */}
      <section className="max-w-4xl mx-auto px-4 sm:px-6 lg:px-8 pb-20">
        <h2 className="text-2xl sm:text-3xl font-bold text-white text-center mb-12">Architecture</h2>
        <Card hover={false} className="overflow-x-auto">
          <div className="flex items-center justify-center gap-2 py-4 min-w-[600px]">
            {['Input Image', 'Classifier', 'Segmenter', 'Detector', 'Victim Clf', 'Priority List'].map((label, i) => (
              <div key={label} className="flex items-center gap-2">
                <div className={`px-4 py-3 rounded-lg text-sm font-medium whitespace-nowrap ${
                  i === 0 ? 'bg-slate-700 text-slate-300' :
                  i === 5 ? 'bg-primary/20 text-primary border border-primary/30' :
                  'bg-dark-bg border border-dark-border text-white'
                }`}>
                  {label}
                </div>
                {i < 5 && (
                  <svg width="24" height="12" className="text-slate-600 shrink-0">
                    <line x1="0" y1="6" x2="20" y2="6" stroke="currentColor" strokeWidth="2" strokeDasharray="4 3" className="animate-dash-flow" />
                    <polygon points="20,2 24,6 20,10" fill="currentColor" />
                  </svg>
                )}
              </div>
            ))}
          </div>
          <div className="flex justify-center gap-6 mt-2 text-xs text-slate-500">
            <span className="flex items-center gap-1">
              <span className="w-2 h-2 rounded-full bg-sky-400" /> No Flood → skip
            </span>
            <span className="flex items-center gap-1">
              <span className="w-2 h-2 rounded-full bg-primary" /> Full pipeline
            </span>
          </div>
        </Card>
      </section>
    </PageWrapper>
  );
}
