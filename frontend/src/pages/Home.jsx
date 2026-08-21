import { Link } from 'react-router-dom';
import { motion } from 'framer-motion';
import { Search, Shield, Droplets, Users, AlertTriangle, ArrowRight, Zap, Cpu, Activity } from 'lucide-react';
import PageWrapper from '../components/layout/PageWrapper';
import MetricCard from '../components/ui/MetricCard';
import Card from '../components/ui/Card';


const capabilities = [
  {
    icon: Shield,
    title: 'Flood Classification',
    description: 'EfficientNetV2-Small binary classifier gates the entire pipeline.',
    metric: 'F1: 0.880',
    color: '#3B82F6',
  },
  {
    icon: Droplets,
    title: 'Water Segmentation',
    description: 'UNet with EfficientNet-B4 encoder produces pixel-level water masks.',
    metric: 'IoU: 0.758',
    color: '#0EA5E9',
  },
  {
    icon: Users,
    title: 'Person Detection',
    description: 'YOLO11m detects persons with bounding boxes and confidence scores.',
    metric: 'mAP: 0.839',
    color: '#22C55E',
  },
  {
    icon: AlertTriangle,
    title: 'Rescue Prioritization',
    description: 'Multi-factor risk scoring ranks detected persons by urgency.',
    metric: '4 Priority Levels',
    color: '#F59E0B',
  },
];

const pipelineStages = [
  { label: 'Input', icon: '📷' },
  { label: 'Classifier', icon: Shield },
  { label: 'Segmenter', icon: Droplets },
  { label: 'Detector', icon: Users },
  { label: 'Victim Clf', icon: AlertTriangle },
  { label: 'Risk Score', icon: Activity },
  { label: 'Priority List', icon: ArrowRight },
];

const deploymentStats = [
  { icon: Cpu, label: 'GPU', value: 'Tesla V100', subtitle: '16GB VRAM', color: 'cyan' },
  { icon: Zap, label: 'Latency', value: '~4.5s', subtitle: 'Per image (full pipeline)', color: 'amber' },
  { icon: Activity, label: 'Models', value: '4', subtitle: 'EFV2-S · UNet · YOLO11m · ResNet-18', color: 'green' },
  { icon: Shield, label: 'Accuracy', value: '88.0', subtitle: 'Classification F1 (Macro)', color: 'blue' },
];

const container = { hidden: {}, show: { transition: { staggerChildren: 0.08 } } };
const item = { hidden: { opacity: 0, y: 24 }, show: { opacity: 1, y: 0 } };

export default function Home() {
  return (
    <PageWrapper>
      <section className="relative overflow-hidden">
        <div className="absolute inset-0 bg-gradient-to-br from-sky-50 via-white to-blue-50" />
        <div className="absolute inset-0">
          <div className="absolute top-1/4 left-1/2 -translate-x-1/2 w-[800px] h-[600px] rounded-full bg-sky-200/20 blur-[120px]" />
          <div className="absolute top-1/3 left-1/3 w-[400px] h-[400px] rounded-full bg-blue-200/15 blur-[100px]" />
        </div>

        <div className="relative max-w-5xl mx-auto px-4 sm:px-6 lg:px-8 pt-28 pb-20 sm:pt-36 sm:pb-28 text-center">
          <motion.div initial={{ opacity: 0, y: 30 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.7 }}>
            <div className="inline-flex items-center gap-2 px-4 py-1.5 rounded-full bg-sky-50 border border-sky-200 text-sky-600 text-xs font-medium mb-8">
              <span className="w-1.5 h-1.5 rounded-full bg-sky-400 animate-pulse" />
              AI-Powered Disaster Response
            </div>

            <h1 className="text-5xl sm:text-7xl font-extrabold text-slate-900 mb-6 tracking-tighter leading-[1.1]">
              FloodVision{' '}
              <span className="bg-gradient-to-r from-sky-500 via-blue-500 to-cyan-500 bg-clip-text text-transparent">AI</span>
            </h1>

            <p className="text-lg sm:text-xl text-slate-600 max-w-2xl mx-auto mb-4 leading-relaxed">
              AI-powered flood victim detection and rescue prioritization system.
              Classifies floods, segments water, detects persons, and ranks rescue urgency — all in real-time.
            </p>

            <p className="text-sm text-slate-500 max-w-xl mx-auto mb-10">
              4-stage deep learning pipeline · 3 trained models · Multi-factor risk scoring · IEEE-ready architecture
            </p>

            <div className="flex flex-wrap justify-center gap-4">
              <Link
                to="/analyze"
                className="group inline-flex items-center gap-2.5 px-8 py-3.5 bg-primary text-white font-semibold rounded-2xl hover:bg-blue-600 transition-all duration-200 hover:shadow-lg hover:shadow-primary/25 no-underline text-sm"
              >
                <Search className="w-4 h-4" />
                Start Analysis
                <ArrowRight className="w-4 h-4 group-hover:translate-x-0.5 transition-transform" />
              </Link>
              <Link
                to="/research"
                className="inline-flex items-center gap-2.5 px-8 py-3.5 border border-slate-200 text-slate-600 rounded-2xl hover:bg-slate-100 hover:text-slate-800 transition-all duration-200 no-underline text-sm"
              >
                View Research
              </Link>
            </div>
          </motion.div>
        </div>
      </section>

      <section className="max-w-6xl mx-auto px-4 sm:px-6 lg:px-8 -mt-4 relative z-10">
        <motion.div variants={container} initial="hidden" whileInView="show" viewport={{ once: true, margin: '-50px' }} className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          {capabilities.map((cap) => (
            <motion.div key={cap.title} variants={item}>
              <Card accent={cap.color}>
                <div className="flex items-center gap-3 mb-4">
                  <div className="w-12 h-12 rounded-xl flex items-center justify-center"
                    style={{ background: `${cap.color}12` }}>
                    <cap.icon className="w-5 h-5" style={{ color: cap.color }} />
                  </div>
                  <span className="text-xs font-mono font-medium text-slate-400 uppercase tracking-wider">{cap.metric}</span>
                </div>
                <h3 className="text-slate-800 font-semibold mb-1.5">{cap.title}</h3>
                <p className="text-sm text-slate-600 leading-relaxed">{cap.description}</p>
              </Card>
            </motion.div>
          ))}
        </motion.div>
      </section>

      <section className="max-w-5xl mx-auto px-4 sm:px-6 lg:px-8 py-24">
        <motion.div initial={{ opacity: 0, y: 20 }} whileInView={{ opacity: 1, y: 0 }} viewport={{ once: true }}>
          <div className="text-center mb-12">
            <h2 className="text-3xl font-bold text-slate-800 mb-3 tracking-tight">Pipeline Architecture</h2>
            <p className="text-slate-500 text-sm">End-to-end data flow from input to priority ranking</p>
          </div>

          <Card hover={false} className="overflow-x-auto">
            <div className="flex items-center justify-center gap-1.5 py-6 min-w-[700px] px-4">
              {pipelineStages.map((stage, i) => (
                <div key={stage.label} className="flex items-center gap-1.5">
                  <div className={`flex items-center gap-2 px-4 py-3 rounded-xl text-sm font-medium whitespace-nowrap border transition-colors ${
                    i === 0
                      ? 'bg-slate-50 border-slate-200 text-slate-500'
                      : i === pipelineStages.length - 1
                      ? 'bg-sky-50 border-sky-200 text-sky-700'
                      : 'bg-white border-slate-200 text-slate-700 hover:bg-slate-50'
                  }`}>
                    {typeof stage.icon === 'string' ? (
                      <span className="text-base">{stage.icon}</span>
                    ) : (
                      <stage.icon className="w-4 h-4" />
                    )}
                    {stage.label}
                  </div>
                  {i < pipelineStages.length - 1 && (
                    <svg width="20" height="10" className="text-slate-300 shrink-0">
                      <line x1="0" y1="5" x2="16" y2="5" stroke="currentColor" strokeWidth="1.5" strokeDasharray="3 2" className="animate-dash-flow" />
                      <polygon points="16,1 20,5 16,9" fill="currentColor" />
                    </svg>
                  )}
                </div>
              ))}
            </div>
            <div className="flex justify-center gap-6 text-xs text-slate-400 border-t border-slate-100 pt-4">
              <span className="flex items-center gap-1.5">
                <span className="w-2 h-2 rounded-full bg-red-400/60" /> No Flood → Pipeline stops
              </span>
              <span className="flex items-center gap-1.5">
                <span className="w-2 h-2 rounded-full bg-primary/60" /> Full pipeline
              </span>
            </div>
          </Card>
        </motion.div>
      </section>

      <section className="max-w-5xl mx-auto px-4 sm:px-6 lg:px-8 pb-24">
        <motion.div initial={{ opacity: 0, y: 20 }} whileInView={{ opacity: 1, y: 0 }} viewport={{ once: true }}>
          <div className="text-center mb-12">
            <h2 className="text-3xl font-bold text-slate-800 mb-3 tracking-tight">Deployment</h2>
            <p className="text-slate-500 text-sm">Real-time inference pipeline</p>
          </div>

          <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
            {deploymentStats.map((stat) => (
              <MetricCard
                key={stat.label}
                label={stat.label}
                value={stat.value}
                unit=""
                color={stat.color}
                icon={stat.icon}
                subtitle={stat.subtitle}
              />
            ))}
          </div>
        </motion.div>
      </section>
    </PageWrapper>
  );
}
