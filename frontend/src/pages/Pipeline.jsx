import { useState } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import { Shield, Droplets, Users, AlertTriangle, ChevronDown, ChevronRight } from 'lucide-react';
import PageWrapper from '../components/layout/PageWrapper';
import Card from '../components/ui/Card';
import Badge from '../components/ui/Badge';
import ProgressBar from '../components/ui/ProgressBar';

const stages = [
  {
    icon: Shield,
    color: 'text-blue-400',
    borderColor: 'border-blue-500/30',
    title: 'Flood Classification',
    model: 'EfficientNetV2-Small',
    metric: { label: 'F1', value: '0.880' },
    details: [
      { label: 'Training Data', value: 'MEDIC (45,528 images)' },
      { label: 'Validation', value: 'sen1floods11 (54 images)' },
      { label: 'Inference Time', value: '~150ms' },
      { label: 'Output', value: 'Binary flood/non-flood + probability (0-1)' },
    ],
    description: 'Classifies whether an image contains a flood scene. Uses binary cross-entropy loss. All subsequent stages only run if flood probability exceeds 0.50.',
  },
  {
    icon: Droplets,
    color: 'text-sky-400',
    borderColor: 'border-sky-500/30',
    title: 'Water Segmentation',
    model: 'UNet (EfficientNet-B4 encoder)',
    metric: { label: 'IoU', value: '0.758' },
    details: [
      { label: 'Training Data', value: 'FloodNet (1,445 images)' },
      { label: 'Threshold', value: '0.50' },
      { label: 'Inference Time', value: '~850ms' },
      { label: 'Output', value: 'Binary water mask + blue overlay' },
    ],
    description: 'Pixel-wise water segmentation. Generates a soft sigmoid mask, binarized at 0.50, then upscaled to full resolution. Connected components filter removes speckles.',
  },
  {
    icon: Users,
    color: 'text-green-400',
    borderColor: 'border-green-500/30',
    title: 'Person Detection',
    model: 'YOLOv11m',
    metric: { label: 'mAP50', value: '0.839' },
    details: [
      { label: 'Training Data', value: 'Monpara (1,501 train images)' },
      { label: 'Confidence Threshold', value: '0.50' },
      { label: 'Inference Time', value: '~3.5s' },
      { label: 'Output', value: 'Bounding boxes + confidence scores' },
    ],
    description: 'Detects persons in flood scenes using YOLO. Each detected person is cropped and passed to the victim classifier. Water overlap is computed from the segmentation mask.',
  },
  {
    icon: AlertTriangle,
    color: 'text-amber-400',
    borderColor: 'border-amber-500/30',
    title: 'Victim Prioritization',
    model: 'ResNet-18 + Risk Scoring',
    metric: { label: 'F1', value: '0.663' },
    details: [
      { label: 'Victim Classifier', value: 'ResNet-18 (water-overlap proxy labels)' },
      { label: 'Risk Score', value: 'Weighted composite (4 factors + bonus)' },
      { label: 'Inference Time', value: '~50ms per person' },
      { label: 'Output', value: 'Priority level (CRITICAL/HIGH/MEDIUM/LOW)' },
    ],
    description: 'Classifies whether each detected person is a victim needing assistance, then computes a composite risk score based on victim probability, water overlap, person size, and detector confidence.',
  },
];

const riskFactors = [
  { name: 'Victim Probability', weight: 35, color: '#EF4444' },
  { name: 'Water Overlap', weight: 30, color: '#38BDF8' },
  { name: 'Person Size', weight: 25, color: '#22C55E' },
  { name: 'Detector Confidence', weight: 10, color: '#64748B' },
];

const thresholds = [
  { level: 'CRITICAL', threshold: '≥ 70', color: 'critical' },
  { level: 'HIGH', threshold: '≥ 50', color: 'high' },
  { level: 'MEDIUM', threshold: '≥ 30', color: 'medium' },
  { level: 'LOW', threshold: '< 30', color: 'low' },
];

export default function Pipeline() {
  const [expanded, setExpanded] = useState(null);

  return (
    <PageWrapper>
      <div className="max-w-3xl mx-auto px-4 sm:px-6 lg:px-8 py-12">
        <div className="text-center mb-12">
          <h1 className="text-3xl sm:text-4xl font-bold text-white mb-3">How It Works</h1>
          <p className="text-slate-400">4-stage deep learning pipeline for flood triage</p>
        </div>

        {/* Pipeline Flow */}
        <div className="relative">
          {stages.map((stage, i) => (
            <div key={stage.title}>
              {/* Connector */}
              {i > 0 && (
                <div className="flex justify-center py-2">
                  <div className="relative">
                    <div className="w-0.5 h-8 bg-gradient-to-b from-dark-border to-slate-600" />
                    <div className="absolute bottom-0 left-1/2 -translate-x-1/2 w-0 h-0 border-l-[5px] border-r-[5px] border-t-[6px] border-transparent border-t-slate-600" />
                  </div>
                </div>
              )}

              {/* Stage Card */}
              <motion.div
                initial={{ opacity: 0, x: -20 }}
                whileInView={{ opacity: 1, x: 0 }}
                viewport={{ once: true }}
                transition={{ delay: i * 0.1 }}
              >
                <div className={`border rounded-xl transition-all ${stage.borderColor} bg-dark-card overflow-hidden`}>
                  <button
                    onClick={() => setExpanded(expanded === i ? null : i)}
                    className="w-full flex items-center gap-4 p-5 text-left"
                  >
                    <stage.icon className={`w-10 h-10 ${stage.color} shrink-0`} />
                    <div className="flex-1 min-w-0">
                      <div className="flex items-center gap-2 mb-1">
                        <span className="text-xs text-slate-500 font-mono">STAGE {i + 1}</span>
                      </div>
                      <h3 className="text-white font-semibold">{stage.title}</h3>
                      <p className="text-sm text-slate-400">{stage.model}</p>
                    </div>
                    <Badge variant="blue" className="shrink-0">
                      {stage.metric.label}: {stage.metric.value}
                    </Badge>
                    {expanded === i ? (
                      <ChevronDown className="w-5 h-5 text-slate-400 shrink-0" />
                    ) : (
                      <ChevronRight className="w-5 h-5 text-slate-400 shrink-0" />
                    )}
                  </button>

                  <AnimatePresence>
                    {expanded === i && (
                      <motion.div
                        initial={{ height: 0, opacity: 0 }}
                        animate={{ height: 'auto', opacity: 1 }}
                        exit={{ height: 0, opacity: 0 }}
                        transition={{ duration: 0.2 }}
                        className="overflow-hidden"
                      >
                        <div className="px-5 pb-5 border-t border-dark-border pt-4">
                          <p className="text-sm text-slate-300 mb-4">{stage.description}</p>
                          <div className="grid grid-cols-2 gap-3">
                            {stage.details.map((d) => (
                              <div key={d.label}>
                                <span className="text-xs text-slate-500">{d.label}</span>
                                <p className="text-sm text-white font-mono">{d.value}</p>
                              </div>
                            ))}
                          </div>
                        </div>
                      </motion.div>
                    )}
                  </AnimatePresence>
                </div>
              </motion.div>
            </div>
          ))}
        </div>

        {/* Conditional Branch */}
        <div className="flex items-center justify-center gap-3 mt-4 text-xs text-slate-500">
          <span className="px-3 py-1 rounded-full bg-red-500/10 border border-red-500/20 text-red-400">
            No Flood → Pipeline stops
          </span>
          <span className="px-3 py-1 rounded-full bg-green-500/10 border border-green-500/20 text-green-400">
            Flood → Continue to next stage
          </span>
        </div>

        {/* Risk Score Formula */}
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true }}
          className="mt-12"
        >
          <Card hover={false}>
            <h2 className="text-xl font-semibold text-white mb-6">Risk Score Formula</h2>

            <div className="bg-dark-bg rounded-lg p-4 mb-6 font-mono text-sm">
              <div className="text-slate-300">
                <span className="text-primary">Risk</span> = <span className="text-red-400">0.35 × victim_prob</span>
              </div>
              <div className="text-slate-300 ml-6">+ <span className="text-sky-400">0.30 × water_overlap</span></div>
              <div className="text-slate-300 ml-6">+ <span className="text-green-400">0.25 × person_size</span></div>
              <div className="text-slate-300 ml-6">+ <span className="text-slate-400">0.10 × detector_confidence</span></div>
              <div className="text-slate-300 ml-6">+ <span className="text-purple-400">10.0 (interaction bonus)</span></div>
            </div>

            <h3 className="text-sm font-medium text-slate-300 mb-3">Factor Weights</h3>
            <div className="space-y-3 mb-6">
              {riskFactors.map((f) => (
                <div key={f.name} className="flex items-center gap-3">
                  <div className="w-2 h-2 rounded-full shrink-0" style={{ background: f.color }} />
                  <span className="text-sm text-slate-300 w-44">{f.name}</span>
                  <div className="flex-1">
                    <ProgressBar value={f.weight} color={f.color} height={10} showValue={false} />
                  </div>
                  <span className="text-sm font-mono text-white w-10 text-right">{f.weight}%</span>
                </div>
              ))}
            </div>

            <div className="bg-dark-bg rounded-lg p-3 mb-6 text-xs text-slate-400">
              <span className="text-purple-400 font-semibold">Interaction Bonus (+10 pts):</span> Applied when victim probability &gt; 0.5 AND water overlap &gt; 0.5. Captures the "deeply submerged victim" edge case that linear scoring underestimates.
            </div>

            <h3 className="text-sm font-medium text-slate-300 mb-3">Priority Thresholds</h3>
            <div className="flex flex-wrap gap-3">
              {thresholds.map((t) => (
                <Badge key={t.level} priority={t.level} className="text-sm px-4 py-1.5">
                  {t.level} {t.threshold}
                </Badge>
              ))}
            </div>
          </Card>
        </motion.div>
      </div>
    </PageWrapper>
  );
}
