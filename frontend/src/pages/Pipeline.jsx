import { useState } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import {
  Shield, Droplets, Users, AlertTriangle, GitBranch,
  Image as ImageIcon, Target, BarChart3, ChevronDown,
} from 'lucide-react';
import PageWrapper from '../components/layout/PageWrapper';
import Badge from '../components/ui/Badge';
import ProgressBar from '../components/ui/ProgressBar';

const stages = [
  {
    num: 1,
    icon: ImageIcon,
    color: '#64748B',
    badgeVariant: 'gray',
    title: 'Input Image',
    model: 'RGB PIL Image',
    details: [
      { label: 'Input', value: 'RGB image (any resolution)' },
      { label: 'Preprocessing', value: 'EXIF transpose → RGB convert' },
      { label: 'Max Size', value: '50M pixels' },
    ],
    description: 'User uploads an RGB image. The API validates format, checks size limits, and converts to PIL Image.',
    output: 'PIL Image (RGB)',
    threshold: '—',
    latency: '—',
    isInput: true,
  },
  {
    num: 2,
    icon: Shield,
    color: '#3B82F6',
    badgeVariant: 'blue',
    title: 'Flood Classification',
    model: 'EfficientNetV2-Small',
    details: [
      { label: 'Model', value: 'EfficientNetV2-Small (2-class)' },
      { label: 'Training', value: 'MEDIC (45,528 images)' },
      { label: 'Threshold', value: 'flood_prob ≥ 0.50' },
      { label: 'Metric', value: 'F1: 0.880, AUC: 0.957' },
    ],
    description: 'Binary classifier gates the entire pipeline. If flood probability < 0.50, processing stops immediately — no water segmentation, no detection.',
    output: 'is_flood: bool + flood_probability',
    threshold: '0.50',
    latency: '~150ms',
  },
  {
    num: 3,
    icon: Droplets,
    color: '#0EA5E9',
    badgeVariant: 'sky',
    title: 'Water Segmentation',
    model: 'UNet (EfficientNet-B4)',
    details: [
      { label: 'Model', value: 'UNet + EfficientNet-B4 encoder' },
      { label: 'Training', value: 'FloodNet (1,445 drone images)' },
      { label: 'Threshold', value: 'sigmoid > 0.10 → water' },
      { label: 'Fallback', value: 'Classical blue-dominance if sigmoid < 0.15' },
      { label: 'Metric', value: 'IoU: 0.758' },
    ],
    description: 'Generates a per-pixel sigmoid water mask. When the model detects water (peak sigmoid ≥ 0.15), it binarizes at 0.10. For out-of-domain images where the model peak is < 0.15, a classical blue-dominance + darkness detector takes over.',
    output: 'Binary water mask + water_coverage_pct',
    threshold: '0.10 (model) / 0.15 (fallback gate)',
    latency: '~850ms',
  },
  {
    num: 4,
    icon: Users,
    color: '#22C55E',
    badgeVariant: 'green',
    title: 'Person Detection',
    model: 'YOLOv11m',
    details: [
      { label: 'Model', value: 'YOLOv11m (fine-tuned)' },
      { label: 'Training', value: 'Monpara (1,501 train images)' },
      { label: 'Confidence', value: '≥ 0.50' },
      { label: 'IoU NMS', value: '0.50' },
      { label: 'Metric', value: 'mAP50: 0.839' },
    ],
    description: 'YOLO detects all persons in the flood scene. Each detection produces a bounding box with a confidence score.',
    output: 'Bounding boxes[] + confidence[]',
    threshold: '0.50',
    latency: '~3,500ms',
  },
  {
    num: 5,
    icon: Target,
    color: '#06B6D4',
    badgeVariant: 'sky',
    title: 'Water Overlap',
    model: 'Dilated Bbox-Mask Intersection',
    details: [
      { label: 'Method', value: 'Dilate bbox by 30%, then map to mask' },
      { label: 'Computation', value: 'water_pixels_in_dilated_bbox / dilated_area' },
      { label: 'Padding', value: '30% of bbox extent on each side' },
      { label: 'Range', value: '0.0 (dry) → 1.0 (fully submerged)' },
    ],
    description: 'For each detected person, the bounding box is dilated by 30% to capture surrounding water before mapping to the segmentation mask. This prevents tight YOLO boxes (e.g. around an almost-submerged person\'s head) from missing the water they are standing in.',
    output: 'water_overlap: float (0-1) per person',
    threshold: '—',
    latency: '<1ms',
  },
  {
    num: 6,
    icon: AlertTriangle,
    color: '#A855F7',
    badgeVariant: 'purple',
    title: 'Victim Label',
    model: 'Water Overlap ≥ 0.20',
    details: [
      { label: 'Rule', value: 'water_overlap ≥ 0.20 → VICTIM' },
      { label: 'Auxiliary', value: 'ResNet-18 classifier provides victim_probability (risk scoring only)' },
      { label: 'Rationale', value: 'Proven 100% recall vs 53% from classifier on proxy labels' },
      { label: 'Threshold', value: 'Tuned via sweep (0.10–0.40)' },
    ],
    description: 'A person is labeled VICTIM if their bounding box overlaps the water mask by ≥ 20%. The victim classifier (ResNet-18) still runs but its output is only used as an auxiliary signal in risk scoring — it does NOT determine the label.',
    output: 'is_victim: bool per person',
    threshold: '0.20',
    latency: '~50ms/person',
  },
  {
    num: 7,
    icon: BarChart3,
    color: '#F59E0B',
    badgeVariant: 'amber',
    title: 'Risk Score + Priority',
    model: 'Weighted Composite (V2)',
    details: [
      { label: 'Formula', value: '0.45×water_overlap + 0.25×person_size + 0.20×detector_conf + 0.10×victim_prob' },
      { label: 'Victim Floor', value: 'Confirmed victims always score ≥ 35 (MEDIUM minimum)' },
      { label: 'Bonus', value: '+10 pts when is_victim AND water_overlap > 0.5' },
      { label: 'CRITICAL', value: '≥ 70' },
      { label: 'HIGH', value: '≥ 50' },
      { label: 'MEDIUM', value: '≥ 30' },
      { label: 'LOW', value: '< 30' },
    ],
    description: 'A composite risk score (0–100) is computed from four weighted factors. Water overlap is the dominant signal. Confirmed victims receive a minimum score floor so they are never incorrectly ranked LOW. An interaction bonus rewards deeply submerged victims.',
    output: 'risk_score: float, priority: string, ranked_persons[]',
    threshold: 'CRITICAL≥70, HIGH≥50, MEDIUM≥30, LOW<30',
    latency: '<1ms',
  },
];

const riskFactors = [
  { name: 'Water Overlap', weight: 45, color: '#0EA5E9' },
  { name: 'Person Size', weight: 25, color: '#22C55E' },
  { name: 'Detector Confidence', weight: 20, color: '#64748B' },
  { name: 'Victim Probability', weight: 10, color: '#EF4444' },
];

const container = { hidden: {}, show: { transition: { staggerChildren: 0.1 } } };
const item = { hidden: { opacity: 0, y: 24 }, show: { opacity: 1, y: 0, transition: { type: 'spring', stiffness: 300, damping: 24 } } };

function AnimatedConnector({ color }) {
  return (
    <div className="flex justify-center py-0.5">
      <svg width="2" height="32" className="overflow-visible">
        <line
          x1="1" y1="0" x2="1" y2="32"
          stroke={color || '#CBD5E1'}
          strokeWidth="1.5"
          strokeDasharray="4 4"
          className="animate-dash-flow-down"
        />
        <circle
          cx="1" cy="2" r="2"
          fill={color || '#CBD5E1'}
          className="animate-data-drop"
          style={{ filter: `drop-shadow(0 0 3px ${color || '#CBD5E1'})` }}
        />
      </svg>
    </div>
  );
}

function StageCard({ stage }) {
  const [detailsOpen, setDetailsOpen] = useState(false);

  return (
    <motion.div
      whileHover={{ y: -2, boxShadow: '0 8px 30px rgba(0,0,0,0.06)' }}
      transition={{ duration: 0.2 }}
      className={`relative rounded-2xl border overflow-hidden transition-colors ${
        stage.isInput
          ? 'border-white/30 bg-slate-50/70 backdrop-blur-xl'
          : 'border-white/30 bg-white/70 backdrop-blur-xl hover:border-white/50'
      }`}
    >
      <div className="flex items-center gap-4 p-5">
        <div
          className="w-10 h-10 rounded-xl flex items-center justify-center shrink-0 font-bold text-sm font-mono"
          style={{ background: `${stage.color}12`, color: stage.color }}
        >
          {stage.num}
        </div>

        <div className="flex-1 min-w-0">
          <div className="flex items-center gap-2">
            <h3 className="text-slate-800 font-semibold">{stage.title}</h3>
            {stage.isInput && <ImageIcon className="w-3.5 h-3.5 text-slate-400" />}
          </div>
          <p className="text-sm text-slate-500 mt-0.5">{stage.model}</p>
        </div>

        <div className="hidden sm:flex items-center gap-4 shrink-0">
          {stage.threshold !== '—' && (
            <div className="text-right">
              <span className="text-[10px] text-slate-400 uppercase tracking-wider block">Threshold</span>
              <span className="text-xs font-mono text-slate-800">{stage.threshold}</span>
            </div>
          )}
          {stage.latency !== '—' && (
            <div className="text-right">
              <span className="text-[10px] text-slate-400 uppercase tracking-wider block">Latency</span>
              <span className="text-xs font-mono text-slate-800">{stage.latency}</span>
            </div>
          )}
        </div>
      </div>

      <div className="px-5 pb-4 border-t border-slate-100 pt-3">
        <p className="text-sm text-slate-600 leading-relaxed">{stage.description}</p>

        <button
          onClick={() => setDetailsOpen(!detailsOpen)}
          className="flex items-center gap-1.5 mt-3 text-xs font-medium text-slate-400 hover:text-slate-600 transition-colors"
        >
          <motion.div animate={{ rotate: detailsOpen ? 180 : 0 }} transition={{ duration: 0.2 }}>
            <ChevronDown className="w-3.5 h-3.5" />
          </motion.div>
          Technical Details
        </button>

        <AnimatePresence initial={false}>
          {detailsOpen && (
            <motion.div
              initial={{ height: 0, opacity: 0 }}
              animate={{ height: 'auto', opacity: 1 }}
              exit={{ height: 0, opacity: 0 }}
              transition={{ duration: 0.25, ease: 'easeInOut' }}
              className="overflow-hidden"
            >
              <div className="pt-3 space-y-2">
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                  {stage.details.map((d) => (
                    <div key={d.label} className="flex items-start gap-2 text-xs">
                      <span className="text-slate-400 shrink-0 w-20">{d.label}</span>
                      <span className="text-slate-600 font-mono">{d.value}</span>
                    </div>
                  ))}
                </div>

                <div className="flex items-center gap-2 text-xs pt-1">
                  <span className="text-slate-400">Output:</span>
                  <Badge variant={stage.badgeVariant} className="font-mono">{stage.output}</Badge>
                </div>
              </div>
            </motion.div>
          )}
        </AnimatePresence>
      </div>
    </motion.div>
  );
}

export default function Pipeline() {
  return (
    <PageWrapper>
      <div className="max-w-4xl mx-auto px-4 sm:px-6 lg:px-8 py-8">
        <div className="text-center mb-12">
          <div className="inline-flex items-center gap-2 px-4 py-1.5 rounded-full bg-blue-50 border border-blue-200 text-blue-600 text-xs font-medium mb-4">
            <GitBranch className="w-3.5 h-3.5" />
            Architecture
          </div>
          <h1 className="text-3xl sm:text-4xl font-bold text-slate-800 mb-3 tracking-tighter">Pipeline Architecture</h1>
          <p className="text-slate-500 text-sm">7-stage data flow from input image to priority ranking</p>
        </div>

        <motion.div variants={container} initial="hidden" whileInView="show" viewport={{ once: true, margin: '-50px' }} className="space-y-0">
          {stages.map((stage, i) => (
            <motion.div key={stage.num} variants={item}>
              {i > 0 && <AnimatedConnector color={stage.color} />}
              <StageCard stage={stage} />
            </motion.div>
          ))}
        </motion.div>

        <motion.div initial={{ opacity: 0, y: 20 }} whileInView={{ opacity: 1, y: 0 }} viewport={{ once: true }} className="mt-12">
          <motion.div className="rounded-2xl border border-white/30 bg-white/70 backdrop-blur-xl p-5">
            <h2 className="text-lg font-semibold text-slate-800 mb-6">Risk Score Formula</h2>

            <div className="bg-white/50 backdrop-blur-sm rounded-xl p-4 mb-6 font-mono text-sm border border-white/20">
              <div className="text-slate-600">
                <span className="text-primary">Risk</span> = <span className="text-sky-500">0.45 × water_overlap</span>
              </div>
              <div className="text-slate-600 ml-6">+ <span className="text-green-500">0.25 × person_size</span></div>
              <div className="text-slate-600 ml-6">+ <span className="text-slate-500">0.20 × detector_confidence</span></div>
              <div className="text-slate-600 ml-6">+ <span className="text-red-500">0.10 × victim_prob</span></div>
              <div className="text-slate-600 ml-6">+ <span className="text-purple-500">10.0 (if is_victim + water &gt; 0.5)</span></div>
              <div className="text-slate-600 ml-6"><span className="text-amber-500">floor = 35.0</span> <span className="text-xs">(victims only)</span></div>
            </div>

            <h3 className="text-xs font-medium text-slate-500 mb-3 uppercase tracking-wider">Factor Weights</h3>
            <div className="space-y-3 mb-6">
              {riskFactors.map((f) => (
                <div key={f.name} className="flex items-center gap-3">
                  <div className="w-2 h-2 rounded-full shrink-0" style={{ background: f.color }} />
                  <span className="text-sm text-slate-600 w-44">{f.name}</span>
                  <div className="flex-1">
                    <ProgressBar value={f.weight} color={f.color} height={8} showValue={false} />
                  </div>
                  <span className="text-sm font-mono text-slate-800 w-10 text-right">{f.weight}%</span>
                </div>
              ))}
            </div>

            <div className="bg-white/50 backdrop-blur-sm rounded-xl p-3 text-xs text-slate-500 border border-white/20">
              <span className="text-purple-600 font-semibold">Interaction Bonus (+10 pts):</span> Applied when the person is a confirmed victim (water_overlap ≥ 0.20) AND water overlap &gt; 0.5. Rewards deeply submerged victims that the linear formula alone would underestimate.
            </div>
            <div className="bg-white/50 backdrop-blur-sm rounded-xl p-3 text-xs text-slate-500 border border-white/20 mt-2">
              <span className="text-amber-600 font-semibold">Victim Floor (35 pts):</span> Confirmed victims always score at least 35.0 (MEDIUM minimum), ensuring no person labeled as a flood victim is incorrectly ranked LOW.
            </div>
          </motion.div>
        </motion.div>
      </div>
    </PageWrapper>
  );
}
