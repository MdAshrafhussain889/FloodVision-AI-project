import { useState } from 'react';
import { motion } from 'framer-motion';
import { Shield, Droplets, Users, AlertTriangle, Activity, FlaskConical, BarChart3 } from 'lucide-react';
import PageWrapper from '../components/layout/PageWrapper';
import Gauge from '../components/ui/Gauge';
import ProgressBar from '../components/ui/ProgressBar';
import Expandable from '../components/ui/Expandable';
import results from '../data/results.json';

const container = { hidden: {}, show: { transition: { staggerChildren: 0.06 } } };
const item = { hidden: { opacity: 0, y: 20 }, show: { opacity: 1, y: 0 } };

function ToggleGroup({ options, value, onChange }) {
  return (
    <div className="inline-flex rounded-xl bg-slate-100 border border-slate-200 p-0.5">
      {options.map((opt) => (
        <button key={opt.value} onClick={() => onChange(opt.value)}
          className={`px-3 py-1.5 text-xs font-medium rounded-lg transition-all ${
            value === opt.value ? 'bg-primary/15 text-primary border border-primary/25' : 'text-slate-500 hover:text-slate-700 border border-transparent'
          }`}>
          {opt.label}
        </button>
      ))}
    </div>
  );
}

function MetricRow({ metrics }) {
  return (
    <div className="flex flex-wrap justify-center gap-6">
      {metrics.map((m) => (
        <Gauge key={m.label} value={m.value} color={m.color} size={110} label={m.label} />
      ))}
    </div>
  );
}

function ConfusionMatrix({ matrix }) {
  const [[tn, fp], [fn, tp]] = matrix;
  const max = Math.max(tn, fp, fn, tp);
  const cellColor = (v, isCorrect) => isCorrect
    ? `rgba(34,197,94,${0.08 + 0.4 * (v / max)})`
    : `rgba(239,68,68,${0.08 + 0.4 * (v / max)})`;

  return (
    <div className="flex flex-col items-center">
      <div className="grid grid-cols-[auto_1fr_1fr] gap-1.5 text-center">
        <div />
        <div className="text-[10px] text-slate-400 px-4 py-1 uppercase tracking-wider">Pred Non-Flood</div>
        <div className="text-[10px] text-slate-400 px-4 py-1 uppercase tracking-wider">Pred Flood</div>
        <div className="text-xs text-slate-400 pr-3 py-2 self-center">True Non-Flood</div>
        <div className="rounded-xl p-4 font-mono text-sm font-medium" style={{ background: cellColor(tn, true) }}>{tn.toLocaleString()}</div>
        <div className="rounded-xl p-4 font-mono text-sm font-medium" style={{ background: cellColor(fp, false) }}>{fp.toLocaleString()}</div>
        <div className="text-xs text-slate-400 pr-3 py-2 self-center">True Flood</div>
        <div className="rounded-xl p-4 font-mono text-sm font-medium" style={{ background: cellColor(fn, false) }}>{fn.toLocaleString()}</div>
        <div className="rounded-xl p-4 font-mono text-sm font-medium" style={{ background: cellColor(tp, true) }}>{tp.toLocaleString()}</div>
      </div>
    </div>
  );
}

export default function Research() {
  const [classifierModel, setClassifierModel] = useState('efv2s');
  const [segmenterModel, setSegmenterModel] = useState('unet');
  const [detectorModel, setDetectorModel] = useState('yolo11m');

  const clsData = classifierModel === 'efv2s'
    ? results.classifier_1786866171
    : results.classifier_resnet18;
  const segData = segmenterModel === 'unet'
    ? results.segmenter_1786869656
    : results.segmenter_deeplab;
  const detData = detectorModel === 'yolo11m'
    ? results.detector_1786866209
    : results.detector_yolo11n;
  const victimAblation = results.victim_ablation_1786888120;
  const e2e = results.end_to_end_1786870413;

  return (
    <PageWrapper>
      <div className="max-w-6xl mx-auto px-4 sm:px-6 lg:px-8 py-8">
        <div className="text-center mb-12">
          <div className="inline-flex items-center gap-2 px-4 py-1.5 rounded-full bg-purple-50 border border-purple-200 text-purple-600 text-xs font-medium mb-4">
            <FlaskConical className="w-3.5 h-3.5" />
            Results
          </div>
          <h1 className="text-3xl sm:text-4xl font-bold text-slate-800 mb-3 tracking-tight">Research & Results</h1>
          <p className="text-slate-500 text-sm">Peer-reviewed metrics across all pipeline stages</p>
        </div>

        <motion.div variants={container} initial="hidden" whileInView="show" viewport={{ once: true, margin: '-50px' }} className="space-y-6">

          <motion.div variants={item}>
            <Expandable
              title="Flood Classifier"
              subtitle={classifierModel === 'efv2s' ? 'EfficientNetV2-Small · Binary flood/non-flood' : 'ResNet-18 · Binary flood/non-flood'}
              icon={Shield}
              badge={<ToggleGroup
                options={[{ value: 'efv2s', label: 'EFV2-S' }, { value: 'resnet18', label: 'ResNet18' }]}
                value={classifierModel} onChange={setClassifierModel}
              />}
              defaultOpen
            >
              <div className="pt-4 space-y-6">
                <MetricRow metrics={[
                  { value: clsData.splits.test.macro_f1 * 100, label: 'Macro-F1', color: 'blue' },
                  ...(clsData.splits.test.auc != null ? [{ value: clsData.splits.test.auc * 100, label: 'AUC', color: 'green' }] : []),
                ]} />
                {clsData.splits.test.confusion_matrix && (
                <div>
                  <h3 className="text-xs font-medium text-slate-500 mb-3 uppercase tracking-wider">Confusion Matrix</h3>
                  <ConfusionMatrix matrix={clsData.splits.test.confusion_matrix} />
                </div>
                )}
                {clsData.splits.test.per_class && Object.keys(clsData.splits.test.per_class).length > 0 && (
                <div className="overflow-x-auto">
                  <table className="w-full text-sm">
                    <thead>
                      <tr className="text-left text-slate-500 border-b border-slate-200">
                        <th className="py-2.5 pr-4 text-xs uppercase tracking-wider font-medium">Class</th>
                        <th className="py-2.5 px-4 text-xs uppercase tracking-wider font-medium">Precision</th>
                        <th className="py-2.5 px-4 text-xs uppercase tracking-wider font-medium">Recall</th>
                        <th className="py-2.5 px-4 text-xs uppercase tracking-wider font-medium">F1</th>
                      </tr>
                    </thead>
                    <tbody>
                      {Object.entries(clsData.splits.test.per_class).map(([cls, m]) => (
                        <tr key={cls} className="border-b border-slate-100">
                          <td className="py-2.5 pr-4 text-slate-800 font-medium">{cls === '0' ? 'Non-Flood' : 'Flood'}</td>
                          <td className="py-2.5 px-4 font-mono text-slate-600">{m.precision.toFixed(3)}</td>
                          <td className="py-2.5 px-4 font-mono text-slate-600">{m.recall.toFixed(3)}</td>
                          <td className="py-2.5 px-4 font-mono text-slate-800 font-medium">{m.f1.toFixed(3)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                )}
              </div>
            </Expandable>
          </motion.div>

          <motion.div variants={item}>
            <Expandable
              title="Water Segmenter"
              subtitle={segmenterModel === 'unet' ? 'UNet (EfficientNet-B4) · Pixel-level water masks' : 'DeepLabV3+ (ResNet-50) · Pixel-level water masks'}
              icon={Droplets}
              badge={<ToggleGroup
                options={[{ value: 'unet', label: 'UNet-EFB4' }, { value: 'deeplab', label: 'DeepLabV3+' }]}
                value={segmenterModel} onChange={setSegmenterModel}
              />}
            >
              <div className="pt-4">
                <MetricRow metrics={segmenterModel === 'unet'
                  ? [
                      { value: segData.splits.test.mean_iou * 100, label: 'IoU', color: 'sky' },
                      { value: segData.splits.test.precision * 100, label: 'Precision', color: 'blue' },
                      { value: segData.splits.test.recall * 100, label: 'Recall', color: 'green' },
                    ]
                  : [
                      { value: segData.splits.test.mean_iou * 100, label: 'IoU', color: 'sky' },
                      { value: segData.splits.test.f1 * 100, label: 'F1', color: 'green' },
                    ]
                } />
              </div>
            </Expandable>
          </motion.div>

          <motion.div variants={item}>
            <Expandable
              title="Person Detector"
              subtitle={detectorModel === 'yolo11m' ? 'YOLO11m · Bounding box detection' : 'YOLO11n · Bounding box detection'}
              icon={Users}
              badge={<ToggleGroup
                options={[{ value: 'yolo11m', label: 'YOLO11m' }, { value: 'yolo11n', label: 'YOLO11n' }]}
                value={detectorModel} onChange={setDetectorModel}
              />}
            >
              <div className="pt-4">
                <MetricRow metrics={detectorModel === 'yolo11m'
                  ? [
                      { value: detData.splits.test.map50 * 100, label: 'mAP50', color: 'green' },
                      { value: detData.splits.test.precision * 100, label: 'Precision', color: 'blue' },
                      { value: detData.splits.test.recall * 100, label: 'Recall', color: 'amber' },
                    ]
                  : [
                      { value: detData.splits.test.map50 * 100, label: 'mAP50', color: 'green' },
                      { value: detData.splits.test.precision * 100, label: 'Precision', color: 'blue' },
                      { value: detData.splits.test.recall * 100, label: 'Recall', color: 'amber' },
                    ]
                } />
              </div>
            </Expandable>
          </motion.div>

          <motion.div variants={item}>
            <Expandable
              title="Victim Classifier & Ablation"
              subtitle="ResNet-18 · Water-overlap proxy labels"
              icon={AlertTriangle}
            >
              <div className="pt-4">
                <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                  <div className="flex flex-col items-center">
                    <Gauge value={66.3} color="purple" size={130} label="Macro-F1" />
                    <p className="text-xs text-slate-500 mt-2">ResNet-18 · Proxy labels (water overlap ≥ 0.20)</p>
                  </div>
                  <div className="space-y-3">
                    <h3 className="text-xs font-medium text-slate-500 uppercase tracking-wider">ON vs OFF Ablation</h3>
                    <div className="space-y-2.5 text-sm">
                      <div className="flex justify-between"><span className="text-slate-500">Detections analyzed</span><span className="text-slate-800 font-mono">{victimAblation.detections}</span></div>
                      <div className="flex justify-between"><span className="text-slate-500">Priority decisions changed</span><span className="text-slate-800 font-mono">{victimAblation.changed_priority}/{victimAblation.detections} ({victimAblation.changed_pct}%)</span></div>
                      <ProgressBar value={parseFloat(victimAblation.changed_pct)} color="#A855F7" label="Decisions Changed" />
                      <ProgressBar
                        value={victimAblation.upgrades.proxy_agree / victimAblation.upgrades.n * 100}
                        color="#3B82F6"
                        label={`Upgrades: ${victimAblation.upgrades.n} (${(victimAblation.upgrades.proxy_agree / victimAblation.upgrades.n * 100).toFixed(0)}% agree)`}
                      />
                      <ProgressBar
                        value={victimAblation.downgrades.proxy_agree / victimAblation.downgrades.n * 100}
                        color="#22C55E"
                        label={`Downgrades: ${victimAblation.downgrades.n} (${(victimAblation.downgrades.proxy_agree / victimAblation.downgrades.n * 100).toFixed(0)}% agree)`}
                      />
                    </div>
                  </div>
                </div>
              </div>
            </Expandable>
          </motion.div>

          <motion.div variants={item}>
            <Expandable
              title="End-to-End Evaluation"
              subtitle="Full pipeline performance on test images"
              icon={Activity}
            >
              <div className="pt-4">
                <div className="grid grid-cols-1 sm:grid-cols-3 gap-6">
                  <div className="flex flex-col items-center">
                    <Gauge value={e2e.coverage_mae_pp} max={50} color="green" size={100} label="Coverage MAE" unit="pp" />
                  </div>
                  <div className="flex flex-col items-center">
                    <Gauge value={e2e.coverage_rmse_pp} max={50} color="amber" size={100} label="Coverage RMSE" unit="pp" />
                  </div>
                  <div className="flex flex-col items-center">
                    <Gauge value={e2e.n_flood_gated / e2e.n_gt_flooded * 100} color="blue" size={100} label="Flood Gate Recall" />
                    <p className="text-xs text-slate-400 mt-1">{e2e.n_flood_gated}/{e2e.n_gt_flooded} correctly gated</p>
                  </div>
                </div>
              </div>
            </Expandable>
          </motion.div>

          <motion.div variants={item}>
            <Expandable
              title="Baseline Comparison"
              subtitle="Minimal vs. full model variants"
              icon={BarChart3}
              defaultOpen
            >
              <div className="pt-4 overflow-x-auto">
                <table className="w-full text-sm">
                  <thead>
                    <tr className="text-left text-slate-500 border-b border-slate-200">
                      <th className="py-2.5 pr-4 text-xs uppercase tracking-wider font-medium">Model</th>
                      <th className="py-2.5 px-4 text-xs uppercase tracking-wider font-medium">Variant</th>
                      <th className="py-2.5 px-4 text-xs uppercase tracking-wider font-medium">Metric</th>
                      <th className="py-2.5 px-4 text-xs uppercase tracking-wider font-medium">Score</th>
                    </tr>
                  </thead>
                  <tbody>
                    {[
                      { model: 'Classifier', variant: 'EFV2-S', metric: 'Macro-F1', score: 0.880, selected: true },
                      { model: 'Classifier', variant: 'ResNet18', metric: 'Macro-F1', score: 0.819 },
                      { model: 'Segmenter', variant: 'UNet-EFB4', metric: 'IoU', score: 0.758, selected: true },
                      { model: 'Segmenter', variant: 'DeepLabV3+', metric: 'IoU', score: 0.726 },
                      { model: 'Detector', variant: 'YOLO11m', metric: 'mAP50', score: 0.839, selected: true },
                      { model: 'Detector', variant: 'YOLO11n', metric: 'mAP50', score: 0.847 },
                    ].map((row, i) => (
                      <tr key={i} className={`border-b border-slate-100 ${row.selected ? 'bg-primary/5' : ''}`}>
                        <td className="py-2.5 pr-4 text-slate-800 font-medium">{row.model}</td>
                        <td className="py-2.5 px-4 text-slate-600">{row.variant}</td>
                        <td className="py-2.5 px-4 text-slate-500">{row.metric}</td>
                        <td className="py-2.5 px-4 font-mono text-slate-800 font-medium">{row.score.toFixed(3)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Expandable>
          </motion.div>

        </motion.div>
      </div>
    </PageWrapper>
  );
}
