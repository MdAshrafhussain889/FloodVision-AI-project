import { useState } from 'react';
import { motion } from 'framer-motion';
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer, LineChart, Line, ReferenceLine } from 'recharts';
import PageWrapper from '../components/layout/PageWrapper';
import Card from '../components/ui/Card';
import Gauge from '../components/ui/Gauge';
import Badge from '../components/ui/Badge';
import ProgressBar from '../components/ui/ProgressBar';
import results from '../data/results.json';

const container = { hidden: {}, show: { transition: { staggerChildren: 0.08 } } };
const item = { hidden: { opacity: 0, y: 20 }, show: { opacity: 1, y: 0 } };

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
    ? `rgba(34,197,94,${0.15 + 0.6 * (v / max)})`
    : `rgba(249,115,22,${0.15 + 0.6 * (v / max)})`;

  return (
    <div className="flex flex-col items-center">
      <div className="grid grid-cols-[auto_1fr_1fr] gap-1 text-center">
        <div />
        <div className="text-xs text-slate-400 px-4 py-1">Pred Non-Flood</div>
        <div className="text-xs text-slate-400 px-4 py-1">Pred Flood</div>
        <div className="text-xs text-slate-400 pr-3 py-2 self-center">True Non-Flood</div>
        <div className="rounded-lg p-3 font-mono text-sm" style={{ background: cellColor(tn, true) }}>{tn.toLocaleString()}</div>
        <div className="rounded-lg p-3 font-mono text-sm" style={{ background: cellColor(fp, false) }}>{fp.toLocaleString()}</div>
        <div className="text-xs text-slate-400 pr-3 py-2 self-center">True Flood</div>
        <div className="rounded-lg p-3 font-mono text-sm" style={{ background: cellColor(fn, false) }}>{fn.toLocaleString()}</div>
        <div className="rounded-lg p-3 font-mono text-sm" style={{ background: cellColor(tp, true) }}>{tp.toLocaleString()}</div>
      </div>
    </div>
  );
}

function ToggleGroup({ options, value, onChange }) {
  return (
    <div className="inline-flex rounded-lg bg-dark-bg border border-dark-border p-0.5">
      {options.map((opt) => (
        <button
          key={opt.value}
          onClick={() => onChange(opt.value)}
          className={`px-3 py-1.5 text-xs font-medium rounded-md transition-all ${
            value === opt.value ? 'bg-primary text-white' : 'text-slate-400 hover:text-white'
          }`}
        >
          {opt.label}
        </button>
      ))}
    </div>
  );
}

export default function Research() {
  const [classifierModel, setClassifierModel] = useState('efv2s');
  const [segmenterModel, setSegmenterModel] = useState('unet');
  const [detectorModel, setDetectorModel] = useState('yolo11m');

  const clsData = results.classifier_1786866171;
  const segData = results.segmenter_1786869656;
  const detData = results.detector_1786866209;
  const baselines = results.baselines_1786883232;
  const ablation = results.ablation_1786883608;
  const victimAblation = results.victim_ablation_1786888120;
  const e2e = results.end_to_end_1786870413;

  const thresholdData = Object.entries(ablation.threshold_sweep).map(([thr, row]) => ({
    threshold: parseFloat(thr),
    IoU: row.iou,
    Precision: row.precision,
    Recall: row.recall,
    F1: row.f1,
  }));

  return (
    <PageWrapper>
      <div className="max-w-5xl mx-auto px-4 sm:px-6 lg:px-8 py-12">
        <div className="text-center mb-12">
          <h1 className="text-3xl sm:text-4xl font-bold text-white mb-3">Research & Results</h1>
          <p className="text-slate-400">Peer-reviewed metrics across all pipeline stages</p>
        </div>

        <motion.div variants={container} initial="hidden" whileInView="show" viewport={{ once: true }} className="space-y-8">

          {/* Classifier */}
          <motion.div variants={item}>
            <Card hover={false}>
              <div className="flex items-center justify-between mb-6">
                <h2 className="text-xl font-semibold text-white">Flood Classifier</h2>
                <ToggleGroup
                  options={[{ value: 'efv2s', label: 'EFV2-S' }, { value: 'resnet18', label: 'ResNet18' }]}
                  value={classifierModel}
                  onChange={setClassifierModel}
                />
              </div>
              <MetricRow metrics={[
                { value: clsData.splits.test.macro_f1 * 100, label: 'Macro-F1', color: 'blue' },
                { value: clsData.splits.test.auc * 100, label: 'AUC', color: 'green' },
              ]} />
              <div className="mt-6">
                <h3 className="text-sm font-medium text-slate-300 mb-3">Confusion Matrix</h3>
                <ConfusionMatrix matrix={clsData.splits.test.confusion_matrix} />
              </div>
              <div className="mt-6 overflow-x-auto">
                <table className="w-full text-sm">
                  <thead>
                    <tr className="text-left text-slate-400 border-b border-dark-border">
                      <th className="py-2 pr-4">Class</th>
                      <th className="py-2 px-4">Precision</th>
                      <th className="py-2 px-4">Recall</th>
                      <th className="py-2 px-4">F1</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(clsData.splits.test.per_class).map(([cls, m]) => (
                      <tr key={cls} className="border-b border-dark-border/50">
                        <td className="py-2 pr-4 text-white font-medium">{cls === '0' ? 'Non-Flood' : 'Flood'}</td>
                        <td className="py-2 px-4 font-mono text-slate-300">{m.precision.toFixed(3)}</td>
                        <td className="py-2 px-4 font-mono text-slate-300">{m.recall.toFixed(3)}</td>
                        <td className="py-2 px-4 font-mono text-slate-300">{m.f1.toFixed(3)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Card>
          </motion.div>

          {/* Segmenter */}
          <motion.div variants={item}>
            <Card hover={false}>
              <div className="flex items-center justify-between mb-6">
                <h2 className="text-xl font-semibold text-white">Water Segmenter</h2>
                <ToggleGroup
                  options={[{ value: 'unet', label: 'UNet-EFB4' }, { value: 'deeplab', label: 'DeepLabV3+' }]}
                  value={segmenterModel}
                  onChange={setSegmenterModel}
                />
              </div>
              <MetricRow metrics={[
                { value: segData.splits.test.mean_iou * 100, label: 'IoU', color: 'sky' },
                { value: segData.splits.test.precision * 100, label: 'Precision', color: 'blue' },
                { value: segData.splits.test.recall * 100, label: 'Recall', color: 'green' },
              ]} />
            </Card>
          </motion.div>

          {/* Detector */}
          <motion.div variants={item}>
            <Card hover={false}>
              <div className="flex items-center justify-between mb-6">
                <h2 className="text-xl font-semibold text-white">Person Detector</h2>
                <ToggleGroup
                  options={[{ value: 'yolo11m', label: 'YOLO11m' }, { value: 'yolo11n', label: 'YOLO11n' }]}
                  value={detectorModel}
                  onChange={setDetectorModel}
                />
              </div>
              <MetricRow metrics={[
                { value: detData.splits.test.map50 * 100, label: 'mAP50', color: 'green' },
                { value: detData.splits.test.precision * 100, label: 'Precision', color: 'blue' },
                { value: detData.splits.test.recall * 100, label: 'Recall', color: 'amber' },
              ]} />
            </Card>
          </motion.div>

          {/* Threshold Ablation */}
          <motion.div variants={item}>
            <Card hover={false}>
              <h2 className="text-xl font-semibold text-white mb-6">Threshold Ablation</h2>
              <ResponsiveContainer width="100%" height={300}>
                <LineChart data={thresholdData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#334155" />
                  <XAxis dataKey="threshold" stroke="#94A3B8" tick={{ fontSize: 12 }} />
                  <YAxis stroke="#94A3B8" tick={{ fontSize: 12 }} domain={[0.7, 0.9]} />
                  <Tooltip contentStyle={{ background: '#1E293B', border: '1px solid #334155', borderRadius: 8, color: '#F8FAFC' }} />
                  <Legend />
                  <ReferenceLine x={0.5} stroke="#F59E0B" strokeDasharray="5 5" label={{ value: 'Optimal', fill: '#F59E0B', fontSize: 11 }} />
                  <Line type="monotone" dataKey="Precision" stroke="#3B82F6" strokeWidth={2} dot={{ r: 3 }} />
                  <Line type="monotone" dataKey="Recall" stroke="#38BDF8" strokeWidth={2} strokeDasharray="5 5" dot={{ r: 3 }} />
                  <Line type="monotone" dataKey="F1" stroke="#22C55E" strokeWidth={2} dot={{ r: 3 }} />
                  <Line type="monotone" dataKey="IoU" stroke="#F59E0B" strokeWidth={2} dot={{ r: 3 }} />
                </LineChart>
              </ResponsiveContainer>
            </Card>
          </motion.div>

          {/* Victim Classifier */}
          <motion.div variants={item}>
            <Card hover={false}>
              <h2 className="text-xl font-semibold text-white mb-6">Victim Classifier & Ablation</h2>
              <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                <div className="flex flex-col items-center">
                  <Gauge value={66.3} color="purple" size={130} label="Macro-F1" />
                  <p className="text-xs text-slate-400 mt-2">ResNet-18 · Proxy labels (water overlap ≥ 0.20)</p>
                </div>
                <div>
                  <h3 className="text-sm font-medium text-slate-300 mb-3">ON vs OFF Ablation (Monpara test)</h3>
                  <div className="space-y-3">
                    <div className="flex justify-between text-sm">
                      <span className="text-slate-400">Detections analyzed</span>
                      <span className="text-white font-mono">{victimAblation.detections}</span>
                    </div>
                    <div className="flex justify-between text-sm">
                      <span className="text-slate-400">Priority decisions changed</span>
                      <span className="text-white font-mono">{victimAblation.changed_priority}/{victimAblation.detections} ({victimAblation.changed_pct}%)</span>
                    </div>
                    <ProgressBar value={parseFloat(victimAblation.changed_pct)} color="#A855F7" label="Decisions Changed" />
                    <div className="mt-2 space-y-2">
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
            </Card>
          </motion.div>

          {/* End-to-End */}
          <motion.div variants={item}>
            <Card hover={false}>
              <h2 className="text-xl font-semibold text-white mb-6">End-to-End Evaluation</h2>
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-6">
                <div className="flex flex-col items-center">
                  <Gauge value={e2e.coverage_mae_pp} max={50} color="green" size={100} label="Coverage MAE" unit="pp" />
                </div>
                <div className="flex flex-col items-center">
                  <Gauge value={e2e.coverage_rmse_pp} max={50} color="amber" size={100} label="Coverage RMSE" unit="pp" />
                </div>
                <div className="flex flex-col items-center">
                  <Gauge value={e2e.n_flood_gated / e2e.n_gt_flooded * 100} color="blue" size={100} label="Flood Gate Recall" unit="%" />
                  <p className="text-xs text-slate-500 mt-1">{e2e.n_flood_gated}/{e2e.n_gt_flooded} correctly gated</p>
                </div>
              </div>
            </Card>
          </motion.div>

          {/* Baseline Comparison */}
          <motion.div variants={item}>
            <Card hover={false}>
              <h2 className="text-xl font-semibold text-white mb-6">Baseline Comparison</h2>
              <div className="overflow-x-auto">
                <table className="w-full text-sm">
                  <thead>
                    <tr className="text-left text-slate-400 border-b border-dark-border">
                      <th className="py-2 pr-4">Model</th>
                      <th className="py-2 px-4">Variant</th>
                      <th className="py-2 px-4">Metric</th>
                      <th className="py-2 px-4">Score</th>
                    </tr>
                  </thead>
                  <tbody>
                    {[
                      { model: 'Classifier', variant: 'EFV2-S', metric: 'Macro-F1', score: 0.880, baseline: true },
                      { model: 'Classifier', variant: 'ResNet18', metric: 'Macro-F1', score: 0.819 },
                      { model: 'Segmenter', variant: 'UNet-EFB4', metric: 'IoU', score: 0.758, baseline: true },
                      { model: 'Segmenter', variant: 'DeepLabV3+', metric: 'IoU', score: 0.726 },
                      { model: 'Detector', variant: 'YOLO11m', metric: 'mAP50', score: 0.839, baseline: true },
                      { model: 'Detector', variant: 'YOLO11n', metric: 'mAP50', score: 0.847 },
                    ].map((row, i) => (
                      <tr key={i} className={`border-b border-dark-border/50 ${row.baseline ? 'bg-primary/5' : ''}`}>
                        <td className="py-2 pr-4 text-white font-medium">{row.model}</td>
                        <td className="py-2 px-4 text-slate-300">{row.variant}</td>
                        <td className="py-2 px-4 text-slate-400">{row.metric}</td>
                        <td className="py-2 px-4 font-mono text-white">{row.score.toFixed(3)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Card>
          </motion.div>

        </motion.div>
      </div>
    </PageWrapper>
  );
}
