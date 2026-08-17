import { useState, useCallback } from 'react';
import { useDropzone } from 'react-dropzone';
import { motion, AnimatePresence } from 'framer-motion';
import { Upload, Clock, AlertTriangle, CheckCircle, XCircle } from 'lucide-react';
import PageWrapper from '../components/layout/PageWrapper';
import Card from '../components/ui/Card';
import Badge from '../components/ui/Badge';
import Gauge from '../components/ui/Gauge';
import ProgressBar from '../components/ui/ProgressBar';
import { postInference } from '../api/client';

const SAMPLES = [
  { name: 'Heavy Flood', desc: 'High water coverage', prob: 'high' },
  { name: 'Sparse Flood', desc: 'Low water coverage', prob: 'medium' },
  { name: 'People Present', desc: 'Person detection', prob: 'high' },
  { name: 'No Flood', desc: 'Clear conditions', prob: 'low' },
];

const pipelineStages = ['Classify', 'Segment', 'Detect', 'Score'];

export default function Analyze() {
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [activeStage, setActiveStage] = useState(-1);
  const [preview, setPreview] = useState(null);

  const runInference = useCallback(async (file) => {
    setLoading(true);
    setError(null);
    setResult(null);
    setPreview(URL.createObjectURL(file));

    // Animate pipeline stages
    for (let i = 0; i < pipelineStages.length; i++) {
      setActiveStage(i);
      await new Promise((r) => setTimeout(r, 300));
    }

    try {
      const data = await postInference(file);
      setResult(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
      setActiveStage(-1);
    }
  }, []);

  const onDrop = useCallback((files) => {
    if (files.length > 0) runInference(files[0]);
  }, [runInference]);

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: { 'image/*': ['.jpg', '.jpeg', '.png', '.webp', '.bmp'] },
    maxsize: 10 * 1024 * 1024,
    multiple: false,
  });

  return (
    <PageWrapper>
      <div className="max-w-4xl mx-auto px-4 sm:px-6 lg:px-8 py-12">
        {/* Upload Zone */}
        <div
          {...getRootProps()}
          className={`border-2 border-dashed rounded-2xl p-12 text-center cursor-pointer transition-all ${
            isDragActive ? 'border-primary bg-primary/5' : 'border-dark-border hover:border-slate-500'
          }`}
        >
          <input {...getInputProps()} />
          <Upload className={`w-12 h-12 mx-auto mb-4 ${isDragActive ? 'text-primary' : 'text-slate-500'}`} />
          <p className="text-lg text-white mb-1">Drag & drop an image here</p>
          <p className="text-sm text-slate-400 mb-3">or click to browse</p>
          <p className="text-xs text-slate-500">JPG, PNG, WebP · Max 10MB</p>
        </div>

        {/* Sample Images */}
        <div className="mt-6">
          <p className="text-sm text-slate-400 mb-3">Or try a sample</p>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
            {SAMPLES.map((s) => (
              <button
                key={s.name}
                className="px-3 py-4 rounded-xl bg-dark-card border border-dark-border hover:border-primary/50 transition-all text-left"
                onClick={() => {
                  // For demo: create a small test file and run
                  // In production, these would be pre-uploaded sample images
                }}
              >
                <p className="text-sm text-white font-medium">{s.name}</p>
                <p className="text-xs text-slate-400">{s.desc}</p>
              </button>
            ))}
          </div>
        </div>

        {/* Processing Animation */}
        <AnimatePresence>
          {loading && (
            <motion.div
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0 }}
              className="mt-8"
            >
              <Card hover={false} className="flex items-center justify-center gap-6 py-6">
                {pipelineStages.map((stage, i) => (
                  <div key={stage} className="flex items-center gap-3">
                    <div className="relative">
                      <div className={`w-3 h-3 rounded-full transition-all ${
                        i < activeStage ? 'bg-green-400' :
                        i === activeStage ? 'bg-primary animate-pulse' :
                        'bg-slate-600'
                      }`} />
                      {i === activeStage && (
                        <div className="absolute inset-0 w-3 h-3 rounded-full bg-primary animate-pulse-ring" />
                      )}
                    </div>
                    <span className={`text-xs ${i === activeStage ? 'text-white' : 'text-slate-500'}`}>{stage}</span>
                    {i < 3 && <div className="w-6 h-px bg-dark-border" />}
                  </div>
                ))}
              </Card>
            </motion.div>
          )}
        </AnimatePresence>

        {/* Error */}
        {error && (
          <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} className="mt-6">
            <Card hover={false} className="border-red-500/30">
              <div className="flex items-center gap-3 text-red-400">
                <XCircle className="w-5 h-5" />
                <p className="text-sm">{error}</p>
              </div>
            </Card>
          </motion.div>
        )}

        {/* Results */}
        <AnimatePresence>
          {result && !result.error && (
            <motion.div
              initial={{ opacity: 0, y: 30 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.5 }}
              className="mt-8 space-y-6"
            >
              {/* Classification */}
              <ClassificationCard data={result.classification} />

              {/* Segmentation */}
              {result.segmentation && <SegmentationCard data={result.segmentation} />}

              {/* Detection */}
              {result.detection && <DetectionCard data={result.detection} />}

              {/* Priority */}
              {result.prioritization && <PriorityCard data={result.prioritization} />}

              {/* Timing */}
              {result.times && <TimingCard data={result.times} total={result.total_time_ms} />}
            </motion.div>
          )}
        </AnimatePresence>

        {/* No flood */}
        {result?.classification && !result.classification.is_flood && !loading && (
          <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} className="mt-6">
            <Card hover={false} className="border-green-500/30 text-center py-8">
              <CheckCircle className="w-12 h-12 text-green-400 mx-auto mb-3" />
              <h3 className="text-white text-lg font-semibold mb-1">No Flood Detected</h3>
              <p className="text-slate-400 text-sm">
                This image was classified as non-flood with {(result.classification.non_flood_probability * 100).toFixed(1)}% confidence.
              </p>
              <p className="text-slate-500 text-xs mt-2">Try uploading a flood image or select one of the sample images above.</p>
            </Card>
          </motion.div>
        )}
      </div>
    </PageWrapper>
  );
}

function ClassificationCard({ data }) {
  const isFlood = data.is_flood;
  return (
    <Card hover={false}>
      <h3 className="text-white font-semibold mb-4">Flood Classification</h3>
      <div className="flex flex-col sm:flex-row items-center gap-6">
        <Gauge
          value={isFlood ? data.flood_probability * 100 : data.non_flood_probability * 100}
          color={isFlood ? 'red' : 'green'}
          size={140}
          label={isFlood ? 'Flood' : 'No Flood'}
        />
        <div className="flex-1 space-y-3 w-full">
          <ProgressBar value={data.flood_probability * 100} color="#EF4444" label="Flood Probability" />
          <ProgressBar value={data.non_flood_probability * 100} color="#22C55E" label="Non-Flood" />
          <div className="flex gap-4 text-xs text-slate-400 mt-2">
            <span>Confidence: <span className="text-white font-mono">{(data.confidence * 100).toFixed(1)}%</span></span>
            <span>Time: <span className="text-white font-mono">{data.time_ms}ms</span></span>
          </div>
        </div>
      </div>
    </Card>
  );
}

function SegmentationCard({ data }) {
  return (
    <Card hover={false}>
      <div className="flex items-center justify-between mb-4">
        <h3 className="text-white font-semibold">Water Segmentation</h3>
        <Badge variant="sky">{data.water_coverage_pct}% coverage</Badge>
      </div>
      <div className="rounded-lg overflow-hidden bg-dark-bg border border-dark-border mb-4">
        <img
          src={`data:image/png;base64,${data.overlay_image_b64}`}
          alt="Water segmentation overlay"
          className="w-full h-auto"
        />
      </div>
      <div className="flex flex-col sm:flex-row items-center gap-6">
        <Gauge value={data.water_coverage_pct} color="sky" size={100} label="Coverage" />
        <div className="flex-1 space-y-2 w-full">
          <div className="flex justify-between text-xs">
            <span className="text-slate-400">Water Pixels</span>
            <span className="text-white font-mono">{data.water_pixels.toLocaleString()}</span>
          </div>
          <div className="flex justify-between text-xs">
            <span className="text-slate-400">Total Pixels</span>
            <span className="text-white font-mono">{data.total_pixels.toLocaleString()}</span>
          </div>
          <div className="flex justify-between text-xs">
            <span className="text-slate-400">Time</span>
            <span className="text-white font-mono">{data.time_ms}ms</span>
          </div>
        </div>
      </div>
    </Card>
  );
}

function DetectionCard({ data }) {
  return (
    <Card hover={false}>
      <div className="flex items-center justify-between mb-4">
        <h3 className="text-white font-semibold">Person Detection</h3>
        <div className="flex gap-2">
          <Badge variant="blue">{data.total_detections} detected</Badge>
          {data.victims > 0 && <Badge variant="red">{data.victims} victim{data.victims > 1 ? 's' : ''}</Badge>}
        </div>
      </div>
      <div className="rounded-lg overflow-hidden bg-dark-bg border border-dark-border mb-4">
        <img
          src={`data:image/png;base64,${data.annotated_image_b64}`}
          alt="Detection results"
          className="w-full h-auto"
        />
      </div>
      <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
        {data.persons.map((p, i) => (
          <div
            key={i}
            className={`flex items-center gap-3 p-3 rounded-lg bg-dark-bg border ${
              p.is_victim ? 'border-red-500/30' : 'border-dark-border'
            }`}
          >
            <Badge priority={p.priority} />
            <div className="flex-1 min-w-0">
              <div className="flex items-center gap-2">
                <span className={`text-sm font-semibold ${p.is_victim ? 'text-red-400' : 'text-white'}`}>
                  {p.is_victim ? 'VICTIM' : 'PERSON'}
                </span>
                <span className="text-xs text-slate-400 font-mono">{(p.detector_confidence * 100).toFixed(0)}%</span>
              </div>
              <div className="mt-1 space-y-1">
                <ProgressBar value={p.victim_probability * 100} color="#EF4444" height={4} label="Victim" />
                <ProgressBar value={p.water_overlap * 100} color="#38BDF8" height={4} label="Water" />
              </div>
            </div>
            <div className="text-right">
              <span className="text-lg font-bold font-mono text-white">{p.risk_score}</span>
              <p className="text-xs text-slate-500">risk</p>
            </div>
          </div>
        ))}
      </div>
    </Card>
  );
}

function PriorityCard({ data }) {
  return (
    <Card hover={false}>
      <h3 className="text-white font-semibold mb-4">Rescue Priority</h3>
      <div className="space-y-3">
        {data.ranked_persons.map((p, i) => (
          <div key={i} className="flex items-center gap-4 p-3 rounded-lg bg-dark-bg border border-dark-border">
            <span className="text-lg font-bold font-mono text-slate-400 w-8">#{i + 1}</span>
            <Badge priority={p.priority} className="min-w-[80px] justify-center" />
            <span className="text-xl font-bold font-mono text-white w-16 text-right">{p.risk_score}</span>
            <div className="flex-1">
              <ProgressBar
                value={p.risk_score}
                max={100}
                color={p.priority === 'CRITICAL' ? '#EF4444' : p.priority === 'HIGH' ? '#F97316' : p.priority === 'MEDIUM' ? '#F59E0B' : '#22C55E'}
                height={6}
                showValue={false}
              />
            </div>
          </div>
        ))}
      </div>
    </Card>
  );
}

function TimingCard({ data, total }) {
  const stages = [
    { name: 'Classify', ms: data.classification || 0, color: '#3B82F6' },
    { name: 'Segment', ms: data.segmentation || 0, color: '#38BDF8' },
    { name: 'Detect', ms: data.detection || 0, color: '#22C55E' },
  ].filter((s) => s.ms > 0);

  return (
    <Card hover={false}>
      <div className="flex items-center justify-between mb-4">
        <h3 className="text-white font-semibold flex items-center gap-2">
          <Clock className="w-4 h-4 text-slate-400" /> Processing Time
        </h3>
        <span className="text-sm font-mono text-slate-300">{total}ms</span>
      </div>
      <div className="space-y-2">
        {stages.map((s) => (
          <div key={s.name} className="flex items-center gap-3">
            <span className="text-xs text-slate-400 w-16">{s.name}</span>
            <div className="flex-1">
              <ProgressBar
                value={s.ms}
                max={Math.max(...stages.map((x) => x.ms), 1)}
                color={s.color}
                height={8}
                showValue={false}
              />
            </div>
            <span className="text-xs font-mono text-slate-300 w-16 text-right">{s.ms}ms</span>
          </div>
        ))}
      </div>
    </Card>
  );
}
