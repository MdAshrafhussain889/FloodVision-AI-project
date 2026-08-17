import { useState, useCallback, useRef, useEffect } from 'react';
import { useDropzone } from 'react-dropzone';
import { motion, AnimatePresence } from 'framer-motion';
import { Upload, Clock, CheckCircle, XCircle, RotateCcw, ImageIcon } from 'lucide-react';
import PageWrapper from '../components/layout/PageWrapper';
import Card from '../components/ui/Card';
import Badge from '../components/ui/Badge';
import Gauge from '../components/ui/Gauge';
import ProgressBar from '../components/ui/ProgressBar';
import { postInference } from '../api/client';

const pipelineStages = ['Classify', 'Segment', 'Detect', 'Score'];

function getErrorMessage(err) {
  const msg = err.message || '';
  if (msg.includes('Failed to fetch') || msg.includes('NetworkError') || msg.includes('ERR_CONNECTION_REFUSED')) {
    return 'Cannot connect to the backend. Make sure the API server is running on port 5678.';
  }
  if (msg.includes('503')) return 'Models are still loading on the backend. Please wait and try again.';
  if (msg.includes('422') || msg.includes('400')) return 'Invalid file format. Please upload a JPG, PNG, or WebP image under 10MB.';
  if (msg.includes('413')) return 'File too large. Maximum size is 10MB.';
  return msg || 'An unexpected error occurred. Please try again.';
}

export default function Analyze() {
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [activeStage, setActiveStage] = useState(-1);
  const [preview, setPreview] = useState(null);
  const [startTime, setStartTime] = useState(null);
  const [elapsed, setElapsed] = useState(0);
  const resultsRef = useRef(null);
  const prevPreview = useRef(null);

  // Auto-scroll to results
  useEffect(() => {
    if (result && resultsRef.current) {
      resultsRef.current.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
  }, [result]);

  // Elapsed timer during loading
  useEffect(() => {
    if (!loading || !startTime) return;
    const id = setInterval(() => setElapsed(Date.now() - startTime), 100);
    return () => clearInterval(id);
  }, [loading, startTime]);

  // Revoke old object URLs to prevent memory leak
  useEffect(() => {
    return () => {
      if (prevPreview.current) URL.revokeObjectURL(prevPreview.current);
    };
  }, []);

  const runInference = useCallback(async (file) => {
    // Clear previous state
    if (prevPreview.current) URL.revokeObjectURL(prevPreview.current);
    setResult(null);
    setError(null);
    setLoading(true);
    setActiveStage(-1);

    const url = URL.createObjectURL(file);
    setPreview(url);
    prevPreview.current = url;

    const t0 = Date.now();
    setStartTime(t0);
    setElapsed(0);

    // Animate pipeline stages while API call runs
    const stagePromise = (async () => {
      for (let i = 0; i < pipelineStages.length; i++) {
        setActiveStage(i);
        await new Promise((r) => setTimeout(r, 350));
      }
    })();

    try {
      const data = await postInference(file);
      await stagePromise;
      setResult(data);
    } catch (err) {
      await stagePromise;
      setError(getErrorMessage(err));
    } finally {
      setLoading(false);
      setActiveStage(-1);
      setStartTime(null);
    }
  }, []);

  const onDrop = useCallback((acceptedFiles, rejectedFiles) => {
    if (rejectedFiles.length > 0) {
      const r = rejectedFiles[0];
      if (r.errors.some((e) => e.code === 'file-too-large')) {
        setError('File too large. Maximum size is 10MB.');
      } else if (r.errors.some((e) => e.code === 'file-invalid-type')) {
        setError('Invalid file type. Please upload a JPG, PNG, or WebP image.');
      } else {
        setError(r.errors[0]?.message || 'Invalid file.');
      }
      return;
    }
    if (acceptedFiles.length > 0) runInference(acceptedFiles[0]);
  }, [runInference]);

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: { 'image/jpeg': [], 'image/png': [], 'image/webp': [], 'image/bmp': [] },
    maxSize: 10 * 1024 * 1024,
    multiple: false,
    disabled: loading,
  });

  const reset = () => {
    setResult(null);
    setError(null);
    setPreview(null);
    setActiveStage(-1);
    if (prevPreview.current) {
      URL.revokeObjectURL(prevPreview.current);
      prevPreview.current = null;
    }
  };

  const hasResults = !!result && !result.error;
  const isFlood = result?.classification?.is_flood;

  return (
    <PageWrapper>
      <div className="max-w-4xl mx-auto px-4 sm:px-6 lg:px-8 py-12">
        {/* Upload Zone (hide after results) */}
        {!hasResults && (
          <div
            {...getRootProps()}
            className={`border-2 border-dashed rounded-2xl p-12 text-center cursor-pointer transition-all ${
              loading ? 'opacity-50 pointer-events-none' : ''
            } ${isDragActive ? 'border-primary bg-primary/5' : 'border-dark-border hover:border-slate-500'}`}
          >
            <input {...getInputProps()} />
            <Upload className={`w-12 h-12 mx-auto mb-4 ${isDragActive ? 'text-primary' : 'text-slate-500'}`} />
            <p className="text-lg text-white mb-1">Drag & drop an image here</p>
            <p className="text-sm text-slate-400 mb-3">or click to browse</p>
            <p className="text-xs text-slate-500">JPG, PNG, WebP · Max 10MB</p>
          </div>
        )}

        {/* Preview (shown during and after upload) */}
        {preview && (
          <motion.div
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            className={`mt-6 ${hasResults ? '' : 'flex justify-center'}`}
          >
            <div className={`relative rounded-xl overflow-hidden border border-dark-border ${hasResults ? 'max-w-sm' : ''}`}>
              <img src={preview} alt="Uploaded" className="w-full h-auto" />
              {loading && (
                <div className="absolute inset-0 bg-dark-bg/60 flex items-center justify-center">
                  <div className="flex items-center gap-3 bg-dark-card px-4 py-2 rounded-lg border border-dark-border">
                    <div className="w-2 h-2 rounded-full bg-primary animate-pulse" />
                    <span className="text-sm text-white">Analyzing... {(elapsed / 1000).toFixed(1)}s</span>
                  </div>
                </div>
              )}
            </div>
          </motion.div>
        )}

        {/* Processing Animation */}
        <AnimatePresence>
          {loading && (
            <motion.div
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0 }}
              className="mt-6"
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
                    <span className={`text-xs ${i <= activeStage ? 'text-white' : 'text-slate-500'}`}>{stage}</span>
                    {i < 3 && <div className="w-6 h-px bg-dark-border" />}
                  </div>
                ))}
              </Card>
            </motion.div>
          )}
        </AnimatePresence>

        {/* Error */}
        <AnimatePresence>
          {error && (
            <motion.div initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }} className="mt-6">
              <Card hover={false} className="border-red-500/30">
                <div className="flex items-start gap-3 text-red-400">
                  <XCircle className="w-5 h-5 mt-0.5 shrink-0" />
                  <div className="flex-1">
                    <p className="text-sm">{error}</p>
                    <button onClick={reset} className="mt-2 text-xs text-primary hover:underline cursor-pointer">Try again</button>
                  </div>
                </div>
              </Card>
            </motion.div>
          )}
        </AnimatePresence>

        {/* Results */}
        <div ref={resultsRef}>
          <AnimatePresence>
            {hasResults && (
              <motion.div
                initial={{ opacity: 0, y: 30 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.5 }}
                className="mt-8 space-y-6"
              >
                {/* Classification — always shown */}
                <ClassificationCard data={result.classification} width={result.image_width} height={result.image_height} />

                {/* Flood-only cards */}
                {isFlood && result.segmentation && <SegmentationCard data={result.segmentation} originalSrc={preview} />}
                {isFlood && result.detection && <DetectionCard data={result.detection} />}
                {isFlood && result.prioritization && <PriorityCard data={result.prioritization} />}

                {/* No Flood message */}
                {!isFlood && (
                  <Card hover={false} className="border-green-500/30 text-center py-8">
                    <CheckCircle className="w-12 h-12 text-green-400 mx-auto mb-3" />
                    <h3 className="text-white text-lg font-semibold mb-1">No Flood Detected</h3>
                    <p className="text-slate-400 text-sm">
                      This image was classified as non-flood with {(result.classification.non_flood_probability * 100).toFixed(1)}% confidence.
                    </p>
                  </Card>
                )}

                {/* Timing — always shown */}
                {result.times && <TimingCard data={result.times} total={result.total_time_ms} />}

                {/* Try Another */}
                <div className="flex justify-center pt-4">
                  <button
                    onClick={reset}
                    className="inline-flex items-center gap-2 px-6 py-3 bg-dark-card border border-dark-border rounded-lg text-white font-medium hover:bg-white/5 transition-all cursor-pointer"
                  >
                    <RotateCcw className="w-4 h-4" /> Try Another Image
                  </button>
                </div>
              </motion.div>
            )}
          </AnimatePresence>
        </div>
      </div>
    </PageWrapper>
  );
}

function ClassificationCard({ data, width, height }) {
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
          <div className="flex flex-wrap gap-x-4 gap-y-1 text-xs text-slate-400 mt-2">
            <span>Confidence: <span className="text-white font-mono">{(data.confidence * 100).toFixed(1)}%</span></span>
            <span>Entropy: <span className="text-white font-mono">{data.entropy}</span></span>
            <span>Time: <span className="text-white font-mono">{data.time_ms}ms</span></span>
            {width && height && <span>Size: <span className="text-white font-mono">{width}×{height}</span></span>}
          </div>
        </div>
      </div>
    </Card>
  );
}

function SegmentationCard({ data, originalSrc }) {
  return (
    <Card hover={false}>
      <div className="flex items-center justify-between mb-4">
        <h3 className="text-white font-semibold">Water Segmentation</h3>
        <Badge variant="sky">{data.water_coverage_pct}% coverage</Badge>
      </div>

      {/* Side-by-side: Original | Overlay | Mask */}
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 mb-4">
        {originalSrc && (
          <div className="rounded-lg overflow-hidden bg-dark-bg border border-dark-border">
            <div className="px-2 py-1 text-[10px] text-slate-500 bg-dark-card border-b border-dark-border">Original</div>
            <img src={originalSrc} alt="Original" className="w-full h-auto" />
          </div>
        )}
        <div className="rounded-lg overflow-hidden bg-dark-bg border border-sky-500/30">
          <div className="px-2 py-1 text-[10px] text-sky-400 bg-dark-card border-b border-dark-border">Water Overlay</div>
          <img
            src={`data:image/png;base64,${data.overlay_image_b64}`}
            alt="Water overlay"
            className="w-full h-auto"
          />
        </div>
        {data.mask_image_b64 && (
          <div className="rounded-lg overflow-hidden bg-dark-bg border border-dark-border">
            <div className="px-2 py-1 text-[10px] text-slate-500 bg-dark-card border-b border-dark-border">Binary Mask</div>
            <img
              src={`data:image/png;base64,${data.mask_image_b64}`}
              alt="Binary water mask"
              className="w-full h-auto"
            />
          </div>
        )}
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
            <span className="text-slate-400">Max Sigmoid</span>
            <span className="text-white font-mono">{data.max_sigmoid}</span>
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
          {data.safe > 0 && <Badge variant="green">{data.safe} safe</Badge>}
        </div>
      </div>
      <div className="rounded-lg overflow-hidden bg-dark-bg border border-dark-border mb-4">
        <img
          src={`data:image/png;base64,${data.annotated_image_b64}`}
          alt="Detection results"
          className="w-full h-auto"
          loading="lazy"
        />
      </div>
      <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
        {data.persons.map((p, i) => (
          <PersonCard key={i} person={p} />
        ))}
      </div>
      <div className="flex justify-between text-xs text-slate-400 mt-3 pt-3 border-t border-dark-border">
        <span>Avg Confidence: <span className="text-white font-mono">{(data.avg_confidence * 100).toFixed(1)}%</span></span>
        <span>Time: <span className="text-white font-mono">{data.time_ms}ms</span></span>
      </div>
    </Card>
  );
}

function PersonCard({ person: p }) {
  return (
    <div className={`p-3 rounded-lg bg-dark-bg border ${
      p.is_victim ? 'border-red-500/30' : 'border-dark-border'
    }`}>
      <div className="flex items-center gap-2 mb-2">
        <Badge priority={p.priority} />
        <span className={`text-sm font-semibold ${p.is_victim ? 'text-red-400' : 'text-white'}`}>
          {p.is_victim ? 'VICTIM' : 'PERSON'}
        </span>
        <span className="text-xs text-slate-400 font-mono ml-auto">{(p.detector_confidence * 100).toFixed(0)}%</span>
      </div>
      <div className="space-y-1.5">
        <ProgressBar value={p.victim_probability * 100} color="#EF4444" height={4} label="Victim prob" />
        <ProgressBar value={p.water_overlap * 100} color="#38BDF8" height={4} label="Water overlap" />
        <ProgressBar value={p.person_size * 100} color="#22C55E" height={4} label="Person size" />
      </div>
      <div className="flex items-center justify-between mt-2 pt-2 border-t border-dark-border/50">
        <span className="text-xs text-slate-500">Risk Score</span>
        <span className="text-lg font-bold font-mono text-white">{p.risk_score}</span>
      </div>
    </div>
  );
}

function PriorityCard({ data }) {
  if (!data.ranked_persons || data.ranked_persons.length === 0) return null;

  return (
    <Card hover={false}>
      <h3 className="text-white font-semibold mb-4">Rescue Priority Ranking</h3>
      <div className="space-y-2">
        {data.ranked_persons.map((p, i) => (
          <div key={i} className="flex items-center gap-3 p-3 rounded-lg bg-dark-bg border border-dark-border">
            <span className="text-sm font-bold font-mono text-slate-500 w-6 text-center">#{i + 1}</span>
            <Badge priority={p.priority} className="min-w-[72px] justify-center text-[10px]" />
            <span className="text-lg font-bold font-mono text-white w-14 text-right">{p.risk_score}</span>
            <div className="flex-1 hidden sm:block">
              <ProgressBar
                value={p.risk_score}
                max={100}
                color={p.priority === 'CRITICAL' ? '#EF4444' : p.priority === 'HIGH' ? '#F97316' : p.priority === 'MEDIUM' ? '#F59E0B' : '#22C55E'}
                height={6}
                showValue={false}
              />
            </div>
            <span className="text-xs text-slate-500 hidden sm:block">
              {p.is_victim ? '🔴 victim' : '🟢 safe'} · water {(p.water_overlap * 100).toFixed(0)}%
            </span>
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

  if (stages.length === 0) return null;

  const maxMs = Math.max(...stages.map((x) => x.ms), 1);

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
              <ProgressBar value={s.ms} max={maxMs} color={s.color} height={8} showValue={false} />
            </div>
            <span className="text-xs font-mono text-slate-300 w-16 text-right">{s.ms}ms</span>
          </div>
        ))}
      </div>
    </Card>
  );
}
