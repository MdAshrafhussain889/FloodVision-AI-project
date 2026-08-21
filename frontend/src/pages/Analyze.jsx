import { useState, useCallback, useRef, useEffect } from 'react';
import { useDropzone } from 'react-dropzone';
import { motion, AnimatePresence } from 'framer-motion';
import {
  Clock, CheckCircle, XCircle, Camera, CameraOff, Video,
  Image as ImageIcon, Circle, Play, Pause, Users, Droplets, Shield,
  AlertTriangle, ZoomIn, ZoomOut, RotateCcw, Maximize2, X,
} from 'lucide-react';
import PageWrapper from '../components/layout/PageWrapper';
import Card from '../components/ui/Card';
import Badge from '../components/ui/Badge';
import Gauge from '../components/ui/Gauge';
import ProgressBar from '../components/ui/ProgressBar';
import MetricCard from '../components/ui/MetricCard';
import TabBar from '../components/ui/TabBar';
import PersonCard from '../components/ui/PersonCard';
import { postInference, postVideoInference } from '../api/client';

const TABS = [
  { id: 'image', label: 'Image', icon: ImageIcon },
  { id: 'video', label: 'Video', icon: Video },
  { id: 'webcam', label: 'Webcam', icon: Camera },
];

const pipelineStages = ['Classify', 'Segment', 'Detect', 'Score'];

export default function Analyze() {
  const [activeTab, setActiveTab] = useState('image');

  return (
    <PageWrapper>
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8">
        <div className="flex flex-col sm:flex-row items-center justify-between gap-4 mb-8">
          <div>
            <h1 className="text-2xl font-bold text-slate-800 tracking-tight">Analyze</h1>
            <p className="text-sm text-slate-600 mt-1">Upload an image, video, or use your webcam</p>
          </div>
          <TabBar tabs={TABS} activeTab={activeTab} onTabChange={setActiveTab} />
        </div>

        <AnimatePresence mode="wait">
          {activeTab === 'image' && <ImageTab key="image" />}
          {activeTab === 'video' && <VideoTab key="video" />}
          {activeTab === 'webcam' && <WebcamTab key="webcam" />}
        </AnimatePresence>
      </div>
    </PageWrapper>
  );
}

function ImageTab() {
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [activeStage, setActiveStage] = useState(-1);

  const runInference = useCallback(async (file) => {
    setLoading(true);
    setError(null);
    setResult(null);
    for (let i = 0; i < pipelineStages.length; i++) {
      setActiveStage(i);
      await new Promise((r) => setTimeout(r, 200));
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
    maxSize: 10 * 1024 * 1024,
    multiple: false,
  });

  return (
    <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
      {!result && !loading && (
        <UploadZone
          getRootProps={getRootProps} getInputProps={getInputProps}
          isDragActive={isDragActive}
          icon={ImageIcon}
          title="Drag & drop an image here"
          subtitle="or click to browse"
          formats="JPG, PNG, WebP, BMP · Max 10MB"
        />
      )}

      <ProcessingOverlay active={loading} activeStage={activeStage} />
      {error && <ErrorBanner message={error} />}

      {result && !result.error && !result.classification?.is_flood && (
        <NoFloodCard probability={result.classification?.non_flood_probability} onReset={() => setResult(null)} />
      )}
      {result && !result.error && result.classification?.is_flood && (
        <DashboardResults data={result} onReset={() => setResult(null)} />
      )}
    </motion.div>
  );
}

function VideoTab() {
  const [videoFile, setVideoFile] = useState(null);
  const [videoUrl, setVideoUrl] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [selectedFrame, setSelectedFrame] = useState(null);
  const [progress, setProgress] = useState('');

  const onDrop = useCallback((files) => {
    if (files.length > 0) {
      const file = files[0];
      setVideoFile(file);
      setVideoUrl(URL.createObjectURL(file));
      setResult(null);
      setSelectedFrame(null);
      setError(null);
    }
  }, []);

  const analyzeVideo = useCallback(async () => {
    if (!videoFile) return;
    setLoading(true);
    setError(null);
    setResult(null);
    setProgress('Uploading...');
    try {
      setProgress('Processing frames...');
      const data = await postVideoInference(videoFile);
      setResult(data);
      if (data.frames?.length > 0) setSelectedFrame(0);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
      setProgress('');
    }
  }, [videoFile]);

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: { 'video/*': ['.mp4', '.mov', '.avi', '.mkv', '.webm'] },
    maxSize: 50 * 1024 * 1024,
    multiple: false,
  });

  return (
    <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} className="space-y-6">
      {!videoUrl ? (
        <UploadZone
          getRootProps={getRootProps} getInputProps={getInputProps}
          isDragActive={isDragActive}
          icon={Video}
          title="Drag & drop a video here"
          subtitle="or click to browse"
          formats="MP4, MOV, AVI, MKV, WebM · Max 50MB"
        />
      ) : (
        <>
          <Card hover={false}>
            <video src={videoUrl} controls className="w-full rounded-xl" />
            <div className="flex items-center justify-between mt-4">
              <span className="text-sm text-slate-500 truncate">{videoFile?.name}</span>
              <div className="flex gap-2">
                <button onClick={() => { setVideoFile(null); setVideoUrl(null); setResult(null); setSelectedFrame(null); }}
                  className="px-3 py-1.5 text-xs rounded-xl border border-slate-200 text-slate-500 hover:text-slate-700 hover:bg-slate-100 transition-colors">
                  Change
                </button>
                <button onClick={analyzeVideo} disabled={loading}
                  className="px-4 py-1.5 text-xs rounded-xl bg-primary text-white font-medium hover:bg-blue-600 disabled:opacity-50 transition-colors">
                  {loading ? progress || 'Processing...' : 'Analyze Video'}
                </button>
              </div>
            </div>
          </Card>

          {loading && (
            <Card hover={false} className="text-center py-6">
              <div className="animate-pulse text-primary text-sm">{progress}</div>
            </Card>
          )}

          {result && (
            <>
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                <MetricCard label="Frames" value={result.processed_frames} unit="" color="blue" icon={ImageIcon} />
                <MetricCard label="Total" value={result.total_frames} unit="frames" color="sky" icon={Clock} />
                <MetricCard label="FPS" value={result.fps?.toFixed(1)} unit="" color="green" icon={Play} />
                <MetricCard label="Time" value={(result.total_time_ms / 1000).toFixed(1)} unit="s" color="amber" icon={Clock} />
              </div>

              <Card hover={false}>
                <h3 className="text-slate-800 font-semibold mb-3">Frame Timeline</h3>
                <div className="flex gap-1.5 overflow-x-auto pb-2">
                  {result.frames.map((frame, i) => {
                    const isFlood = frame.classification?.is_flood;
                    return (
                      <button key={i} onClick={() => setSelectedFrame(i)}
                        className={`relative shrink-0 w-20 rounded-xl overflow-hidden border-2 transition-all ${
                          selectedFrame === i ? 'border-primary ring-2 ring-primary/30' : 'border-transparent hover:border-slate-300'
                        }`}>
                        <img src={`data:image/png;base64,${frame.image_b64}`} alt={`Frame ${frame.frame_index}`} className="w-full h-14 object-cover" />
                        <div className={`absolute bottom-0 left-0 right-0 px-1 py-0.5 text-[9px] text-center ${
                          isFlood ? 'bg-red-500/80 text-white' : 'bg-slate-200/80 text-slate-600'
                        }`}>
                          {frame.timestamp_sec}s
                        </div>
                      </button>
                    );
                  })}
                </div>
              </Card>

              {selectedFrame !== null && result.frames[selectedFrame] && (
                <DashboardResults data={result.frames[selectedFrame]} />
              )}
            </>
          )}
        </>
      )}
      {error && <ErrorBanner message={error} />}
    </motion.div>
  );
}

function WebcamTab() {
  const videoRef = useRef(null);
  const streamRef = useRef(null);
  const canvasRef = useRef(null);
  const intervalRef = useRef(null);
  const [cameraActive, setCameraActive] = useState(false);
  const [autoCapture, setAutoCapture] = useState(false);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);

  const startCamera = useCallback(async () => {
    try {
      setError(null);
      const stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1280 }, height: { ideal: 720 } } });
      streamRef.current = stream;
      if (videoRef.current) videoRef.current.srcObject = stream;
      setCameraActive(true);
    } catch (err) {
      setError('Camera access denied: ' + err.message);
    }
  }, []);

  const stopCamera = useCallback(() => {
    if (streamRef.current) { streamRef.current.getTracks().forEach((t) => t.stop()); streamRef.current = null; }
    if (intervalRef.current) { clearInterval(intervalRef.current); intervalRef.current = null; }
    setCameraActive(false);
    setAutoCapture(false);
  }, []);

  const captureAndAnalyze = useCallback(async () => {
    if (!videoRef.current || loading) return;
    setLoading(true);
    setError(null);
    try {
      const canvas = canvasRef.current;
      const video = videoRef.current;
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      canvas.getContext('2d').drawImage(video, 0, 0);
      const blob = await new Promise((resolve) => canvas.toBlob(resolve, 'image/jpeg', 0.9));
      const file = new File([blob], 'webcam.jpg', { type: 'image/jpeg' });
      const data = await postInference(file);
      setResult(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }, [loading]);

  const toggleAutoCapture = useCallback(() => {
    if (autoCapture) {
      if (intervalRef.current) clearInterval(intervalRef.current);
      intervalRef.current = null;
      setAutoCapture(false);
    } else {
      setAutoCapture(true);
      intervalRef.current = setInterval(captureAndAnalyze, 2000);
    }
  }, [autoCapture, captureAndAnalyze]);

  useEffect(() => {
    return () => {
      if (streamRef.current) streamRef.current.getTracks().forEach((t) => t.stop());
      if (intervalRef.current) clearInterval(intervalRef.current);
    };
  }, []);

  return (
    <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} className="space-y-6">
      <Card hover={false}>
        <div className="flex items-center justify-between mb-4">
          <h3 className="text-slate-800 font-semibold">Webcam Feed</h3>
          <div className="flex gap-2">
            {!cameraActive ? (
              <button onClick={startCamera}
                className="flex items-center gap-2 px-4 py-2 rounded-xl bg-primary text-white text-sm font-medium hover:bg-blue-600 transition-colors">
                <Camera className="w-4 h-4" /> Start Camera
              </button>
            ) : (
              <>
                <button onClick={captureAndAnalyze} disabled={loading}
                  className="flex items-center gap-2 px-4 py-2 rounded-xl bg-green-600 text-white text-sm font-medium hover:bg-green-500 disabled:opacity-50 transition-colors">
                  <ImageIcon className="w-4 h-4" /> {loading ? 'Analyzing...' : 'Capture'}
                </button>
                <button onClick={toggleAutoCapture}
                  className={`flex items-center gap-2 px-4 py-2 rounded-xl text-sm font-medium transition-colors ${
                    autoCapture ? 'bg-amber-500 text-white' : 'border border-slate-200 text-slate-600 hover:bg-slate-50'
                  }`}>
                  {autoCapture ? <Pause className="w-4 h-4" /> : <Play className="w-4 h-4" />}
                  {autoCapture ? 'Auto: ON' : 'Auto'}
                </button>
                <button onClick={stopCamera}
                  className="flex items-center gap-2 px-4 py-2 rounded-xl border border-red-200 text-red-600 text-sm font-medium hover:bg-red-50 transition-colors">
                  <CameraOff className="w-4 h-4" /> Stop
                </button>
              </>
            )}
          </div>
        </div>

        <div className="relative rounded-xl overflow-hidden bg-slate-100 aspect-video">
          <video ref={videoRef} autoPlay playsInline muted className="w-full h-full object-contain" />
          <canvas ref={canvasRef} className="hidden" />
          {!cameraActive && (
            <div className="absolute inset-0 flex items-center justify-center">
              <div className="text-center text-slate-400">
                <Camera className="w-16 h-16 mx-auto mb-3 opacity-20" />
                <p className="text-sm">Click "Start Camera" to begin</p>
              </div>
            </div>
          )}
          {autoCapture && cameraActive && (
            <div className="absolute top-3 right-3 flex items-center gap-1.5 px-2 py-1 rounded-full bg-red-500/80 text-white text-xs">
              <Circle className="w-2 h-2 fill-current animate-pulse" /> REC
            </div>
          )}
        </div>
      </Card>

      <ProcessingOverlay active={loading} activeStage={-1} />
      {error && <ErrorBanner message={error} />}
      {result && !result.error && !result.classification?.is_flood && (
        <NoFloodCard probability={result.classification?.non_flood_probability} />
      )}
      {result && !result.error && result.classification?.is_flood && <DashboardResults data={result} />}
    </motion.div>
  );
}

function DashboardResults({ data, onReset }) {
  const [imgZoom, setImgZoom] = useState(1);
  const [showFullscreen, setShowFullscreen] = useState(false);
  const persons = data.prioritization?.ranked_persons || [];
  const totalPersons = data.detection?.total_detections || 0;
  const totalVictims = data.detection?.victims || 0;

  return (
    <motion.div initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.4 }} className="space-y-6">

      <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-3">
        <MetricCard label="Persons" value={totalPersons} unit="" color="blue" icon={Users} />
        <MetricCard label="Victims" value={totalVictims} unit="" color="red" icon={AlertTriangle} />
        <MetricCard label="Water" value={data.segmentation?.water_coverage_pct} unit="%" color="sky" icon={Droplets} />
        <MetricCard label="Flood" value={(data.classification?.flood_probability * 100)?.toFixed(1)} unit="%" color="red" icon={Shield} />
        <MetricCard label="Time" value={data.total_time_ms} unit="ms" color="green" icon={Clock} />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-5 gap-6">
        <div className="lg:col-span-3 space-y-4">
          <Card hover={false} className="p-3">
            <div className="relative rounded-xl overflow-hidden bg-slate-100 group">
              <img
                src={`data:image/png;base64,${data.detection?.annotated_image_b64 || data.segmentation?.overlay_image_b64}`}
                alt="Result"
                className="w-full h-auto transition-transform duration-300"
                style={{ transform: `scale(${imgZoom})`, transformOrigin: 'center center' }}
              />
              <div className="absolute bottom-3 right-3 flex gap-1.5 opacity-0 group-hover:opacity-100 transition-opacity">
                <button onClick={() => setImgZoom(Math.max(1, imgZoom - 0.25))}
                  className="w-8 h-8 rounded-lg bg-black/60 backdrop-blur-sm text-white flex items-center justify-center hover:bg-black/80 transition-colors">
                  <ZoomOut className="w-4 h-4" />
                </button>
                <button onClick={() => setImgZoom(Math.min(3, imgZoom + 0.25))}
                  className="w-8 h-8 rounded-lg bg-black/60 backdrop-blur-sm text-white flex items-center justify-center hover:bg-black/80 transition-colors">
                  <ZoomIn className="w-4 h-4" />
                </button>
                <button onClick={() => setShowFullscreen(true)}
                  className="w-8 h-8 rounded-lg bg-black/60 backdrop-blur-sm text-white flex items-center justify-center hover:bg-black/80 transition-colors">
                  <Maximize2 className="w-4 h-4" />
                </button>
                <button onClick={() => setImgZoom(1)}
                  className="w-8 h-8 rounded-lg bg-black/60 backdrop-blur-sm text-white flex items-center justify-center hover:bg-black/80 transition-colors">
                  <RotateCcw className="w-4 h-4" />
                </button>
              </div>
            </div>
          </Card>

          <Card hover={false}>
            <div className="flex items-center justify-between mb-3">
              <h3 className="text-slate-800 font-semibold text-sm">Water Segmentation</h3>
              <div className="flex gap-2">
                <Badge variant="sky">{data.segmentation?.water_coverage_pct}%</Badge>
                <Badge variant={data.segmentation?.method === 'classical' ? 'amber' : 'blue'}>
                  {data.segmentation?.method}
                </Badge>
              </div>
            </div>
            <div className="flex items-center gap-4">
              <Gauge value={data.segmentation?.water_coverage_pct} color="sky" size={80} unit="%" label="Coverage" />
              <div className="flex-1 space-y-1.5 text-xs">
                <div className="flex justify-between"><span className="text-slate-500">Water Pixels</span><span className="text-slate-800 font-mono">{data.segmentation?.water_pixels?.toLocaleString()}</span></div>
                <div className="flex justify-between"><span className="text-slate-500">Total Pixels</span><span className="text-slate-800 font-mono">{data.segmentation?.total_pixels?.toLocaleString()}</span></div>
                <div className="flex justify-between"><span className="text-slate-500">Max Sigmoid</span><span className="text-slate-800 font-mono">{data.segmentation?.max_sigmoid}</span></div>
                <div className="flex justify-between"><span className="text-slate-500">Time</span><span className="text-slate-800 font-mono">{data.segmentation?.time_ms}ms</span></div>
              </div>
            </div>
          </Card>
        </div>

        <div className="lg:col-span-2 space-y-4">
          <Card hover={false}>
            <h3 className="text-slate-800 font-semibold text-sm mb-3">Flood Classification</h3>
            <div className="flex items-center gap-4">
              <Gauge value={data.classification?.flood_probability * 100} color="red" size={90} label="Flood" />
              <div className="flex-1 space-y-1.5 text-xs">
                <ProgressBar value={data.classification?.flood_probability * 100} color="#EF4444" label="Flood" height={5} />
                <ProgressBar value={data.classification?.non_flood_probability * 100} color="#22C55E" label="Non-Flood" height={5} />
                <div className="flex justify-between pt-1"><span className="text-slate-500">Confidence</span><span className="text-slate-800 font-mono">{(data.classification?.confidence * 100)?.toFixed(1)}%</span></div>
                <div className="flex justify-between"><span className="text-slate-500">Time</span><span className="text-slate-800 font-mono">{data.classification?.time_ms}ms</span></div>
              </div>
            </div>
          </Card>

          {persons.length > 0 && (
            <Card hover={false}>
              <h3 className="text-slate-800 font-semibold text-sm mb-3">Rescue Priority</h3>
              <div className="space-y-2">
                {persons.map((p, i) => (
                  <div key={i} className="flex items-center gap-3 p-2.5 rounded-xl bg-slate-50 border border-slate-100">
                    <span className="text-sm font-bold font-mono text-slate-400 w-6 text-center">#{i + 1}</span>
                    <Badge priority={p.priority} className="text-[10px] min-w-[60px] justify-center" />
                    <span className="text-lg font-bold font-mono text-slate-800 flex-1 text-right">{p.risk_score}</span>
                    <div className="w-20">
                      <ProgressBar
                        value={p.risk_score} max={100}
                        color={p.priority === 'CRITICAL' ? '#EF4444' : p.priority === 'HIGH' ? '#F97316' : p.priority === 'MEDIUM' ? '#F59E0B' : '#22C55E'}
                        height={4} showValue={false}
                      />
                    </div>
                  </div>
                ))}
              </div>
            </Card>
          )}

          {data.times && (
            <Card hover={false}>
              <h3 className="text-slate-800 font-semibold text-sm mb-3">Inference Time</h3>
              <div className="space-y-2">
                {[
                  { name: 'Classify', ms: data.times.classification, color: '#3B82F6' },
                  { name: 'Segment', ms: data.times.segmentation, color: '#0EA5E9' },
                  { name: 'Detect', ms: data.times.detection, color: '#22C55E' },
                ].filter((s) => s.ms > 0).map((s) => (
                  <div key={s.name} className="flex items-center gap-3">
                    <span className="text-xs text-slate-500 w-14">{s.name}</span>
                    <div className="flex-1">
                      <ProgressBar value={s.ms} max={Math.max(...[data.times.classification, data.times.segmentation, data.times.detection].filter(Boolean), 1)} color={s.color} height={6} showValue={false} />
                    </div>
                    <span className="text-xs font-mono text-slate-600 w-14 text-right">{s.ms}ms</span>
                  </div>
                ))}
              </div>
            </Card>
          )}
        </div>
      </div>

      {persons.length > 0 && (
        <div>
          <h3 className="text-slate-800 font-semibold mb-4">Detected Persons</h3>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
            {persons.map((p, i) => (
              <PersonCard key={i} person={p} rank={i + 1} />
            ))}
          </div>
        </div>
      )}

      <AnimatePresence>
        {showFullscreen && (
          <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}
            className="fixed inset-0 z-[100] bg-black/90 flex items-center justify-center p-4" onClick={() => setShowFullscreen(false)}>
            <button onClick={() => setShowFullscreen(false)}
              className="absolute top-4 right-4 w-10 h-10 rounded-full bg-white/10 text-white flex items-center justify-center hover:bg-white/20 transition-colors z-10">
              <X className="w-5 h-5" />
            </button>
            <img src={`data:image/png;base64,${data.detection?.annotated_image_b64 || data.segmentation?.overlay_image_b64}`}
              alt="Fullscreen" className="max-w-full max-h-full object-contain rounded-xl" />
          </motion.div>
        )}
      </AnimatePresence>

      {onReset && (
        <div className="text-center pt-4">
          <button onClick={onReset}
            className="px-6 py-2.5 text-sm rounded-xl border border-slate-200 text-slate-600 hover:bg-slate-100 hover:text-slate-800 transition-colors">
            Analyze Another
          </button>
        </div>
      )}
    </motion.div>
  );
}

function UploadZone({ getRootProps, getInputProps, isDragActive, icon: Icon, title, subtitle, formats }) {
  return (
    <div {...getRootProps()}
      className={`border-2 border-dashed rounded-2xl p-16 min-h-[320px] flex flex-col items-center justify-center text-center cursor-pointer transition-all duration-200 ${
        isDragActive ? 'border-primary bg-primary/5 scale-[1.01]' : 'border-slate-300 hover:border-slate-400 hover:bg-slate-50'
      }`}>
      <input {...getInputProps()} />
      <div className={`w-16 h-16 rounded-2xl mx-auto mb-5 flex items-center justify-center ${
        isDragActive ? 'bg-primary/15' : 'bg-slate-100'
      }`}>
        <Icon className={`w-7 h-7 ${isDragActive ? 'text-primary' : 'text-slate-400'}`} />
      </div>
      <p className="text-lg text-slate-800 mb-1 font-medium">{title}</p>
      <p className="text-sm text-slate-600 mb-4">{subtitle}</p>
      <p className="text-xs text-slate-400">{formats}</p>
    </div>
  );
}

function ProcessingOverlay({ active, activeStage }) {
  if (!active) return null;
  return (
    <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
      <Card hover={false} className="mb-6">
        <div className="flex items-center justify-center gap-6 py-4">
          {pipelineStages.map((stage, i) => (
            <div key={stage} className="flex items-center gap-2.5">
              <div className="relative">
                <div className={`w-2.5 h-2.5 rounded-full transition-all ${
                  i < activeStage ? 'bg-green-400' :
                  i === activeStage ? 'bg-primary animate-pulse' :
                  'bg-slate-300'
                }`} />
                {i === activeStage && <div className="absolute inset-0 w-2.5 h-2.5 rounded-full bg-primary animate-pulse-ring" />}
              </div>
              <span className={`text-xs font-medium ${i === activeStage ? 'text-slate-800' : 'text-slate-400'}`}>{stage}</span>
              {i < 3 && <div className="w-5 h-px bg-slate-200" />}
            </div>
          ))}
        </div>
      </Card>
    </motion.div>
  );
}

function ErrorBanner({ message }) {
  return (
    <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }}>
      <Card hover={false} className="border-red-200 mb-6">
        <div className="flex items-center gap-3 text-red-600">
          <XCircle className="w-5 h-5 shrink-0" />
          <p className="text-sm">{message}</p>
        </div>
      </Card>
    </motion.div>
  );
}

function NoFloodCard({ probability, onReset }) {
  return (
    <motion.div initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }}>
      <Card hover={false} className="border-green-200 text-center py-12">
        <CheckCircle className="w-14 h-14 text-green-500 mx-auto mb-4" />
        <h3 className="text-slate-800 text-xl font-semibold mb-2">No Flood Detected</h3>
        <p className="text-slate-500 text-sm mb-1">
          Classified as non-flood with {((probability || 0) * 100).toFixed(1)}% confidence.
        </p>
        <p className="text-slate-400 text-xs mb-6">Try uploading a flood image.</p>
        {onReset && (
          <button onClick={onReset}
            className="px-6 py-2.5 text-sm rounded-xl border border-slate-200 text-slate-600 hover:bg-slate-100 hover:text-slate-800 transition-colors">
            Try Another
          </button>
        )}
      </Card>
    </motion.div>
  );
}
