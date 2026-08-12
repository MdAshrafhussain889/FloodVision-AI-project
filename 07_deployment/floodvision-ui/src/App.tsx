import { useEffect, useRef } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { BrowserRouter, Routes, Route, useLocation, useNavigate, useParams } from 'react-router-dom'
import { NavBar } from './components/NavBar'
import { HomePage } from './pages/HomePage'
import { ResultsPage } from './pages/ResultsPage'
import { VideoResultsPage } from './pages/VideoResultsPage'
import { getResult, storeResult } from './resultStore'
import type { InferenceResult, VideoInferenceResult } from './types'

const pageTransition = {
  initial: { opacity: 0, y: 12 },
  animate: { opacity: 1, y: 0, transition: { duration: 0.35, ease: 'easeOut' as const } },
  exit: { opacity: 0, y: -8, transition: { duration: 0.2, ease: 'easeIn' as const } },
}

function HomeRoute() {
  const navigate = useNavigate()

  const handleResult = (result: InferenceResult, fileName: string, imagePreview: string) => {
    const id = storeResult({ type: 'image', result, fileName, imagePreview })
    navigate(`/results/${id}`)
  }

  const handleVideoResult = (result: VideoInferenceResult, fileName: string) => {
    const id = storeResult({ type: 'video', result, fileName })
    navigate(`/results/${id}`)
  }

  return (
    <motion.div key="home" {...pageTransition}>
      <HomePage onResult={handleResult} onVideoResult={handleVideoResult} />
    </motion.div>
  )
}

function ResultsRoute() {
  const navigate = useNavigate()
  const { id } = useParams<{ id: string }>()
  const entry = id ? getResult(id) : undefined
  const navigatedRef = useRef(false)

  useEffect(() => {
    if (!entry && !navigatedRef.current) {
      navigatedRef.current = true
      navigate('/', { replace: true })
    }
  }, [entry, navigate])

  if (!entry) return null

  if (entry.type === 'video') {
    return (
      <motion.div key="video-results" {...pageTransition}>
        <VideoResultsPage
          result={entry.result}
          fileName={entry.fileName}
          onBack={() => navigate('/')}
        />
      </motion.div>
    )
  }

  return (
    <motion.div key="results" {...pageTransition}>
      <ResultsPage
        result={entry.result}
        fileName={entry.fileName}
        imagePreview={entry.imagePreview}
        onBack={() => navigate('/')}
      />
    </motion.div>
  )
}

function AnimatedRoutes() {
  const location = useLocation()
  return (
    <AnimatePresence mode="wait">
      <Routes location={location} key={location.pathname}>
        <Route path="/" element={<HomeRoute />} />
        <Route path="/results/:id" element={<ResultsRoute />} />
      </Routes>
    </AnimatePresence>
  )
}

export default function App() {
  return (
    <BrowserRouter>
      <div className="min-h-dvh bg-[#F7F8FA] overflow-x-hidden">
        <NavBar />
        <AnimatedRoutes />
      </div>
    </BrowserRouter>
  )
}
