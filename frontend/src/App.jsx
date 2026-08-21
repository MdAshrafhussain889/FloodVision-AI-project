import { Routes, Route } from 'react-router-dom';
import { AnimatePresence } from 'framer-motion';
import Navbar from './components/layout/Navbar';
import Footer from './components/layout/Footer';
import Home from './pages/Home';
import Analyze from './pages/Analyze';
import Research from './pages/Research';
import Pipeline from './pages/Pipeline';

export default function App() {
  return (
    <div className="min-h-screen bg-[#F8FAFC] flex flex-col">
      <Navbar />
      <main className="flex-1">
        <AnimatePresence mode="wait">
          <Routes>
            <Route path="/" element={<Home />} />
            <Route path="/analyze" element={<Analyze />} />
            <Route path="/research" element={<Research />} />
            <Route path="/pipeline" element={<Pipeline />} />
          </Routes>
        </AnimatePresence>
      </main>
      <Footer />
    </div>
  );
}
