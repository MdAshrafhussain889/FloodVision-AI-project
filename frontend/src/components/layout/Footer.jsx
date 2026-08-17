import { Waves } from 'lucide-react';

export default function Footer() {
  return (
    <footer className="border-t border-dark-border bg-dark-bg mt-auto">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8">
        <div className="flex flex-col items-center gap-4">
          <div className="flex items-center gap-2 text-slate-400">
            <Waves className="w-4 h-4 text-flood" />
            <span className="text-sm">FloodVision AI</span>
          </div>
          <div className="flex flex-wrap justify-center gap-2">
            {['PyTorch', 'FastAPI', 'React', 'Tailwind CSS'].map((t) => (
              <span key={t} className="px-2.5 py-1 text-xs rounded-full bg-dark-card border border-dark-border text-slate-400">
                {t}
              </span>
            ))}
          </div>
          <p className="text-xs text-slate-500">
            Built with PyTorch + React | FloodVision AI © 2026
          </p>
        </div>
      </div>
    </footer>
  );
}
