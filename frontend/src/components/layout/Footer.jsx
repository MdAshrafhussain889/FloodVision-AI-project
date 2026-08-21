import { Waves } from 'lucide-react';

const techStack = [
  { name: 'PyTorch', bg: 'bg-orange-50', text: 'text-orange-600', border: 'border-orange-100' },
  { name: 'FastAPI', bg: 'bg-teal-50', text: 'text-teal-600', border: 'border-teal-100' },
  { name: 'React', bg: 'bg-blue-50', text: 'text-blue-600', border: 'border-blue-100' },
  { name: 'Tailwind', bg: 'bg-sky-50', text: 'text-sky-600', border: 'border-sky-100' },
];

export default function Footer() {
  return (
    <footer className="mt-auto border-t border-slate-200 bg-white">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-10">
        <div className="flex flex-col items-center gap-5">

          <div className="flex items-center gap-2.5">
            <div className="w-7 h-7 rounded-lg bg-primary flex items-center justify-center">
              <Waves className="w-3.5 h-3.5 text-white" />
            </div>
            <span className="text-sm font-semibold">
              <span className="text-slate-700">FloodVision</span>
              <span className="text-primary">AI</span>
            </span>
          </div>

          <p className="text-sm text-slate-500">
            4-stage deep learning pipeline
          </p>

          <div className="flex flex-wrap justify-center gap-2">
            {techStack.map(({ name, bg, text, border }) => (
              <span
                key={name}
                className={`px-3 py-1 text-xs font-medium rounded-full border ${bg} ${text} ${border}`}
              >
                {name}
              </span>
            ))}
          </div>

          <p className="text-xs text-slate-500 mt-2">
            &copy; 2026 FloodVision AI
          </p>

        </div>
      </div>
    </footer>
  );
}
