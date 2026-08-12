import { FlaskConical } from 'lucide-react'

export function NavBar() {
  return (
    <nav className="sticky top-0 z-50 w-full border-b border-gray-200 bg-white/85 backdrop-blur-xl">
      <div className="mx-auto flex h-16 max-w-[1600px] items-center justify-between px-4 sm:px-6 lg:px-8">
        <div className="flex items-center gap-3 min-w-0">
          <img src="/logo-mark.svg" alt="FloodVision AI" className="h-10 w-10 shrink-0" />
          <div className="flex flex-col min-w-0">
            <h1 className="text-[15px] font-semibold tracking-tight text-gray-900 leading-tight truncate">
              FloodVision AI
            </h1>
            <span className="text-[11px] font-medium tracking-wide text-gray-400 uppercase truncate">
              Rescue Prioritization System
            </span>
          </div>
        </div>
        <div className="flex items-center gap-2 text-xs text-gray-400">
          <FlaskConical className="h-3.5 w-3.5" />
          <span className="hidden sm:inline">Research Prototype</span>
        </div>
      </div>
    </nav>
  )
}
