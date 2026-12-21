import Link from 'next/link';
import { motion } from 'framer-motion';
import { ArrowRight, Globe, Home, Sparkles } from 'lucide-react';
import { cn } from '../../lib/utils';

export function Navbar({
  activeRoute = 'home',
  onOpenExtension,
  showHomeLinks = false,
}) {
  const routes = [
    { id: 'home', href: '/', label: 'Home', icon: <Home className="h-3.5 w-3.5" /> },
    { id: 'analyze', href: '/analyze', label: 'Analyze Resume', icon: <Sparkles className="h-3.5 w-3.5" /> },
  ];

  return (
    <header className="sticky top-0 z-30 border-b border-slate-200/90 bg-white/85 backdrop-blur-md">
      <div className="mx-auto flex h-14 max-w-6xl items-center justify-between gap-4 px-4 sm:px-6">
        <div className="flex items-center gap-5">
          <Link href="/" className="flex items-center gap-2.5">
            <span className="flex h-7 w-7 items-center justify-center rounded-lg bg-slate-900 text-white">
              <Sparkles className="h-3.5 w-3.5" />
            </span>
            <span className="text-sm font-semibold tracking-tight text-slate-900">
              Resume Matcher
            </span>
          </Link>

          <nav
            aria-label="Primary navigation"
            className="hidden items-center gap-1 rounded-lg border border-slate-200 bg-slate-100/90 p-0.5 sm:inline-flex"
          >
            {routes.map((route) => {
              const isActive = activeRoute === route.id;
              return (
                <Link
                  key={route.id}
                  href={route.href}
                  className={cn(
                    'relative inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 text-xs font-medium transition-colors',
                    isActive ? 'text-slate-900' : 'text-slate-500 hover:text-slate-800'
                  )}
                >
                  {isActive && (
                    <motion.span
                      layoutId="primary-nav-pill"
                      transition={{ type: 'spring', bounce: 0.18, duration: 0.34 }}
                      className="absolute inset-0 rounded-md bg-white shadow-[0_1px_2px_rgba(15,23,42,0.08)] ring-1 ring-slate-200/70"
                    />
                  )}
                  <span className="relative z-10 inline-flex items-center gap-1.5">
                    {route.icon}
                    <span>{route.label}</span>
                  </span>
                </Link>
              );
            })}
          </nav>

          {showHomeLinks && (
            <nav
              aria-label="Page sections"
              className="hidden items-center gap-1 md:flex"
            >
              <a
                href="#how-it-works"
                className="rounded-md px-2 py-1 text-xs font-medium text-slate-500 transition-colors hover:bg-slate-100 hover:text-slate-900"
              >
                How it works
              </a>
              <a
                href="#features"
                className="rounded-md px-2 py-1 text-xs font-medium text-slate-500 transition-colors hover:bg-slate-100 hover:text-slate-900"
              >
                Features
              </a>
              <a
                href="#stack"
                className="rounded-md px-2 py-1 text-xs font-medium text-slate-500 transition-colors hover:bg-slate-100 hover:text-slate-900"
              >
                Tech Stack
              </a>
            </nav>
          )}
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={onOpenExtension}
            className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-2.5 text-xs font-medium text-slate-700 transition-colors hover:border-slate-300 hover:bg-slate-50"
          >
            <Globe className="h-3.5 w-3.5 text-slate-500" />
            <span className="hidden sm:inline">Extension</span>
          </button>

          {activeRoute !== 'analyze' && (
            <Link
              href="/analyze"
              className="inline-flex h-8 items-center gap-1.5 rounded-lg bg-slate-900 px-3 text-xs font-medium text-white transition-colors hover:bg-blue-600"
            >
              <span>Analyze Resume</span>
              <ArrowRight className="h-3.5 w-3.5" />
            </Link>
          )}
        </div>
      </div>
    </header>
  );
}
