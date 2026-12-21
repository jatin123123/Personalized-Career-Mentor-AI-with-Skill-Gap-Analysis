import Head from 'next/head';
import Link from 'next/link';
import { useCallback, useEffect, useRef, useState } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import {
  AlertCircle,
  ArrowRight,
  CheckCircle2,
  Cpu,
  FileText,
  Globe,
  Layers,
  ListChecks,
  MessageSquare,
  ShieldCheck,
  Target,
  Zap,
} from 'lucide-react';
import { Navbar } from '../components/dashboard/Navbar';
import { ExtensionModal } from '../components/dashboard/ExtensionModal';
import { BentoGrid, BentoGridItem } from '../components/ui/bento-grid';
import { SpotlightCard } from '../components/ui/spotlight-card';

const STEPS = [
  {
    num: '01',
    title: 'Provide Job & Resume',
    description:
      'Paste any target job description alongside your resume text, or upload a PDF resume (up to 10 MB) parsed via PyPDF.',
  },
  {
    num: '02',
    title: 'Groq LLM Evaluation',
    description:
      'LangChain orchestrates structured JSON analysis using GPT-OSS 120B, GPT-OSS 20B, or Qwen 3.8 27B with adjustable depth.',
  },
  {
    num: '03',
    title: 'Structured Skill-Gap Report',
    description:
      'Receive match percentage, matched/missing/bonus skill sets, role assessment, action roadmap, and tailored interview questions.',
  },
];

const FEATURES = [
  {
    span: 'md:col-span-4',
    title: 'Precision Skill Mapping',
    description:
      'Separates exact matches, missing job requirements, and transferable bonus skills so you know immediately where to focus.',
    icon: <Target className="h-4 w-4" />,
  },
  {
    span: 'md:col-span-4',
    title: 'Multi-Model Groq Engine',
    description:
      'Switch between GPT-OSS 120B (best quality), GPT-OSS 20B (ultra-fast), and Qwen 3.8 27B (balanced reasoning).',
    icon: <Cpu className="h-4 w-4" />,
  },
  {
    span: 'md:col-span-4',
    title: 'PDF Resume Parsing',
    description:
      'Drag-and-drop PDF upload extracts clean plain text server-side via FastAPI and PyPDF with validation and clear errors.',
    icon: <FileText className="h-4 w-4" />,
  },
  {
    span: 'md:col-span-6',
    title: 'Prioritized Action Roadmap',
    description:
      'Every missing requirement is turned into concrete, role-specific next steps instead of vague generic advice.',
    icon: <ListChecks className="h-4 w-4" />,
  },
  {
    span: 'md:col-span-6',
    title: 'Tailored Interview Preparation',
    description:
      'Generates likely technical and situational questions targeting the exact gaps identified between your resume and the JD.',
    icon: <MessageSquare className="h-4 w-4" />,
  },
  {
    span: 'md:col-span-4',
    title: 'Searchable Skills Matrix',
    description:
      'Filter by Matched, Missing, or Bonus competencies, search instantly, and click any skill pill to copy it.',
    icon: <Layers className="h-4 w-4" />,
  },
  {
    span: 'md:col-span-4',
    title: 'Chrome Extension (MV3)',
    description:
      'Analyze LinkedIn job postings directly inside your browser with your resume saved privately in local storage.',
    icon: <Globe className="h-4 w-4" />,
  },
  {
    span: 'md:col-span-4',
    title: 'Private & Zero Sign-Up',
    description:
      'No account creation required. Export any completed report as JSON or copy a clean Markdown summary in one click.',
    icon: <ShieldCheck className="h-4 w-4" />,
  },
];

const TECH_STACK = [
  { name: 'Next.js 16', role: 'Frontend Framework' },
  { name: 'Tailwind CSS v4', role: 'Utility Styling' },
  { name: 'Aceternity UI', role: 'Component System' },
  { name: 'Framer Motion', role: 'Minimal Animations' },
  { name: 'Recharts', role: 'Data Visualization' },
  { name: 'FastAPI', role: 'Python API Backend' },
  { name: 'LangChain', role: 'LLM Orchestration' },
  { name: 'Groq AI', role: 'Fast Inference API' },
  { name: 'PyPDF', role: 'PDF Text Extraction' },
  { name: 'Chrome MV3', role: 'Browser Extension' },
];

export default function HomePage() {
  const [extOpen, setExtOpen] = useState(false);
  const [toast, setToast] = useState(null);
  const toastTimerRef = useRef(null);

  useEffect(() => {
    return () => {
      if (toastTimerRef.current) clearTimeout(toastTimerRef.current);
    };
  }, []);

  const notify = useCallback((message, type = 'success') => {
    setToast({ message, type });
    if (toastTimerRef.current) clearTimeout(toastTimerRef.current);
    toastTimerRef.current = setTimeout(() => setToast(null), 2600);
  }, []);

  return (
    <div className="relative min-h-screen bg-slate-50 text-slate-900">
      <Head>
        <title>Resume Matcher AI — Personalized Career Mentor</title>
        <meta
          name="description"
          content="Personalized Career Mentor AI with Skill Gap Analysis. Compare your resume against any job description with Groq AI, LangChain, and FastAPI."
        />
        <meta name="viewport" content="width=device-width, initial-scale=1" />
      </Head>

      {/* Subtle dot background */}
      <div
        aria-hidden="true"
        className="bg-dot-minimal pointer-events-none fixed inset-0 z-0 [mask-image:radial-gradient(ellipse_at_top,white_45%,transparent_88%)]"
      />

      <Navbar
        activeRoute="home"
        showHomeLinks={true}
        onOpenExtension={() => setExtOpen(true)}
      />

      <main className="relative z-10 mx-auto max-w-6xl space-y-20 px-4 py-14 sm:px-6 sm:py-20">
        {/* Hero Section */}
        <section className="mx-auto max-w-3xl text-center">
          <motion.div
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.35, ease: [0.16, 1, 0.3, 1] }}
            className="mb-5 inline-flex items-center gap-2 rounded-full border border-slate-200 bg-white px-3.5 py-1 text-xs font-medium text-slate-600 shadow-[0_1px_2px_rgba(15,23,42,0.03)]"
          >
            <Zap className="h-3.5 w-3.5 text-blue-600" />
            <span>Personalized Career Mentor AI · Skill Gap Analysis</span>
          </motion.div>

          <motion.h1
            initial={{ opacity: 0, y: 14 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.42, delay: 0.05, ease: [0.16, 1, 0.3, 1] }}
            className="text-4xl font-semibold tracking-tight text-slate-900 sm:text-5xl sm:leading-[1.1]"
          >
            Know exactly how your resume fits{' '}
            <span className="text-blue-600">any target role</span>
          </motion.h1>

          <motion.p
            initial={{ opacity: 0, y: 12 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.42, delay: 0.1, ease: [0.16, 1, 0.3, 1] }}
            className="mx-auto mt-5 max-w-2xl text-base leading-relaxed text-slate-600 sm:text-[17px]"
          >
            An AI-powered career mentor that compares your resume against real job descriptions to surface matched skills, missing gaps, prioritized action steps, and interview prep—all in seconds.
          </motion.p>

          <motion.div
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.4, delay: 0.16, ease: [0.16, 1, 0.3, 1] }}
            className="mt-8 flex flex-wrap items-center justify-center gap-3"
          >
            <Link
              href="/analyze"
              className="group relative inline-flex h-11 overflow-hidden rounded-xl p-[1.5px] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-500/40"
            >
              <span
                aria-hidden="true"
                className="animate-border-beam absolute inset-[-180%] bg-[conic-gradient(from_90deg_at_50%_50%,#cbd5e1_0%,#2563eb_35%,#0f172a_65%,#cbd5e1_100%)]"
              />
              <span className="relative z-10 inline-flex h-full items-center justify-center gap-2 rounded-[10.5px] bg-slate-900 px-6 text-sm font-medium text-white transition-colors duration-200 group-hover:bg-blue-600">
                <span>Analyze Resume</span>
                <ArrowRight className="h-4 w-4 transition-transform group-hover:translate-x-0.5" />
              </span>
            </Link>

            <button
              type="button"
              onClick={() => setExtOpen(true)}
              className="inline-flex h-11 items-center gap-2 rounded-xl border border-slate-200 bg-white px-5 text-sm font-medium text-slate-700 shadow-[0_1px_2px_rgba(15,23,42,0.03)] transition-colors hover:border-slate-300 hover:bg-slate-50 hover:text-slate-900"
            >
              <Globe className="h-4 w-4 text-slate-500" />
              <span>Chrome Extension</span>
            </button>
          </motion.div>

          {/* Key Project Facts */}
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            transition={{ duration: 0.45, delay: 0.24 }}
            className="mx-auto mt-12 grid max-w-2xl grid-cols-2 gap-4 border-t border-slate-200/80 pt-8 sm:grid-cols-4"
          >
            {[
              { value: '3 Models', label: 'Groq LLMs' },
              { value: '4 Depths', label: 'Analysis Modes' },
              { value: '10 MB', label: 'PDF Upload Limit' },
              { value: '100%', label: 'Free · No Login' },
            ].map((stat) => (
              <div key={stat.label} className="text-center">
                <div className="text-lg font-semibold tracking-tight text-slate-900">
                  {stat.value}
                </div>
                <div className="mt-0.5 text-xs text-slate-500">{stat.label}</div>
              </div>
            ))}
          </motion.div>
        </section>

        {/* Clean About / Architecture Summary Card */}
        <section>
          <SpotlightCard className="p-7 sm:p-10">
            <div className="grid grid-cols-1 items-center gap-8 lg:grid-cols-12">
              <div className="lg:col-span-7">
                <span className="font-mono text-[11px] font-semibold uppercase tracking-wider text-blue-600">
                  About the Project
                </span>
                <h2 className="mt-2 text-2xl font-semibold tracking-tight text-slate-900 sm:text-[28px]">
                  Built to replace guesswork in job applications
                </h2>
                <p className="mt-3 text-sm leading-relaxed text-slate-600 sm:text-[15px]">
                  <strong>Personalized Career Mentor AI</strong> combines structured prompt engineering, FastAPI PDF parsing, and fast Groq inference to evaluate how closely your experience aligns with any role—strictly grounded in the target job description without hallucinating irrelevant skills.
                </p>
                <div className="mt-6 flex flex-wrap gap-2">
                  <Link
                    href="/analyze"
                    className="inline-flex items-center gap-1.5 text-sm font-medium text-blue-600 transition-colors hover:text-blue-700"
                  >
                    <span>Open the Resume Analyzer</span>
                    <ArrowRight className="h-4 w-4" />
                  </Link>
                </div>
              </div>

              {/* Clean static output preview card */}
              <div className="rounded-xl border border-slate-200 bg-slate-50 p-5 lg:col-span-5">
                <div className="mb-4 flex items-center justify-between border-b border-slate-200/80 pb-3">
                  <span className="text-xs font-semibold text-slate-800">
                    Sample Output Structure
                  </span>
                  <span className="rounded-full border border-blue-200 bg-blue-50 px-2 py-0.5 text-[10px] font-medium text-blue-700">
                    JSON + UI
                  </span>
                </div>

                <div className="space-y-3 text-xs">
                  <div className="flex items-center justify-between">
                    <span className="text-slate-500">Match Score</span>
                    <span className="font-mono font-semibold text-blue-600">0–100%</span>
                  </div>
                  <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-200">
                    <div className="h-full w-[82%] rounded-full bg-blue-600" />
                  </div>
                  <div className="flex flex-wrap gap-1.5 pt-1">
                    <span className="rounded-md border border-blue-200 bg-blue-50 px-2 py-0.5 font-medium text-blue-800">
                      Matched Skills
                    </span>
                    <span className="rounded-md bg-slate-900 px-2 py-0.5 font-medium text-white">
                      Missing Gaps
                    </span>
                    <span className="rounded-md border border-slate-200 bg-white px-2 py-0.5 font-medium text-slate-700">
                      Bonus Skills
                    </span>
                  </div>
                  <div className="space-y-1.5 border-t border-slate-200/80 pt-3 text-slate-600">
                    <div className="flex items-center gap-2">
                      <CheckCircle2 className="h-3.5 w-3.5 text-blue-600" />
                      <span>Strengths &amp; improvement areas</span>
                    </div>
                    <div className="flex items-center gap-2">
                      <CheckCircle2 className="h-3.5 w-3.5 text-blue-600" />
                      <span>Actionable skill-closing roadmap</span>
                    </div>
                    <div className="flex items-center gap-2">
                      <CheckCircle2 className="h-3.5 w-3.5 text-blue-600" />
                      <span>Targeted interview questions</span>
                    </div>
                  </div>
                </div>
              </div>
            </div>
          </SpotlightCard>
        </section>

        {/* How It Works */}
        <section id="how-it-works" className="scroll-mt-20">
          <div className="mb-8 flex flex-col justify-between gap-2 sm:flex-row sm:items-end">
            <div>
              <span className="font-mono text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                Workflow
              </span>
              <h2 className="mt-1 text-2xl font-semibold tracking-tight text-slate-900">
                How it works
              </h2>
            </div>
            <p className="text-sm text-slate-500">
              Three steps from raw resume to actionable report.
            </p>
          </div>

          <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
            {STEPS.map((step, idx) => (
              <motion.div
                key={step.num}
                initial={{ opacity: 0, y: 12 }}
                whileInView={{ opacity: 1, y: 0 }}
                viewport={{ once: true, margin: '-40px' }}
                transition={{ duration: 0.32, delay: idx * 0.06 }}
                className="rounded-2xl border border-slate-200/90 bg-white p-6 shadow-[0_1px_2px_rgba(15,23,42,0.03)]"
              >
                <span className="inline-flex h-7 w-7 items-center justify-center rounded-lg bg-slate-900 font-mono text-[11px] font-semibold text-white">
                  {step.num}
                </span>
                <h3 className="mt-4 text-[15px] font-semibold text-slate-900">
                  {step.title}
                </h3>
                <p className="mt-1.5 text-sm leading-relaxed text-slate-500">
                  {step.description}
                </p>
              </motion.div>
            ))}
          </div>
        </section>

        {/* Features Bento Grid */}
        <section id="features" className="scroll-mt-20">
          <div className="mb-8 flex flex-col justify-between gap-2 sm:flex-row sm:items-end">
            <div>
              <span className="font-mono text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                Capabilities
              </span>
              <h2 className="mt-1 text-2xl font-semibold tracking-tight text-slate-900">
                Everything included
              </h2>
            </div>
            <p className="text-sm text-slate-500">
              Designed for clarity, speed, and zero clutter.
            </p>
          </div>

          <BentoGrid>
            {FEATURES.map((feature) => (
              <BentoGridItem
                key={feature.title}
                className={feature.span}
                title={feature.title}
                description={feature.description}
                icon={feature.icon}
              />
            ))}
          </BentoGrid>
        </section>

        {/* Tech Stack */}
        <section id="stack" className="scroll-mt-20">
          <div className="mb-6">
            <span className="font-mono text-[11px] font-semibold uppercase tracking-wider text-slate-400">
              Architecture
            </span>
            <h2 className="mt-1 text-2xl font-semibold tracking-tight text-slate-900">
              Technology stack
            </h2>
          </div>

          <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 md:grid-cols-5">
            {TECH_STACK.map((item) => (
              <div
                key={item.name}
                className="rounded-xl border border-slate-200/90 bg-white px-4 py-3.5 transition-colors hover:border-blue-200 hover:bg-blue-50/40"
              >
                <div className="text-[13px] font-semibold text-slate-900">
                  {item.name}
                </div>
                <div className="mt-0.5 text-[11px] text-slate-500">
                  {item.role}
                </div>
              </div>
            ))}
          </div>
        </section>

        {/* Bottom CTA */}
        <section className="rounded-2xl border border-slate-200 bg-slate-900 px-6 py-12 text-center text-white sm:px-10">
          <h2 className="text-2xl font-semibold tracking-tight sm:text-3xl">
            Ready to test your resume?
          </h2>
          <p className="mx-auto mt-2.5 max-w-lg text-sm leading-relaxed text-slate-300">
            Jump straight into the analyzer, paste a job description or load a sample preset, and get structured feedback in seconds.
          </p>
          <div className="mt-6 flex flex-wrap items-center justify-center gap-3">
            <Link
              href="/analyze"
              className="inline-flex h-11 items-center gap-2 rounded-xl bg-white px-6 text-sm font-medium text-slate-900 transition-colors hover:bg-blue-50 hover:text-blue-700"
            >
              <span>Analyze Resume</span>
              <ArrowRight className="h-4 w-4" />
            </Link>
            <button
              type="button"
              onClick={() => setExtOpen(true)}
              className="inline-flex h-11 items-center gap-2 rounded-xl border border-slate-700 bg-slate-800/80 px-5 text-sm font-medium text-slate-100 transition-colors hover:border-slate-500 hover:bg-slate-800"
            >
              <Globe className="h-4 w-4" />
              <span>Download Extension</span>
            </button>
          </div>
        </section>
      </main>

      <footer className="relative z-10 border-t border-slate-200/80 bg-white/70">
        <div className="mx-auto flex max-w-6xl flex-col items-center justify-between gap-2 px-4 py-5 text-xs text-slate-500 sm:flex-row sm:px-6">
          <span>
            <strong className="font-semibold text-slate-800">Resume Matcher AI</strong> · Built by Jatin Jangid
          </span>
          <span className="font-mono text-[11px] text-slate-400">
            Groq AI · LangChain · FastAPI · Next.js
          </span>
        </div>
      </footer>

      <ExtensionModal
        open={extOpen}
        onClose={() => setExtOpen(false)}
        onNotify={notify}
      />

      <AnimatePresence>
        {toast && (
          <motion.div
            role="status"
            aria-live="polite"
            initial={{ opacity: 0, y: 12 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: 12 }}
            transition={{ duration: 0.18 }}
            className="fixed bottom-5 left-1/2 z-50 flex -translate-x-1/2 items-center gap-2 rounded-full border border-slate-200 bg-slate-900 px-4 py-2 text-xs font-medium text-white shadow-lg"
          >
            {toast.type === 'error' ? (
              <AlertCircle className="h-3.5 w-3.5 text-slate-300" />
            ) : (
              <CheckCircle2 className="h-3.5 w-3.5 text-blue-400" />
            )}
            <span>{toast.message}</span>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
