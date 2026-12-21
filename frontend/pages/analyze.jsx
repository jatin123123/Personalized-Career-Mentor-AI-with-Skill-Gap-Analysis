import Head from 'next/head';
import Link from 'next/link';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import {
  AlertCircle,
  ArrowLeft,
  CheckCircle2,
  Copy,
  Download,
} from 'lucide-react';
import { API_URL } from '../lib/api';
import { buildMarkdownSummary, parseList } from '../lib/analysis';
import { loadDraft, saveDraft } from '../lib/storage';
import { Navbar } from '../components/dashboard/Navbar';
import { InputWorkspace } from '../components/dashboard/InputWorkspace';
import { ScoreOverview } from '../components/dashboard/ScoreOverview';
import { SkillMatrix } from '../components/dashboard/SkillMatrix';
import { InsightsSection } from '../components/dashboard/InsightsSection';
import { ExtensionModal } from '../components/dashboard/ExtensionModal';
import { MultiStepLoader } from '../components/ui/multi-step-loader';

export default function AnalyzePage() {
  const [draft, setDraft] = useState(null);
  const [draftReady, setDraftReady] = useState(false);
  const [result, setResult] = useState(null);
  const [meta, setMeta] = useState(null);
  const [inputExpanded, setInputExpanded] = useState(true);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [extOpen, setExtOpen] = useState(false);
  const [toast, setToast] = useState(null);
  const toastTimerRef = useRef(null);

  useEffect(() => {
    setDraft(loadDraft());
    setDraftReady(true);
    return () => {
      if (toastTimerRef.current) clearTimeout(toastTimerRef.current);
    };
  }, []);

  const notify = useCallback((message, type = 'success') => {
    setToast({ message, type });
    if (toastTimerRef.current) clearTimeout(toastTimerRef.current);
    toastTimerRef.current = setTimeout(() => setToast(null), 2600);
  }, []);

  const handleDraftChange = useCallback((nextDraft) => {
    saveDraft(nextDraft);
  }, []);

  const matched      = useMemo(() => parseList(result?.skills_matched), [result]);
  const missing      = useMemo(() => parseList(result?.skills_missing), [result]);
  const extra        = useMemo(() => parseList(result?.skills_extra), [result]);
  const strengths    = useMemo(() => parseList(result?.strength_areas), [result]);
  const improvements = useMemo(() => parseList(result?.improvement_areas), [result]);
  const recs         = useMemo(() => parseList(result?.specific_recommendations), [result]);
  const interview    = useMemo(() => parseList(result?.interview_preparation), [result]);

  async function handleAnalyze(payload) {
    setError('');
    setLoading(true);
    saveDraft(payload);
    try {
      const res = await fetch(`${API_URL}/api/analyze`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      const data = await res.json().catch(() => null);
      if (res.ok && data?.success && data?.result) {
        setResult(data.result);
        setMeta({
          model: payload.model,
          depth: payload.depth,
          analyzedAt: new Date().toISOString(),
        });
        setInputExpanded(false);
        notify('Analysis complete');
        setTimeout(() => {
          document.getElementById('results')?.scrollIntoView({ behavior: 'smooth', block: 'start' });
        }, 160);
      } else {
        setError(
          data?.error ||
            data?.detail ||
            `Analysis failed (HTTP ${res.status}). Check your model selection and GROQ_API_KEY.`
        );
      }
    } catch {
      setError(`Could not reach backend server at ${API_URL}. Make sure FastAPI is running.`);
    } finally {
      setLoading(false);
    }
  }

  function handleExportJson() {
    if (!result) return;
    const blob = new Blob([JSON.stringify(result, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `resume_match_analysis_${Date.now()}.json`;
    a.click();
    URL.revokeObjectURL(url);
    notify('Exported analysis report as JSON');
  }

  async function handleCopySummary() {
    if (!result) return;
    const md = buildMarkdownSummary(result, { matched, missing, extra, recs });
    try {
      await navigator.clipboard.writeText(md);
      notify('Copied Markdown summary to clipboard');
    } catch {
      notify('Clipboard unavailable in this browser context', 'error');
    }
  }

  return (
    <div className="relative min-h-screen bg-slate-50 text-slate-900">
      <Head>
        <title>Analyze Resume — Resume Matcher AI</title>
        <meta
          name="description"
          content="Paste a job description and upload your PDF resume for instant Groq AI skill-gap analysis."
        />
        <meta name="viewport" content="width=device-width, initial-scale=1" />
      </Head>

      <div
        aria-hidden="true"
        className="bg-dot-minimal pointer-events-none fixed inset-0 z-0 [mask-image:radial-gradient(ellipse_at_top,white_40%,transparent_88%)]"
      />

      <Navbar
        activeRoute="analyze"
        onOpenExtension={() => setExtOpen(true)}
      />

      <main className="relative z-10 mx-auto max-w-6xl space-y-6 px-4 py-8 sm:px-6">
        <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-end">
          <div>
            <Link
              href="/"
              className="mb-2 inline-flex items-center gap-1.5 text-xs font-medium text-slate-500 transition-colors hover:text-slate-900"
            >
              <ArrowLeft className="h-3.5 w-3.5" />
              <span>Back to Home</span>
            </Link>
            <h1 className="text-2xl font-semibold tracking-tight text-slate-900 sm:text-[28px]">
              Analyze Resume
            </h1>
            <p className="mt-1 text-sm text-slate-500">
              Add a target job description and your resume text or PDF to run a skill-gap evaluation.
            </p>
          </div>

          {result && (
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={handleCopySummary}
                className="inline-flex h-9 items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 text-xs font-medium text-slate-700 shadow-[0_1px_2px_rgba(15,23,42,0.03)] transition-colors hover:border-slate-300 hover:bg-slate-50"
              >
                <Copy className="h-3.5 w-3.5 text-slate-500" />
                <span>Copy Summary</span>
              </button>
              <button
                type="button"
                onClick={handleExportJson}
                className="inline-flex h-9 items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 text-xs font-medium text-slate-700 shadow-[0_1px_2px_rgba(15,23,42,0.03)] transition-colors hover:border-slate-300 hover:bg-slate-50"
              >
                <Download className="h-3.5 w-3.5 text-slate-500" />
                <span>Export JSON</span>
              </button>
            </div>
          )}
        </div>

        <InputWorkspace
          expanded={inputExpanded}
          collapsible={Boolean(result)}
          onToggleExpanded={() => setInputExpanded((prev) => !prev)}
          initialDraft={draft}
          draftReady={draftReady}
          onDraftChange={handleDraftChange}
          onAnalyze={handleAnalyze}
          loading={loading}
          error={error}
          hasLiveResult={Boolean(result)}
        />

        {/* Inline Results (appear right after analysis) */}
        <AnimatePresence>
          {result && (
            <motion.div
              id="results"
              initial={{ opacity: 0, y: 12 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.3, ease: [0.16, 1, 0.3, 1] }}
              className="scroll-mt-20 space-y-6 pt-2"
            >
              <div className="flex flex-wrap items-center justify-between gap-2 border-t border-slate-200/80 pt-6">
                <span className="font-mono text-[11px] font-semibold uppercase tracking-wider text-blue-600">
                  Analysis Report {meta?.model ? `· ${meta.model}` : ''} {meta?.depth ? `· ${meta.depth}` : ''}
                </span>
                <button
                  type="button"
                  onClick={() => setInputExpanded(true)}
                  className="text-xs font-medium text-slate-500 transition-colors hover:text-slate-900"
                >
                  Edit inputs &amp; re-run
                </button>
              </div>

              <ScoreOverview
                result={result}
                matched={matched}
                missing={missing}
                extra={extra}
              />

              <SkillMatrix
                matched={matched}
                missing={missing}
                extra={extra}
                onNotify={notify}
              />

              <InsightsSection
                strengths={strengths}
                improvements={improvements}
                recs={recs}
                interview={interview}
                onNotify={notify}
              />
            </motion.div>
          )}
        </AnimatePresence>
      </main>

      <footer className="relative z-10 mt-14 border-t border-slate-200/80 bg-white/70">
        <div className="mx-auto flex max-w-6xl flex-col items-center justify-between gap-2 px-4 py-5 text-xs text-slate-500 sm:flex-row sm:px-6">
          <span>
            <strong className="font-semibold text-slate-800">Resume Matcher AI</strong> · Built by Jatin Jangid
          </span>
          <span className="font-mono text-[11px] text-slate-400">
            Groq AI · LangChain · FastAPI · Next.js
          </span>
        </div>
      </footer>

      <MultiStepLoader loading={loading} />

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
