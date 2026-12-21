import { useEffect, useState } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import {
  AlertCircle,
  ArrowRight,
  ChevronDown,
  ChevronUp,
  ClipboardPaste,
  FileText,
  Sparkles,
  Trash2,
} from 'lucide-react';
import { API_URL } from '../../lib/api';
import { SAMPLE_PRESETS } from '../../lib/demoData';
import { SpotlightCard } from '../ui/spotlight-card';
import { AnimatedTabs } from '../ui/tabs';
import { FileUpload } from '../ui/file-upload';
import { MovingBorderButton } from '../ui/moving-border';
import { cn } from '../../lib/utils';

const MODELS = [
  { id: 'openai/gpt-oss-120b', label: 'GPT-OSS 120B · Best' },
  { id: 'openai/gpt-oss-20b', label: 'GPT-OSS 20B · Fast' },
  { id: 'qwen/qwen3.8-27b', label: 'Qwen 3.8 27B · Balanced' },
];
const DEPTHS = ['Quick', 'Standard', 'Deep', 'Comprehensive'];
const MAX_PDF_BYTES = 10 * 1024 * 1024;

export function InputWorkspace({
  expanded = true,
  collapsible = true,
  onToggleExpanded,
  onAnalyze,
  loading,
  error,
  hasLiveResult,
  initialDraft = null,
  draftReady = true,
  onDraftChange,
}) {
  const [jd, setJd] = useState(initialDraft?.job_description || '');
  const [resumeText, setResumeText] = useState(initialDraft?.resume_text || '');
  const [resumeTab, setResumeTab] = useState('paste');
  const [model, setModel] = useState(
    MODELS.some((m) => m.id === initialDraft?.model) ? initialDraft.model : MODELS[0].id
  );
  const [depth, setDepth] = useState(initialDraft?.depth || 'Standard');
  const [temp, setTemp] = useState(
    typeof initialDraft?.temperature === 'number' ? initialDraft.temperature : 0.1
  );
  const [activePreset, setActivePreset] = useState('');
  const [localError, setLocalError] = useState('');
  const [uploading, setUploading] = useState(false);
  const [pdfFileName, setPdfFileName] = useState('');
  const [pdfStatus, setPdfStatus] = useState('');

  // Sync hydrated draft from localStorage once ready
  useEffect(() => {
    if (!draftReady || !initialDraft) return;
    if (initialDraft.job_description) setJd(initialDraft.job_description);
    if (initialDraft.resume_text) setResumeText(initialDraft.resume_text);
    if (initialDraft.model && MODELS.some((m) => m.id === initialDraft.model)) {
      setModel(initialDraft.model);
    }
    if (initialDraft.depth) setDepth(initialDraft.depth);
    if (typeof initialDraft.temperature === 'number') setTemp(initialDraft.temperature);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [draftReady]);

  // Persist drafts only after localStorage hydration finishes
  useEffect(() => {
    if (!draftReady) return;
    onDraftChange?.({
      job_description: jd,
      resume_text: resumeText,
      model,
      depth,
      temperature: temp,
    });
  }, [draftReady, jd, resumeText, model, depth, temp, onDraftChange]);

  const applyPreset = (preset) => {
    setJd(preset.jd);
    setResumeText(preset.resume);
    setResumeTab('paste');
    setActivePreset(preset.id);
    setPdfFileName('');
    setPdfStatus('');
    setLocalError('');
  };

  async function handleFileSelect(file) {
    if (!file) return;
    if (!file.name.toLowerCase().endsWith('.pdf')) {
      setLocalError('Please select a valid PDF file (.pdf).');
      return;
    }
    if (file.size > MAX_PDF_BYTES) {
      setLocalError('PDF file exceeds the 10 MB size limit.');
      return;
    }

    setLocalError('');
    setUploading(true);
    setPdfFileName(file.name);
    setPdfStatus('Extracting text...');

    const form = new FormData();
    form.append('file', file);
    try {
      const res = await fetch(`${API_URL}/api/upload-resume`, {
        method: 'POST',
        body: form,
      });
      const data = await res.json().catch(() => null);
      if (res.ok && data?.success) {
        setResumeText(data.text);
        setActivePreset('');
        setPdfStatus(`${data.char_count.toLocaleString()} characters extracted`);
      } else {
        setLocalError(data?.error || data?.detail || 'Could not extract text from PDF.');
        setPdfFileName('');
        setPdfStatus('');
      }
    } catch {
      setLocalError(`Upload failed. Confirm the backend is running at ${API_URL}.`);
      setPdfFileName('');
      setPdfStatus('');
    } finally {
      setUploading(false);
    }
  }

  function handleSubmit() {
    setLocalError('');
    if (!jd.trim() || !resumeText.trim()) {
      setLocalError('Add both a job description and a resume to run the analysis.');
      return;
    }
    onAnalyze({
      job_description: jd,
      resume_text: resumeText,
      model,
      depth,
      temperature: temp,
    });
  }

  const displayError = localError || error;
  const activeModelLabel = MODELS.find((m) => m.id === model)?.label || model;

  return (
    <SpotlightCard className="w-full">
      {/* Compact Header / Collapse Bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 px-6 py-4">
        <div className="flex min-w-0 items-center gap-3">
          <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-slate-900 text-white">
            <Sparkles className="h-4 w-4" />
          </span>
          <div className="min-w-0">
            <h2 className="text-sm font-semibold text-slate-900">
              Analysis Workspace
            </h2>
            <p className="truncate text-xs text-slate-500">
              {expanded
                ? 'Paste a job description and your resume, or try a sample preset.'
                : `${hasLiveResult ? 'Analysis complete' : 'Showing sample preview'} · ${activeModelLabel} · ${depth}`}
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {expanded && (
            <div className="flex items-center gap-1.5">
              <span className="hidden text-[11px] font-medium text-slate-400 sm:inline">
                Samples:
              </span>
              {SAMPLE_PRESETS.map((p) => (
                <button
                  key={p.id}
                  type="button"
                  onClick={() => applyPreset(p)}
                  className={cn(
                    'rounded-lg border px-2.5 py-1 text-xs font-medium transition-colors',
                    activePreset === p.id
                      ? 'border-blue-200 bg-blue-50 text-blue-700'
                      : 'border-slate-200 bg-white text-slate-600 hover:border-slate-300 hover:text-slate-900'
                  )}
                >
                  {p.name}
                </button>
              ))}
            </div>
          )}

          {collapsible && (
            <button
              type="button"
              onClick={onToggleExpanded}
              className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 text-xs font-medium text-slate-700 transition-colors hover:border-slate-300 hover:bg-slate-50"
            >
              <span>{expanded ? 'Collapse' : 'Edit Inputs'}</span>
              {expanded ? (
                <ChevronUp className="h-3.5 w-3.5" />
              ) : (
                <ChevronDown className="h-3.5 w-3.5" />
              )}
            </button>
          )}
        </div>
      </div>

      {/* Expandable Form Body */}
      <AnimatePresence initial={false}>
        {expanded && (
          <motion.div
            key="workspace-body"
            initial={{ height: 0, opacity: 0 }}
            animate={{ height: 'auto', opacity: 1 }}
            exit={{ height: 0, opacity: 0 }}
            transition={{ duration: 0.28, ease: [0.16, 1, 0.3, 1] }}
            className="overflow-hidden"
          >
            <div className="p-6">
              <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
                {/* Job Description Column */}
                <div className="flex flex-col">
                  <div className="mb-2 flex items-center justify-between">
                    <label
                      htmlFor="jd-input"
                      className="text-xs font-semibold uppercase tracking-wider text-slate-500"
                    >
                      1. Target Job Description
                    </label>
                    <div className="flex items-center gap-2.5">
                      {jd.length > 0 && (
                        <span className="font-mono text-[11px] font-medium text-slate-400">
                          {jd.length.toLocaleString()} chars
                        </span>
                      )}
                      {jd && (
                        <button
                          type="button"
                          onClick={() => {
                            setJd('');
                            setActivePreset('');
                          }}
                          className="inline-flex items-center gap-1 text-xs font-medium text-slate-400 transition-colors hover:text-slate-700"
                        >
                          <Trash2 className="h-3 w-3" />
                          Clear
                        </button>
                      )}
                    </div>
                  </div>
                  <div className="relative flex-1">
                    <textarea
                      id="jd-input"
                      rows={9}
                      value={jd}
                      onChange={(e) => {
                        setJd(e.target.value);
                        setActivePreset('');
                      }}
                      placeholder="Paste the job description, required skills, and qualifications..."
                      className="h-full min-h-[212px] w-full resize-y rounded-xl border border-slate-200 bg-slate-50/60 px-4 py-3 text-[13.5px] leading-relaxed text-slate-900 placeholder:text-slate-400 transition-colors focus:border-blue-500 focus:bg-white focus:outline-none focus:ring-4 focus:ring-blue-500/10"
                    />
                  </div>
                </div>

                {/* Resume Column */}
                <div className="flex flex-col">
                  <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                    <span className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                      2. Your Resume
                    </span>

                    <div className="flex items-center gap-2">
                      <AnimatedTabs
                        size="sm"
                        layoutId="resume-input-mode"
                        activeTab={resumeTab}
                        onChange={setResumeTab}
                        tabs={[
                          { id: 'paste', label: 'Paste', icon: <ClipboardPaste className="h-3 w-3" /> },
                          { id: 'upload', label: 'PDF Upload', icon: <FileText className="h-3 w-3" /> },
                        ]}
                      />
                      {resumeText.length > 0 && resumeTab === 'paste' && (
                        <span className="font-mono text-[11px] font-medium text-slate-400">
                          {resumeText.length.toLocaleString()} chars
                        </span>
                      )}
                      {resumeText && resumeTab === 'paste' && (
                        <button
                          type="button"
                          onClick={() => {
                            setResumeText('');
                            setPdfFileName('');
                            setPdfStatus('');
                            setActivePreset('');
                          }}
                          className="inline-flex items-center gap-1 text-xs font-medium text-slate-400 transition-colors hover:text-slate-700"
                        >
                          <Trash2 className="h-3 w-3" />
                        </button>
                      )}
                    </div>
                  </div>

                  {resumeTab === 'paste' ? (
                    <div className="relative flex-1">
                      <textarea
                        id="resume-input"
                        rows={9}
                        value={resumeText}
                        onChange={(e) => {
                          setResumeText(e.target.value);
                          setActivePreset('');
                          setPdfFileName('');
                          setPdfStatus('');
                        }}
                        placeholder="Paste your full resume text here..."
                        className="h-full min-h-[212px] w-full resize-y rounded-xl border border-slate-200 bg-slate-50/60 px-4 py-3 text-[13.5px] leading-relaxed text-slate-900 placeholder:text-slate-400 transition-colors focus:border-blue-500 focus:bg-white focus:outline-none focus:ring-4 focus:ring-blue-500/10"
                      />
                    </div>
                  ) : (
                    <FileUpload
                      uploading={uploading}
                      fileName={pdfFileName}
                      statusText={pdfStatus}
                      onSelectFile={handleFileSelect}
                      onClear={() => {
                        setPdfFileName('');
                        setPdfStatus('');
                        setResumeText('');
                      }}
                    />
                  )}
                </div>
              </div>

              {/* Error Feedback */}
              <AnimatePresence>
                {displayError && (
                  <motion.div
                    initial={{ opacity: 0, y: -4 }}
                    animate={{ opacity: 1, y: 0 }}
                    exit={{ opacity: 0, y: -4 }}
                    role="alert"
                    className="mt-4 flex items-center gap-2.5 rounded-xl border border-slate-300 bg-slate-100 px-4 py-3 text-[13px] font-medium text-slate-900"
                  >
                    <AlertCircle className="h-4 w-4 shrink-0 text-blue-600" />
                    <span>{displayError}</span>
                  </motion.div>
                )}
              </AnimatePresence>

              {/* Controls Footer Bar */}
              <div className="mt-5 flex flex-col gap-4 border-t border-slate-100 pt-5 md:flex-row md:items-end md:justify-between">
                <div className="grid flex-1 grid-cols-1 gap-3 sm:grid-cols-3">
                  <div>
                    <label
                      htmlFor="model-select"
                      className="mb-1.5 block text-[11px] font-semibold uppercase tracking-wider text-slate-500"
                    >
                      Model
                    </label>
                    <select
                      id="model-select"
                      value={model}
                      onChange={(e) => setModel(e.target.value)}
                      className="h-10 w-full rounded-lg border border-slate-200 bg-white px-3 text-[13px] font-medium text-slate-800 transition-colors focus:border-blue-500 focus:outline-none focus:ring-4 focus:ring-blue-500/10"
                    >
                      {MODELS.map((m) => (
                        <option key={m.id} value={m.id}>
                          {m.label}
                        </option>
                      ))}
                    </select>
                  </div>

                  <div>
                    <label
                      htmlFor="depth-select"
                      className="mb-1.5 block text-[11px] font-semibold uppercase tracking-wider text-slate-500"
                    >
                      Depth
                    </label>
                    <select
                      id="depth-select"
                      value={depth}
                      onChange={(e) => setDepth(e.target.value)}
                      className="h-10 w-full rounded-lg border border-slate-200 bg-white px-3 text-[13px] font-medium text-slate-800 transition-colors focus:border-blue-500 focus:outline-none focus:ring-4 focus:ring-blue-500/10"
                    >
                      {DEPTHS.map((d) => (
                        <option key={d} value={d}>
                          {d}
                        </option>
                      ))}
                    </select>
                  </div>

                  <div>
                    <div className="mb-1.5 flex items-center justify-between">
                      <label
                        htmlFor="temp-slider"
                        className="text-[11px] font-semibold uppercase tracking-wider text-slate-500"
                      >
                        Temperature
                      </label>
                      <span className="font-mono text-[11px] font-semibold text-blue-600">
                        {temp.toFixed(1)}
                      </span>
                    </div>
                    <div className="flex h-10 items-center rounded-lg border border-slate-200 bg-white px-3">
                      <input
                        id="temp-slider"
                        type="range"
                        min={0}
                        max={1}
                        step={0.1}
                        value={temp}
                        aria-label="Model creativity temperature"
                        onChange={(e) => setTemp(parseFloat(e.target.value))}
                        className="h-1.5 w-full cursor-pointer appearance-none rounded-full bg-slate-200 accent-blue-600"
                      />
                    </div>
                  </div>
                </div>

                <MovingBorderButton
                  type="button"
                  onClick={handleSubmit}
                  disabled={loading || uploading}
                  containerClassName="shrink-0 md:min-w-[188px]"
                >
                  <span>Analyze Match</span>
                  <ArrowRight className="h-4 w-4 transition-transform group-hover:translate-x-0.5" />
                </MovingBorderButton>
              </div>
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </SpotlightCard>
  );
}
