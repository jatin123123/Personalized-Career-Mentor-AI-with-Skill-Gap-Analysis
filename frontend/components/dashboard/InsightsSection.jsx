import { useState } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import {
  AlertCircle,
  CheckCircle2,
  ChevronDown,
  Copy,
  ListChecks,
  MessageSquare,
} from 'lucide-react';
import { BentoGrid, BentoGridItem } from '../ui/bento-grid';
import { Timeline } from '../ui/timeline';
import { cn } from '../../lib/utils';

export function InsightsSection({
  strengths,
  improvements,
  recs,
  interview,
  onNotify,
}) {
  const [openIdx, setOpenIdx] = useState(0);

  async function copyText(text) {
    try {
      await navigator.clipboard.writeText(text);
      onNotify?.('Copied question to clipboard');
    } catch {
      // Clipboard unavailable
    }
  }

  return (
    <section id="insights" className="scroll-mt-20 space-y-4">
      <BentoGrid>
        {/* Key Strengths */}
        <BentoGridItem
          className="md:col-span-6"
          title="Key Strengths"
          description="What makes your profile competitive for this role"
          icon={<CheckCircle2 className="h-4 w-4" />}
        >
          {strengths.length === 0 ? (
            <p className="text-xs text-slate-400">No strengths identified.</p>
          ) : (
            <ul className="space-y-2.5">
              {strengths.map((item, idx) => (
                <li
                  key={idx}
                  className="flex gap-3 rounded-xl border border-slate-100 bg-slate-50/70 px-4 py-3 text-[13.5px] leading-relaxed text-slate-700"
                >
                  <span className="mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-md bg-blue-50 font-mono text-[10px] font-semibold text-blue-700 ring-1 ring-blue-100">
                    {idx + 1}
                  </span>
                  <span>{item}</span>
                </li>
              ))}
            </ul>
          )}
        </BentoGridItem>

        {/* Improvement Areas */}
        <BentoGridItem
          className="md:col-span-6"
          title="Improvement Areas"
          description="Targeted edits to strengthen your resume alignment"
          icon={<AlertCircle className="h-4 w-4" />}
        >
          {improvements.length === 0 ? (
            <p className="text-xs text-slate-400">No gaps flagged.</p>
          ) : (
            <ul className="space-y-2.5">
              {improvements.map((item, idx) => (
                <li
                  key={idx}
                  className="flex gap-3 rounded-xl border border-slate-100 bg-slate-50/70 px-4 py-3 text-[13.5px] leading-relaxed text-slate-700"
                >
                  <span className="mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-md bg-slate-900 font-mono text-[10px] font-semibold text-white">
                    {idx + 1}
                  </span>
                  <span>{item}</span>
                </li>
              ))}
            </ul>
          )}
        </BentoGridItem>

        {/* Action Roadmap — Aceternity Timeline */}
        {recs.length > 0 && (
          <BentoGridItem
            className={interview.length > 0 ? 'md:col-span-6' : 'md:col-span-12'}
            title="Action Roadmap"
            description="Step-by-step sequence to close high-priority skill gaps"
            icon={<ListChecks className="h-4 w-4" />}
          >
            <Timeline items={recs} />
          </BentoGridItem>
        )}

        {/* Interview Prep Accordion */}
        {interview.length > 0 && (
          <BentoGridItem
            className={recs.length > 0 ? 'md:col-span-6' : 'md:col-span-12'}
            title="Interview Preparation"
            description="Likely technical questions tailored to detected gaps"
            icon={<MessageSquare className="h-4 w-4" />}
          >
            <div className="divide-y divide-slate-100 overflow-hidden rounded-xl border border-slate-200/80">
              {interview.map((question, idx) => {
                const isOpen = openIdx === idx;
                return (
                  <div key={idx} className="bg-white">
                    <button
                      type="button"
                      onClick={() => setOpenIdx(isOpen ? -1 : idx)}
                      className="flex w-full items-center justify-between gap-3 px-4 py-3.5 text-left transition-colors hover:bg-slate-50"
                    >
                      <span className="flex items-center gap-2.5 text-[13.5px] font-medium text-slate-900">
                        <span className="font-mono text-[11px] font-semibold text-slate-400">
                          Q{idx + 1}
                        </span>
                        <span className="line-clamp-2">{question}</span>
                      </span>
                      <ChevronDown
                        className={cn(
                          'h-4 w-4 shrink-0 text-slate-400 transition-transform duration-200',
                          isOpen && 'rotate-180 text-blue-600'
                        )}
                      />
                    </button>

                    <AnimatePresence initial={false}>
                      {isOpen && (
                        <motion.div
                          initial={{ height: 0, opacity: 0 }}
                          animate={{ height: 'auto', opacity: 1 }}
                          exit={{ height: 0, opacity: 0 }}
                          transition={{ duration: 0.2 }}
                          className="overflow-hidden"
                        >
                          <div className="flex items-center justify-between gap-3 border-t border-slate-100 bg-slate-50/70 px-4 py-3">
                            <p className="text-xs leading-relaxed text-slate-600">
                              Prepare a structured STAR answer with concrete metrics, trade-offs, and architecture decisions.
                            </p>
                            <button
                              type="button"
                              onClick={() => copyText(question)}
                              className="inline-flex shrink-0 items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-[11px] font-medium text-slate-700 transition-colors hover:border-blue-300 hover:text-blue-700"
                            >
                              <Copy className="h-3 w-3" />
                              Copy
                            </button>
                          </div>
                        </motion.div>
                      )}
                    </AnimatePresence>
                  </div>
                );
              })}
            </div>
          </BentoGridItem>
        )}
      </BentoGrid>
    </section>
  );
}
