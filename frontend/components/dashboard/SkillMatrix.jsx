import { useState } from 'react';
import { motion } from 'framer-motion';
import { Check, Copy, Layers, Search } from 'lucide-react';
import { BentoGridItem } from '../ui/bento-grid';
import { AnimatedTabs } from '../ui/tabs';
import { cn } from '../../lib/utils';

export function SkillMatrix({ matched, missing, extra, onNotify }) {
  const [filter, setFilter] = useState('all');
  const [query, setQuery] = useState('');
  const [copiedKey, setCopiedKey] = useState('');

  const allItems = [
    ...matched.map((name) => ({ name, type: 'matched' })),
    ...missing.map((name) => ({ name, type: 'missing' })),
    ...extra.map((name) => ({ name, type: 'extra' })),
  ];

  const q = query.trim().toLowerCase();
  const visible = allItems.filter((item) => {
    const matchesTab = filter === 'all' || item.type === filter;
    const matchesSearch = !q || item.name.toLowerCase().includes(q);
    return matchesTab && matchesSearch;
  });

  async function handleCopy(name, key) {
    try {
      await navigator.clipboard.writeText(name);
      setCopiedKey(key);
      onNotify?.(`Copied "${name}"`);
      setTimeout(() => setCopiedKey(''), 1200);
    } catch {
      // Clipboard unavailable
    }
  }

  return (
    <section id="skills" className="scroll-mt-20">
      <BentoGridItem
        title="Skills Matrix"
        description="Searchable catalog of matched, missing, and bonus competencies · Click any pill to copy"
        icon={<Layers className="h-4 w-4" />}
        headerAction={
          <div className="relative">
            <Search className="pointer-events-none absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-slate-400" />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Filter skills..."
              aria-label="Filter skills"
              className="h-9 w-48 rounded-lg border border-slate-200 bg-slate-50/70 pl-8 pr-3 text-xs text-slate-800 placeholder:text-slate-400 transition-colors focus:border-blue-500 focus:bg-white focus:outline-none focus:ring-4 focus:ring-blue-500/10 sm:w-56"
            />
          </div>
        }
      >
        <div className="mb-5 flex flex-wrap items-center justify-between gap-3">
          <AnimatedTabs
            size="sm"
            layoutId="skill-matrix-filter"
            activeTab={filter}
            onChange={setFilter}
            tabs={[
              { id: 'all', label: 'All', count: allItems.length },
              { id: 'matched', label: 'Matched', count: matched.length },
              { id: 'missing', label: 'Missing', count: missing.length },
              { id: 'extra', label: 'Bonus', count: extra.length },
            ]}
          />

          <div className="flex items-center gap-4 text-[11px] font-medium text-slate-500">
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2 w-2 rounded-full bg-blue-600" />
              Matched
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2 w-2 rounded-full bg-slate-900" />
              Missing
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2 w-2 rounded-full bg-slate-400" />
              Bonus
            </span>
          </div>
        </div>

        {visible.length === 0 ? (
          <div className="rounded-xl border border-dashed border-slate-200 bg-slate-50/60 py-10 text-center text-xs text-slate-500">
            No skills match your current filter.
          </div>
        ) : (
          <div className="flex flex-wrap gap-2">
            {visible.map((item, idx) => {
              const key = `${item.type}-${item.name}-${idx}`;
              const isCopied = copiedKey === key;

              return (
                <motion.button
                  key={key}
                  type="button"
                  layout
                  initial={{ opacity: 0, scale: 0.96 }}
                  animate={{ opacity: 1, scale: 1 }}
                  transition={{ duration: 0.18, delay: Math.min(idx * 0.015, 0.25) }}
                  onClick={() => handleCopy(item.name, key)}
                  className={cn(
                    'inline-flex items-center gap-2 rounded-lg border px-3 py-1.5 text-xs font-medium transition-all duration-150',
                    item.type === 'matched' &&
                      'border-blue-200 bg-blue-50/70 text-blue-900 hover:border-blue-400 hover:bg-blue-50',
                    item.type === 'missing' &&
                      'border-slate-900/20 bg-slate-900 text-white hover:bg-slate-800',
                    item.type === 'extra' &&
                      'border-slate-200 bg-white text-slate-700 hover:border-slate-300 hover:bg-slate-50'
                  )}
                >
                  <span
                    className={cn(
                      'h-1.5 w-1.5 rounded-full',
                      item.type === 'matched' && 'bg-blue-600',
                      item.type === 'missing' && 'bg-white',
                      item.type === 'extra' && 'bg-slate-400'
                    )}
                  />
                  <span>{item.name}</span>
                  {isCopied ? (
                    <Check className="h-3 w-3 opacity-80" />
                  ) : (
                    <Copy className="h-3 w-3 opacity-35" />
                  )}
                </motion.button>
              );
            })}
          </div>
        )}
      </BentoGridItem>
    </section>
  );
}
