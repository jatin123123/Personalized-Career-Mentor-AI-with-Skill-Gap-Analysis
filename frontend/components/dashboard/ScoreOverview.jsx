import {
  BarChart,
  Bar,
  Cell,
  PolarAngleAxis,
  RadialBar,
  RadialBarChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
  CartesianGrid,
} from 'recharts';
import {
  Award,
  Check,
  Minus,
  Plus,
  BarChart3,
  ShieldCheck,
  Target,
} from 'lucide-react';
import { HoverEffect } from '../ui/card-hover-effect';
import { BentoGrid, BentoGridItem } from '../ui/bento-grid';

function ChartTooltip({ active, payload, label }) {
  if (!active || !payload?.length) return null;
  return (
    <div className="rounded-lg border border-slate-200 bg-white px-3 py-2 shadow-sm">
      <p className="text-xs font-medium text-slate-500">{label}</p>
      <p className="mt-0.5 text-sm font-semibold text-slate-900">
        {payload[0].value} skills
      </p>
    </div>
  );
}

export function ScoreOverview({ result, matched, missing, extra }) {
  const pct = Math.min(Math.max(Number(result?.overall_match_percentage) || 0, 0), 100);
  const totalReq = Math.max(matched.length + missing.length, 1);
  const coveragePct = Math.round((matched.length / totalReq) * 100);

  const fitLabel =
    pct >= 80 ? 'Strong Match' : pct >= 60 ? 'Moderate Match' : 'Needs Work';

  const kpiItems = [
    {
      id: 'score',
      title: 'Overall Match',
      value: `${pct}%`,
      meta: fitLabel,
      progress: pct,
      barClass: 'bg-blue-600',
      icon: <Award className="h-3.5 w-3.5" />,
    },
    {
      id: 'matched',
      title: 'Matched Skills',
      value: matched.length,
      meta: `of ${totalReq} req.`,
      progress: coveragePct,
      barClass: 'bg-blue-500',
      icon: <Check className="h-3.5 w-3.5" />,
    },
    {
      id: 'missing',
      title: 'Missing Gaps',
      value: missing.length,
      meta: 'to address',
      progress: Math.round((missing.length / totalReq) * 100),
      barClass: 'bg-slate-900',
      icon: <Minus className="h-3.5 w-3.5" />,
    },
    {
      id: 'extra',
      title: 'Bonus Skills',
      value: extra.length,
      meta: 'transferable',
      progress: Math.min(100, extra.length * 16),
      barClass: 'bg-slate-400',
      icon: <Plus className="h-3.5 w-3.5" />,
    },
  ];

  const radialData = [{ name: 'Match', value: pct, fill: '#2563eb' }];
  const barData = [
    { name: 'Matched', count: matched.length, fill: '#2563eb' },
    { name: 'Missing', count: missing.length, fill: '#0f172a' },
    { name: 'Bonus', count: extra.length, fill: '#94a3b8' },
  ];

  const assessmentRows = [
    { label: 'Selection Odds', value: result?.selection_probability || 'Not specified' },
    { label: 'Experience', value: result?.experience_match || 'Aligned' },
    { label: 'Education', value: result?.education_match || 'Meets criteria' },
    ...(result?.salary_competitiveness
      ? [{ label: 'Compensation', value: result.salary_competitiveness }]
      : []),
  ];

  return (
    <section id="overview" className="scroll-mt-20 space-y-4">
      <HoverEffect items={kpiItems} />

      <BentoGrid>
        {/* Minimal Match Score Ring */}
        <BentoGridItem
          className="md:col-span-4"
          title="Alignment Score"
          description="Weighted resume-to-role fit percentage"
          icon={<Target className="h-4 w-4" />}
          headerAction={
            <span className="rounded-full border border-blue-200 bg-blue-50 px-2.5 py-0.5 text-[11px] font-medium text-blue-700">
              {fitLabel}
            </span>
          }
        >
          <div className="relative flex h-[200px] items-center justify-center">
            <ResponsiveContainer width="100%" height="100%">
              <RadialBarChart
                cx="50%"
                cy="54%"
                innerRadius="68%"
                outerRadius="92%"
                barSize={14}
                data={radialData}
                startAngle={220}
                endAngle={-40}
              >
                <PolarAngleAxis
                  type="number"
                  domain={[0, 100]}
                  angleAxisId={0}
                  tick={false}
                />
                <RadialBar
                  background={{ fill: '#f1f5f9' }}
                  dataKey="value"
                  cornerRadius={8}
                />
              </RadialBarChart>
            </ResponsiveContainer>
            <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center pt-2">
              <span className="text-4xl font-semibold tracking-tight tabular-nums text-slate-900">
                {pct}%
              </span>
              <span className="mt-1 font-mono text-[11px] uppercase tracking-wider text-slate-400">
                {coveragePct}% Coverage
              </span>
            </div>
          </div>
        </BentoGridItem>

        {/* Minimal Skill Distribution Bar Chart */}
        <BentoGridItem
          className="md:col-span-4"
          title="Skill Distribution"
          description="Breakdown by requirement category"
          icon={<BarChart3 className="h-4 w-4" />}
        >
          <div className="h-[200px] w-full pt-2">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={barData} margin={{ top: 8, right: 8, left: -24, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#f1f5f9" />
                <XAxis
                  dataKey="name"
                  axisLine={false}
                  tickLine={false}
                  tick={{ fill: '#64748b', fontSize: 12, fontWeight: 500 }}
                />
                <YAxis
                  allowDecimals={false}
                  axisLine={false}
                  tickLine={false}
                  tick={{ fill: '#94a3b8', fontSize: 11 }}
                />
                <Tooltip content={<ChartTooltip />} cursor={{ fill: '#f8fafc' }} />
                <Bar dataKey="count" radius={[8, 8, 2, 2]} maxBarSize={46}>
                  {barData.map((entry) => (
                    <Cell key={entry.name} fill={entry.fill} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </BentoGridItem>

        {/* Executive Assessment */}
        <BentoGridItem
          className="md:col-span-4"
          title="Role Assessment"
          description="Qualitative hiring readiness signals"
          icon={<ShieldCheck className="h-4 w-4" />}
        >
          <div className="divide-y divide-slate-100">
            {assessmentRows.map((row) => (
              <div
                key={row.label}
                className="flex items-center justify-between gap-4 py-3 first:pt-1 last:pb-0"
              >
                <span className="text-xs font-medium text-slate-500">
                  {row.label}
                </span>
                <span className="text-right text-[13px] font-semibold text-slate-900">
                  {row.value}
                </span>
              </div>
            ))}
          </div>
        </BentoGridItem>
      </BentoGrid>
    </section>
  );
}
