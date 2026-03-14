import { useState } from 'react';
import { RadarChart, PolarGrid, PolarAngleAxis, Radar, ResponsiveContainer } from 'recharts';
import { TaskDetail } from './TaskDetail';
import type { EvalResult } from '../types';

interface Props {
  result: EvalResult;
  onReset: () => void;
}

/**
 * Results dashboard with radar chart and category drill-down.
 *
 * Category labels are derived from the data (snake_case → Title Case),
 * so no hardcoded mapping is needed.
 *
 * CUSTOMIZE: Change the export filename prefix, score thresholds,
 * or add additional visualizations.
 */
export function ResultsView({ result, onReset }: Props) {
  const [expandedCat, setExpandedCat] = useState<string | null>(null);

  const formatLabel = (id: string) =>
    id.replace(/_/g, ' ').replace(/\b\w/g, c => c.toUpperCase());

  const radarData = result.category_results.map(cr => ({
    category: formatLabel(cr.category),
    score: Math.round(cr.score * 100),
  }));

  const exportJson = () => {
    const blob = new Blob([JSON.stringify(result, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    // CUSTOMIZE: Change the export filename prefix
    a.download = `eval-${result.model}-${Date.now()}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const scoreColor = (score: number) =>
    score >= 0.7 ? 'var(--success)' : score >= 0.4 ? 'var(--warning)' : 'var(--error)';

  return (
    <div style={{ maxWidth: 900, margin: '0 auto' }}>
      {/* Header */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', marginBottom: 48 }}>
        <div>
          <h2 style={{ fontSize: '1.5rem', fontWeight: 400 }}>{result.model}</h2>
          <p style={{
            fontSize: '2.5rem', fontWeight: 300, fontFamily: 'ui-monospace, monospace',
            color: scoreColor(result.overall_score),
          }}>
            {(result.overall_score * 100).toFixed(1)}%
          </p>
        </div>
        <div style={{ display: 'flex', gap: 16 }}>
          <button onClick={exportJson} style={{
            padding: '8px 20px', fontSize: '0.875rem',
            color: 'var(--text-secondary)', border: '1px solid var(--border)',
          }}>Export JSON</button>
          <button onClick={onReset} style={{
            padding: '8px 20px', fontSize: '0.875rem',
            color: 'var(--accent)', border: '1px solid var(--accent)',
          }}>New Eval</button>
        </div>
      </div>

      {/* Radar chart */}
      <div style={{ height: 350, marginBottom: 48 }}>
        <ResponsiveContainer>
          <RadarChart data={radarData}>
            <PolarGrid stroke="var(--border-light)" />
            <PolarAngleAxis dataKey="category" tick={{ fontSize: 11, fill: '#6B7280' }} />
            <Radar dataKey="score" fill="var(--accent)" fillOpacity={0.15} stroke="var(--accent)" strokeWidth={1.5} />
          </RadarChart>
        </ResponsiveContainer>
      </div>

      {/* Category cards */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(260px, 1fr))', gap: 24 }}>
        {result.category_results.map(cr => (
          <div key={cr.category}>
            <button
              onClick={() => setExpandedCat(expandedCat === cr.category ? null : cr.category)}
              style={{
                display: 'block', width: '100%', textAlign: 'left',
                padding: 24, background: 'var(--surface)',
              }}
            >
              <p style={{
                fontSize: '0.6875rem', textTransform: 'uppercase', letterSpacing: '0.1em',
                color: 'var(--text-secondary)', marginBottom: 8,
              }}>
                {formatLabel(cr.category)}
              </p>
              <p style={{
                fontSize: '1.5rem', fontWeight: 300, fontFamily: 'ui-monospace, monospace',
                color: scoreColor(cr.score),
              }}>
                {(cr.score * 100).toFixed(0)}%
              </p>
            </button>
          </div>
        ))}
      </div>

      {/* Expanded category detail */}
      {expandedCat && (
        <div style={{ marginTop: 48 }}>
          <h3 style={{ fontSize: '1rem', fontWeight: 400, marginBottom: 16 }}>
            {formatLabel(expandedCat)}
          </h3>
          {result.category_results
            .find(cr => cr.category === expandedCat)
            ?.task_results.map(tr => (
              <TaskDetail key={tr.task_index} result={tr} />
            ))}
        </div>
      )}
    </div>
  );
}
