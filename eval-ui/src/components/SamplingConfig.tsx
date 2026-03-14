import { useState } from 'react';
import type { SamplingParams } from '../types';

interface Props {
  params: SamplingParams;
  onChange: (params: SamplingParams) => void;
}

// CUSTOMIZE: Add or remove parameters to match your backend's sampling config.
const PARAM_LABELS: Record<keyof SamplingParams, { label: string; step: number; min: number; max: number }> = {
  temperature:    { label: 'Temperature',    step: 0.05, min: 0,   max: 2 },
  top_p:          { label: 'Top P',          step: 0.05, min: 0,   max: 1 },
  top_k:          { label: 'Top K',          step: 1,    min: 0,   max: 100 },
  min_p:          { label: 'Min P',          step: 0.01, min: 0,   max: 1 },
  repeat_penalty: { label: 'Repeat Penalty', step: 0.05, min: 1,   max: 2 },
  n_predict:      { label: 'Max Tokens',     step: 64,   min: 64,  max: 4096 },
  seed:           { label: 'Seed',           step: 1,    min: -1,  max: 99999 },
};

/**
 * Collapsible panel for adjusting LLM sampling parameters.
 * Renders a labeled number input for each parameter defined in PARAM_LABELS.
 */
export function SamplingConfig({ params, onChange }: Props) {
  const [open, setOpen] = useState(false);

  const update = (key: keyof SamplingParams, val: number) => {
    onChange({ ...params, [key]: val });
  };

  return (
    <div style={{ marginTop: 32 }}>
      <button
        onClick={() => setOpen(!open)}
        style={{
          fontSize: '0.75rem',
          textTransform: 'uppercase',
          letterSpacing: '0.1em',
          color: 'var(--text-secondary)',
        }}
      >
        {open ? '\u25BC' : '\u25B6'} Sampling Parameters
      </button>
      {open && (
        <div style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fill, minmax(200px, 1fr))',
          gap: 16,
          marginTop: 16,
        }}>
          {(Object.keys(PARAM_LABELS) as (keyof SamplingParams)[]).map(key => {
            const cfg = PARAM_LABELS[key];
            return (
              <label key={key} style={{ display: 'block' }}>
                <span style={{
                  display: 'block', fontSize: '0.75rem',
                  color: 'var(--text-secondary)', marginBottom: 4,
                }}>
                  {cfg.label}
                </span>
                <input
                  type="number"
                  value={params[key]}
                  onChange={e => update(key, parseFloat(e.target.value))}
                  step={cfg.step}
                  min={cfg.min}
                  max={cfg.max}
                  style={{
                    width: '100%', padding: '8px 10px',
                    fontSize: '0.875rem', border: '1px solid var(--border)',
                    background: 'var(--surface)',
                    fontFamily: 'ui-monospace, monospace',
                  }}
                />
              </label>
            );
          })}
        </div>
      )}
    </div>
  );
}
