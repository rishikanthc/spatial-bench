import { useState, useEffect } from 'react';
import type { Model } from '../types';

interface Props {
  value: string;
  onChange: (modelId: string) => void;
}

/**
 * Dropdown to select a model from the backend.
 * Fetches from GET /api/models on mount, auto-selects the first model.
 *
 * CUSTOMIZE: Change the API endpoint or response shape if needed.
 */
export function ModelSelector({ value, onChange }: Props) {
  const [models, setModels] = useState<Model[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  useEffect(() => {
    fetch('/api/models')
      .then(r => r.json())
      .then(data => {
        setModels(data.models || []);
        if (data.models?.length && !value) {
          onChange(data.models[0].id);
        }
      })
      .catch(_e => setError('Failed to load models'))
      .finally(() => setLoading(false));
  }, []);

  if (loading) return <p style={{ color: 'var(--text-secondary)' }}>Loading models...</p>;
  if (error) return <p style={{ color: 'var(--error)' }}>{error}</p>;

  return (
    <div>
      <label style={{
        display: 'block',
        fontSize: '0.75rem',
        textTransform: 'uppercase',
        letterSpacing: '0.1em',
        color: 'var(--text-secondary)',
        marginBottom: 8,
      }}>
        Model
      </label>
      <select
        value={value}
        onChange={e => onChange(e.target.value)}
        style={{
          width: '100%',
          padding: '10px 14px',
          fontSize: '0.9375rem',
          border: '1px solid var(--border)',
          background: 'var(--surface)',
          color: 'var(--text)',
          appearance: 'auto',
        }}
      >
        {models.map(m => (
          <option key={m.id} value={m.id}>{m.id}</option>
        ))}
      </select>
    </div>
  );
}
