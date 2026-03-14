import { useState } from 'react';
import type { TaskResult } from '../types';
import { BBoxOverlay } from './BBoxOverlay';
import { GridOverlay } from './GridOverlay';

interface Props {
  result: TaskResult;
}

export function TaskDetail({ result }: Props) {
  const [showPrompt, setShowPrompt] = useState(false);
  const scoreColor = result.score.score >= 0.8 ? 'var(--success)'
    : result.score.score >= 0.5 ? 'var(--warning)'
    : 'var(--error)';

  const details = (result.score.details || {}) as Record<string, string | number>;
  const taskType = details.task_type as string || 'localization';

  const labelStyle: React.CSSProperties = {
    fontSize: '0.6875rem', textTransform: 'uppercase', letterSpacing: '0.1em',
    color: 'var(--text-secondary)', marginBottom: 4,
  };
  const codeBlockStyle: React.CSSProperties = {
    padding: 12, background: 'var(--surface)', fontSize: '0.8125rem',
    fontFamily: 'ui-monospace, monospace', lineHeight: 1.5,
    whiteSpace: 'pre-wrap', wordBreak: 'break-word', maxHeight: 200, overflow: 'auto',
  };

  const formatResponse = (r: TaskResult) => {
    try { return JSON.stringify(JSON.parse(r.response), null, 2); } catch { return r.response; }
  };
  const formatExpected = (r: TaskResult) => {
    try { return JSON.stringify(JSON.parse(r.expected), null, 2); } catch { return r.expected; }
  };

  const renderOverlay = () => {
    if (!details.image_path) return null;

    if (taskType === 'grid_localization') {
      const gridSize = details.grid_size as number;
      let predRow: number | null = null;
      let predCol: number | null = null;
      try {
        const parsed = JSON.parse(result.response);
        if (parsed && typeof parsed.row === 'number') {
          predRow = parsed.row;
          predCol = parsed.col;
        }
      } catch { /* ignore */ }

      let gtRow = 0, gtCol = 0;
      try {
        const gt = JSON.parse(result.expected);
        gtRow = gt.row;
        gtCol = gt.col;
      } catch { /* ignore */ }

      return (
        <div>
          <p style={labelStyle}>Overlay</p>
          <GridOverlay
            imageSrc={details.image_path as string}
            gridSize={gridSize}
            predictedRow={predRow}
            predictedCol={predCol}
            gtRow={gtRow}
            gtCol={gtCol}
            displayWidth={200}
          />
        </div>
      );
    }

    // Localization (bbox)
    let predBox: { x: number; y: number; width: number; height: number } | null = null;
    try {
      const parsed = JSON.parse(result.response);
      if (parsed && typeof parsed.x === 'number') predBox = parsed;
    } catch { /* ignore */ }

    let gtBox = { x: 0, y: 0, width: 0, height: 0 };
    try {
      gtBox = JSON.parse(result.expected);
    } catch { /* ignore */ }

    return (
      <div>
        <p style={labelStyle}>Overlay</p>
        <BBoxOverlay
          imageSrc={details.image_path as string}
          predicted={predBox}
          groundTruth={gtBox}
          displayWidth={200}
        />
      </div>
    );
  };

  const renderMetrics = () => {
    if (taskType === 'grid_localization') {
      return (
        <div style={{
          display: 'flex', gap: 24, marginTop: 8,
          fontSize: '0.75rem', fontFamily: 'ui-monospace, monospace', color: 'var(--text-secondary)',
        }}>
          <span style={{ color: details.exact_match === 1 ? 'var(--success)' : 'var(--error)' }}>
            {details.exact_match === 1 ? 'exact match' : 'wrong cell'}
          </span>
          {details.manhattan_distance !== undefined && Number(details.manhattan_distance) >= 0 && (
            <span>manhattan: {details.manhattan_distance as number}</span>
          )}
          {details.chebyshev_distance !== undefined && Number(details.chebyshev_distance) >= 0 && (
            <span>chebyshev: {details.chebyshev_distance as number}</span>
          )}
        </div>
      );
    }

    if (details.iou !== undefined) {
      return (
        <div style={{
          display: 'flex', gap: 24, marginTop: 8,
          fontSize: '0.75rem', fontFamily: 'ui-monospace, monospace', color: 'var(--text-secondary)',
        }}>
          <span>IoU: {(details.iou as number).toFixed(3)}</span>
          {details.error_x !== undefined && <span>err_x: {details.error_x as number}px</span>}
          {details.error_y !== undefined && <span>err_y: {details.error_y as number}px</span>}
          {details.error_width !== undefined && <span>err_w: {details.error_width as number}px</span>}
          {details.error_height !== undefined && <span>err_h: {details.error_height as number}px</span>}
        </div>
      );
    }

    return null;
  };

  return (
    <div style={{ padding: '16px 0', borderTop: '1px solid var(--border-light)' }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', marginBottom: 8 }}>
        <span style={{ fontSize: '0.875rem' }}>{result.task_name}</span>
        <span style={{ fontFamily: 'ui-monospace, monospace', fontSize: '0.875rem', color: scoreColor, fontWeight: 600 }}>
          {(result.score.score * 100).toFixed(0)}%
        </span>
      </div>

      <button
        onClick={() => setShowPrompt(!showPrompt)}
        style={{ fontSize: '0.75rem', color: 'var(--text-secondary)', marginBottom: 8 }}
      >
        {showPrompt ? '\u25BC Hide prompt' : '\u25B6 Show prompt'}
      </button>

      {showPrompt && (
        <pre style={{
          ...codeBlockStyle, background: 'var(--border-light)', marginBottom: 12,
        }}>
          {result.prompt}
        </pre>
      )}

      {/* Overlay + Response + Expected */}
      <div style={{ display: 'grid', gridTemplateColumns: details.image_path ? '220px 1fr 1fr' : '1fr 1fr', gap: 16, marginTop: 8 }}>
        {renderOverlay()}
        <div>
          <p style={labelStyle}>Response</p>
          <pre style={codeBlockStyle}>
            {formatResponse(result)}
          </pre>
        </div>
        <div>
          <p style={labelStyle}>Expected</p>
          <pre style={codeBlockStyle}>
            {formatExpected(result)}
          </pre>
        </div>
      </div>

      {renderMetrics()}

      <div style={{
        display: 'flex', gap: 24, marginTop: 8,
        fontSize: '0.75rem', fontFamily: 'ui-monospace, monospace', color: 'var(--text-secondary)',
      }}>
        <span>{result.tokens_per_sec.toFixed(1)} tok/s</span>
        <span>{result.latency_ms.toFixed(0)} ms</span>
        <span>{result.tokens_generated} tokens</span>
      </div>
    </div>
  );
}
