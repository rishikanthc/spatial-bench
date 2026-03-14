import { useState } from 'react';
import type { TaskResult } from '../types';

interface Props {
  result: TaskResult;
}

/**
 * Detailed breakdown of a single task result.
 *
 * Automatically detects code generation tasks (by checking for
 * `extracted_code` in score details) and shows a specialized layout
 * with generated code, test assertions, and execution output.
 *
 * For all other tasks, shows response vs expected side-by-side
 * with pretty-printed JSON when possible.
 *
 * CUSTOMIZE: Add detection for other special task types by checking
 * the `details` object for type-specific keys.
 */
export function TaskDetail({ result }: Props) {
  const [showPrompt, setShowPrompt] = useState(false);
  const scoreColor = result.score.score >= 0.8 ? 'var(--success)'
    : result.score.score >= 0.5 ? 'var(--warning)'
    : 'var(--error)';

  const details = result.score.details || {};
  const isCodeGen = 'extracted_code' in details || 'test_code' in details;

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

      {isCodeGen ? (
        <div style={{ marginTop: 8 }}>
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 16 }}>
            <div>
              <p style={labelStyle}>Generated Code</p>
              <pre style={codeBlockStyle}>
                {details.extracted_code as string || result.response}
              </pre>
            </div>
            <div>
              <p style={labelStyle}>Test Assertions</p>
              <pre style={codeBlockStyle}>
                {details.test_code as string || result.expected}
              </pre>
            </div>
          </div>
          {(details.stdout as string || details.stderr as string) && (
            <div style={{ marginTop: 12 }}>
              <p style={labelStyle}>Execution Output</p>
              <pre style={{
                ...codeBlockStyle,
                background: result.score.score >= 0.8 ? '#F0FDF4' : '#FEF2F2',
              }}>
                {details.stdout as string || ''}{details.stderr ? `\n${details.stderr}` : ''}
                {details.returncode !== undefined && `\nexit code: ${details.returncode}`}
              </pre>
            </div>
          )}
        </div>
      ) : (
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 16, marginTop: 8 }}>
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
      )}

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
