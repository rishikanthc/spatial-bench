interface Props {
  tokensPerSec: number;
  latencyMs: number;
  tokensGenerated: number;
  elapsed: number; // seconds
}

/**
 * Real-time metrics bar showing inference performance.
 * Fully generic — works with any streaming LLM inference UI.
 */
export function LiveStats({ tokensPerSec, latencyMs, tokensGenerated, elapsed }: Props) {
  const fmt = (n: number) => n.toFixed(1);
  const fmtTime = (s: number) => {
    if (s >= 60) return `${Math.floor(s / 60)}m ${s % 60}s`;
    return `${s}s`;
  };

  return (
    <div style={{
      display: 'flex',
      gap: 24,
      fontSize: '0.8125rem',
      fontFamily: 'ui-monospace, monospace',
      color: 'var(--text-secondary)',
    }}>
      <span>{fmt(tokensPerSec)} tok/s</span>
      <span>{fmt(latencyMs)} ms</span>
      <span>{tokensGenerated} tokens</span>
      <span>{fmtTime(elapsed)}</span>
    </div>
  );
}
