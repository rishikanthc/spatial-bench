import { useState, useRef, useEffect } from 'react';

interface Props {
  value: string;
  onChange: (prompt: string) => void;
}

const DEFAULT_PROMPT = "Locate the shape in this image and return its bounding box as JSON with keys x, y, width, height in pixel coordinates.";

export { DEFAULT_PROMPT };

export function PromptDialog({ value, onChange }: Props) {
  const [open, setOpen] = useState(false);
  const [draft, setDraft] = useState(value);
  const dialogRef = useRef<HTMLDialogElement>(null);

  useEffect(() => {
    if (open) {
      setDraft(value);
      dialogRef.current?.showModal();
    } else {
      dialogRef.current?.close();
    }
  }, [open, value]);

  const handleSave = () => {
    onChange(draft);
    setOpen(false);
  };

  const handleReset = () => {
    setDraft(DEFAULT_PROMPT);
  };

  const truncated = value.length > 80 ? value.slice(0, 80) + '...' : value;

  return (
    <div style={{ marginTop: 24 }}>
      <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
        <label style={{
          fontSize: '0.75rem', textTransform: 'uppercase',
          letterSpacing: '0.1em', color: 'var(--text-secondary)',
        }}>
          Prompt
        </label>
        <button
          onClick={() => setOpen(true)}
          style={{
            fontSize: '0.75rem', color: 'var(--accent)',
            padding: '4px 12px', border: '1px solid var(--accent)',
          }}
        >
          Edit
        </button>
      </div>
      <p style={{
        fontSize: '0.8125rem', color: 'var(--text-secondary)',
        marginTop: 6, fontStyle: 'italic',
      }}>
        {truncated}
      </p>

      <dialog
        ref={dialogRef}
        onClose={() => setOpen(false)}
        style={{
          maxWidth: 560, width: '90%', padding: 32,
          border: '1px solid var(--border)',
          background: 'var(--bg)', color: 'var(--text)',
        }}
      >
        <h3 style={{ fontSize: '1rem', fontWeight: 400, marginBottom: 16 }}>
          Edit Prompt
        </h3>
        <textarea
          value={draft}
          onChange={e => setDraft(e.target.value)}
          rows={6}
          style={{
            width: '100%', padding: 12, fontSize: '0.875rem',
            border: '1px solid var(--border)', background: 'var(--surface)',
            color: 'var(--text)', fontFamily: 'inherit', resize: 'vertical',
          }}
        />
        <div style={{ display: 'flex', justifyContent: 'space-between', marginTop: 16 }}>
          <button
            onClick={handleReset}
            style={{ fontSize: '0.8125rem', color: 'var(--text-secondary)' }}
          >
            Reset to default
          </button>
          <div style={{ display: 'flex', gap: 12 }}>
            <button
              onClick={() => setOpen(false)}
              style={{
                padding: '8px 20px', fontSize: '0.875rem',
                color: 'var(--text-secondary)', border: '1px solid var(--border)',
              }}
            >
              Cancel
            </button>
            <button
              onClick={handleSave}
              style={{
                padding: '8px 20px', fontSize: '0.875rem',
                color: '#fff', background: 'var(--accent)', border: 'none',
              }}
            >
              Save
            </button>
          </div>
        </div>
      </dialog>
    </div>
  );
}
