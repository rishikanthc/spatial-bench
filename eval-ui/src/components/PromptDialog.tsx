import { useState, useRef, useEffect } from 'react';

interface Props {
  value: string;
  onChange: (prompt: string) => void;
}

const DEFAULT_PROMPT = `You are a vision system that detects simple geometric shapes in images.

Your task is to locate the target shape in the image and return a bounding box.

Definition of Bounding Box
The bounding box should tightly enclose the visible pixels of the shape.

Use the following coordinate system:

\u2022 The origin (0,0) is the TOP-LEFT corner of the image
\u2022 x increases to the right
\u2022 y increases downward
\u2022 width and height are measured in pixels

Bounding Box Format

Return ONLY valid JSON with the following fields:

{
  "x": <integer>,
  "y": <integer>,
  "width": <integer>,
  "height": <integer>
}

Where:

x = horizontal coordinate of the top-left corner of the box
y = vertical coordinate of the top-left corner of the box
width = width of the box in pixels
height = height of the box in pixels

Requirements

\u2022 The bounding box must tightly contain the shape
\u2022 Do NOT include extra padding
\u2022 Do NOT include explanation text
\u2022 Do NOT output anything except JSON
\u2022 Coordinates must be integers

If the shape cannot be confidently detected, return:

{
  "x": -1,
  "y": -1,
  "width": -1,
  "height": -1
}`;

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
