import { useRef, useEffect, useState } from 'react';

interface Props {
  imageSrc: string;
  gridSize: number;
  predictedRow: number | null;
  predictedCol: number | null;
  gtRow: number;
  gtCol: number;
  displayWidth?: number;
}

export function GridOverlay({ imageSrc, gridSize, predictedRow, predictedCol, gtRow, gtCol, displayWidth = 200 }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [imgLoaded, setImgLoaded] = useState(false);
  const [invalidPred, setInvalidPred] = useState(false);

  useEffect(() => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => {
      setImgLoaded(true);
      const canvas = canvasRef.current;
      if (!canvas) return;

      const scale = displayWidth / img.naturalWidth;
      const displayHeight = img.naturalHeight * scale;
      canvas.width = displayWidth;
      canvas.height = displayHeight;

      const ctx = canvas.getContext('2d');
      if (!ctx) return;

      // Draw image (already has the blue cell and grid lines)
      ctx.drawImage(img, 0, 0, displayWidth, displayHeight);

      // Calculate cell positions (matching the generator's 5% margin)
      const margin = Math.round(Math.min(displayWidth, displayHeight) * 0.05);
      const gridW = displayWidth - 2 * margin;
      const gridH = displayHeight - 2 * margin;
      const cellW = gridW / gridSize;
      const cellH = gridH / gridSize;

      // Draw predicted cell outline (red) if valid
      if (predictedRow !== null && predictedCol !== null) {
        if (predictedRow < 0 || predictedRow >= gridSize || predictedCol < 0 || predictedCol >= gridSize) {
          setInvalidPred(true);
        } else {
          setInvalidPred(false);
          // Only draw if it's not the same as ground truth (to avoid overlap confusion)
          const px = margin + predictedCol * cellW;
          const py = margin + predictedRow * cellH;
          ctx.strokeStyle = '#ef4444';
          ctx.lineWidth = 3;
          ctx.setLineDash([]);
          ctx.strokeRect(px + 2, py + 2, cellW - 4, cellH - 4);
        }
      }
    };
    img.src = imageSrc;
  }, [imageSrc, gridSize, predictedRow, predictedCol, gtRow, gtCol, displayWidth]);

  return (
    <div>
      <canvas
        ref={canvasRef}
        style={{
          border: '1px solid var(--border)',
          display: imgLoaded ? 'block' : 'none',
        }}
      />
      {!imgLoaded && (
        <div style={{ width: displayWidth, height: displayWidth, background: 'var(--surface)', border: '1px solid var(--border)' }} />
      )}
      <div style={{ display: 'flex', gap: 12, marginTop: 4, fontSize: '0.6875rem' }}>
        <span style={{ color: '#4A90D9' }}>{'\u2588'} ground truth</span>
        <span style={{ color: '#ef4444' }}>{'\u25A1'} predicted</span>
      </div>
      {invalidPred && (
        <p style={{ fontSize: '0.6875rem', color: 'var(--error)', marginTop: 2 }}>
          Predicted cell outside grid bounds
        </p>
      )}
    </div>
  );
}
