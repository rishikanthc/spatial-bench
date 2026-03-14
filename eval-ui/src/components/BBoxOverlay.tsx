import { useRef, useEffect, useState } from 'react';

interface BBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

interface Props {
  imageSrc: string;
  predicted: BBox | null;
  groundTruth: BBox;
  displayWidth?: number;
}

export function BBoxOverlay({ imageSrc, predicted, groundTruth, displayWidth = 200 }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [invalidPred, setInvalidPred] = useState(false);
  const [imgLoaded, setImgLoaded] = useState(false);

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

      // Draw image
      ctx.drawImage(img, 0, 0, displayWidth, displayHeight);

      // Draw ground truth box (green)
      ctx.strokeStyle = '#22c55e';
      ctx.lineWidth = 2;
      ctx.setLineDash([]);
      ctx.strokeRect(
        groundTruth.x * scale,
        groundTruth.y * scale,
        groundTruth.width * scale,
        groundTruth.height * scale,
      );

      // Draw predicted box (red/orange) if valid
      if (predicted) {
        const imgW = img.naturalWidth;
        const imgH = img.naturalHeight;
        const outOfBounds =
          predicted.x < 0 || predicted.y < 0 ||
          predicted.x + predicted.width > imgW * 1.5 ||
          predicted.y + predicted.height > imgH * 1.5 ||
          predicted.width <= 0 || predicted.height <= 0 ||
          predicted.x >= imgW || predicted.y >= imgH;

        if (outOfBounds) {
          setInvalidPred(true);
        } else {
          setInvalidPred(false);
          ctx.strokeStyle = '#3b82f6';
          ctx.lineWidth = 2;
          ctx.setLineDash([4, 4]);
          ctx.strokeRect(
            predicted.x * scale,
            predicted.y * scale,
            predicted.width * scale,
            predicted.height * scale,
          );
        }
      }
    };
    img.src = imageSrc;
  }, [imageSrc, predicted, groundTruth, displayWidth]);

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
        <span style={{ color: '#22c55e' }}>{'\u2501'} ground truth</span>
        <span style={{ color: '#3b82f6' }}>{'\u2504'} predicted</span>
      </div>
      {invalidPred && (
        <p style={{ fontSize: '0.6875rem', color: 'var(--error)', marginTop: 2 }}>
          Predicted box outside image bounds
        </p>
      )}
    </div>
  );
}
