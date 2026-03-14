import { useRef, useCallback } from "react";
import type { WSMessage, SamplingParams } from "../types";

/**
 * WebSocket hook for streaming evaluation results.
 *
 * Usage:
 *   const { start, cancel } = useEvalWebSocket(onMessage);
 *   start(modelId, categoryIds, samplingParams);
 *
 * CUSTOMIZE: Change the WebSocket endpoint or start message format
 * to match your backend protocol.
 */
export function useEvalWebSocket(onMessage: (msg: WSMessage) => void) {
  const wsRef = useRef<WebSocket | null>(null);

  const start = useCallback(
    (model: string, categories: string[], samplingParams: SamplingParams, prompt: string) => {
      const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
      const ws = new WebSocket(`${protocol}//${window.location.host}/ws/eval`);
      wsRef.current = ws;

      ws.onopen = () => {
        ws.send(JSON.stringify({ type: "start_eval", model, categories, samplingParams, prompt }));
      };
      ws.onmessage = (e) => {
        const msg: WSMessage = JSON.parse(e.data);
        onMessage(msg);
      };
      ws.onerror = () => onMessage({ type: "error", message: "WebSocket connection error" });
      ws.onclose = () => { wsRef.current = null; };
    },
    [onMessage]
  );

  const cancel = useCallback(() => {
    wsRef.current?.close();
    wsRef.current = null;
  }, []);

  return { start, cancel };
}
