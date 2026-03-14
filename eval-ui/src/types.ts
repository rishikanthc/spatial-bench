// ============================================================================
// CUSTOMIZE: Adjust these types to match your evaluation domain.
// The structure is generic — categories contain tasks, tasks produce scores.
// ============================================================================

// --- Sampling / Model Config ---

export interface SamplingParams {
  temperature: number;
  top_p: number;
  top_k: number;
  min_p: number;
  repeat_penalty: number;
  n_predict: number;
  seed: number;
}

export const DEFAULT_PARAMS: SamplingParams = {
  temperature: 0.1,
  top_p: 0.9,
  top_k: 40,
  min_p: 0.05,
  repeat_penalty: 1.1,
  n_predict: 512,
  seed: 42,
};

// --- API Responses ---

export interface Model {
  id: string;
  object: string;
}

export interface Category {
  id: string;
  name: string;
  description: string;
  task_count: number;
  parent_category?: string;
  task_type?: string;
}

// --- Evaluation Results ---

export interface TaskScore {
  score: number; // 0.0 to 1.0
  details: Record<string, unknown>; // scorer-specific metadata
}

export interface TaskResult {
  category: string;
  task_index: number;
  task_name: string;
  prompt: string;
  response: string;
  expected: string;
  score: TaskScore;
  tokens_per_sec: number;
  latency_ms: number;
  tokens_generated: number;
}

export interface CategoryResult {
  category: string;
  score: number;
  task_results: TaskResult[];
}

export interface EvalResult {
  model: string;
  overall_score: number;
  category_results: CategoryResult[];
  sampling_params: SamplingParams;
}

// --- WebSocket Messages ---
// CUSTOMIZE: Add or remove message types to match your backend protocol.

export type WSMessage =
  | { type: "task_start"; category: string; taskIndex: number; taskName: string }
  | { type: "token"; text: string }
  | { type: "stats"; tokensPerSec: number; latencyMs: number; tokensGenerated: number }
  | { type: "task_complete"; category: string; taskIndex: number; score: number; response: string; expected: string; details: Record<string, unknown> }
  | { type: "category_complete"; category: string; score: number }
  | { type: "eval_complete"; overallScore: number; results: EvalResult }
  | { type: "error"; message: string };

// --- App State ---

export type AppScreen = "setup" | "running" | "results";
