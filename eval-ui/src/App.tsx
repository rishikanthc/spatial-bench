import { useState, useCallback, useEffect, useRef } from "react";
import { ModelSelector } from "./components/ModelSelector";
import { PromptDialog, DEFAULT_PROMPT } from "./components/PromptDialog";
import { SamplingConfig } from "./components/SamplingConfig";
import { EvalRunner } from "./components/EvalRunner";
import { ResultsView } from "./components/ResultsView";
import { useEvalWebSocket } from "./hooks/useWebSocket";
import type {
  AppScreen,
  SamplingParams,
  EvalResult,
  WSMessage,
  Category,
} from "./types";
import { DEFAULT_PARAMS } from "./types";

// ============================================================================
// Run Progress — tracks live evaluation state.
// You shouldn't need to change this unless you add new WebSocket message types.
// ============================================================================

interface RunProgress {
  currentCategory: string;
  currentTask: string;
  currentTaskIndex: number;
  totalTasks: number;
  completedTasks: number;
  streamOutput: string;
  tokensPerSec: number;
  latencyMs: number;
  tokensGenerated: number;
  categoryProgress: Record<string, { done: number; total: number; score?: number }>;
}

const INITIAL_PROGRESS: RunProgress = {
  currentCategory: "",
  currentTask: "",
  currentTaskIndex: 0,
  totalTasks: 0,
  completedTasks: 0,
  streamOutput: "",
  tokensPerSec: 0,
  latencyMs: 0,
  tokensGenerated: 0,
  categoryProgress: {},
};

// ============================================================================
// App — Three-screen evaluation flow: setup → running → results
//
// CUSTOMIZE:
//   - Change the app title in the setup screen
//   - Change the API endpoints if your backend uses different paths
//   - Add additional setup fields (e.g., dataset selection, prompt templates)
//   - Modify the category selection UI for your domain
// ============================================================================

function App() {
  const [screen, setScreen] = useState<AppScreen>("setup");
  const [model, setModel] = useState("");
  const [params, setParams] = useState<SamplingParams>(DEFAULT_PARAMS);
  const [selectedCategories, setSelectedCategories] = useState<string[]>([]);
  const [evalResult, setEvalResult] = useState<EvalResult | null>(null);
  const [progress, setProgress] = useState<RunProgress>(INITIAL_PROGRESS);
  const [categories, setCategories] = useState<Category[]>([]);
  const [categoriesLoading, setCategoriesLoading] = useState(true);
  const [error, setError] = useState("");
  const [prompt, setPrompt] = useState(DEFAULT_PROMPT);

  // Elapsed timer
  const [elapsed, setElapsed] = useState(0);
  const timerRef = useRef<ReturnType<typeof setInterval> | null>(null);

  // CUSTOMIZE: Change the categories endpoint if needed
  useEffect(() => {
    fetch("/api/categories")
      .then((r) => r.json())
      .then((data) => {
        const cats: Category[] = data.categories || [];
        setCategories(cats);
        setSelectedCategories(cats.filter((c) => c.id.includes("768x768")).map((c) => c.id));
      })
      .catch(() => setError("Failed to load categories"))
      .finally(() => setCategoriesLoading(false));
  }, []);

  // WebSocket message handler — routes events to state updates
  const onMessage = useCallback((msg: WSMessage) => {
    switch (msg.type) {
      case "task_start":
        setProgress((p) => ({
          ...p,
          currentCategory: msg.category,
          currentTask: msg.taskName,
          currentTaskIndex: msg.taskIndex,
          streamOutput: "",
        }));
        break;
      case "token":
        setProgress((p) => ({
          ...p,
          streamOutput: p.streamOutput + msg.text,
        }));
        break;
      case "stats":
        setProgress((p) => ({
          ...p,
          tokensPerSec: msg.tokensPerSec,
          latencyMs: msg.latencyMs,
          tokensGenerated: msg.tokensGenerated,
        }));
        break;
      case "task_complete":
        setProgress((p) => {
          const catProg = { ...p.categoryProgress };
          if (catProg[msg.category]) {
            catProg[msg.category] = {
              ...catProg[msg.category],
              done: catProg[msg.category].done + 1,
            };
          }
          return {
            ...p,
            completedTasks: p.completedTasks + 1,
            categoryProgress: catProg,
          };
        });
        break;
      case "category_complete":
        setProgress((p) => {
          const catProg = { ...p.categoryProgress };
          if (catProg[msg.category]) {
            catProg[msg.category] = {
              ...catProg[msg.category],
              score: msg.score,
            };
          }
          return { ...p, categoryProgress: catProg };
        });
        break;
      case "eval_complete":
        setEvalResult(msg.results);
        setScreen("results");
        break;
      case "error":
        setError(msg.message);
        setScreen("setup");
        break;
    }
  }, []);

  const { start, cancel } = useEvalWebSocket(onMessage);

  // Manage elapsed timer based on screen
  useEffect(() => {
    if (screen === "running") {
      setElapsed(0);
      timerRef.current = setInterval(() => {
        setElapsed((e) => e + 1);
      }, 1000);
    } else {
      if (timerRef.current) {
        clearInterval(timerRef.current);
        timerRef.current = null;
      }
    }
    return () => {
      if (timerRef.current) {
        clearInterval(timerRef.current);
        timerRef.current = null;
      }
    };
  }, [screen]);

  const handleStart = () => {
    if (!model || selectedCategories.length === 0) return;
    setError("");

    const catProg: Record<string, { done: number; total: number }> = {};
    let total = 0;
    for (const cat of categories) {
      if (selectedCategories.includes(cat.id)) {
        catProg[cat.id] = { done: 0, total: cat.task_count };
        total += cat.task_count;
      }
    }

    setProgress({ ...INITIAL_PROGRESS, totalTasks: total, categoryProgress: catProg });
    setEvalResult(null);
    setScreen("running");
    start(model, selectedCategories, params, prompt);
  };

  const handleCancel = () => {
    cancel();
    setScreen("setup");
  };

  const handleReset = () => {
    setEvalResult(null);
    setScreen("setup");
  };

  const toggleCategory = (id: string) => {
    setSelectedCategories((prev) =>
      prev.includes(id) ? prev.filter((c) => c !== id) : [...prev, id]
    );
  };

  // =========================================================================
  // Setup Screen
  // CUSTOMIZE: Change the title, add fields, modify the category grid layout
  // =========================================================================
  if (screen === "setup") {
    return (
      <div style={{ maxWidth: 640, margin: "0 auto", padding: "64px 24px" }}>
        {/* CUSTOMIZE: Change this title */}
        <h1 style={{
          fontSize: "1.75rem", fontWeight: 300,
          marginBottom: 48, letterSpacing: "-0.02em",
        }}>
          spatial-bench
        </h1>

        {error && (
          <p style={{ color: "var(--error)", marginBottom: 24, fontSize: "0.875rem" }}>
            {error}
          </p>
        )}

        <ModelSelector value={model} onChange={setModel} />
        <PromptDialog value={prompt} onChange={setPrompt} />

        {/* Category selection — grouped by parent category */}
        <div style={{ marginTop: 32 }}>
          <label style={{
            display: "block", fontSize: "0.75rem", textTransform: "uppercase",
            letterSpacing: "0.1em", color: "var(--text-secondary)", marginBottom: 12,
          }}>
            Categories
          </label>
          {categoriesLoading ? (
            <p style={{ color: "var(--text-secondary)", fontSize: "0.875rem" }}>
              Loading categories...
            </p>
          ) : (() => {
            const groups: Record<string, typeof categories> = {};
            for (const cat of categories) {
              const parent = cat.parent_category || "other";
              if (!groups[parent]) groups[parent] = [];
              groups[parent].push(cat);
            }
            const groupLabels: Record<string, string> = {
              localization: "Localization",
              grid_localization: "Grid Localization",
            };
            return (
              <div style={{ display: "flex", flexDirection: "column", gap: 24 }}>
                {Object.entries(groups).map(([parent, cats]) => {
                  const allIds = cats.map((c) => c.id);
                  const allSelected = allIds.every((id) => selectedCategories.includes(id));
                  const someSelected = allIds.some((id) => selectedCategories.includes(id));
                  const toggleGroup = () => {
                    if (allSelected) {
                      setSelectedCategories((prev) => prev.filter((id) => !allIds.includes(id)));
                    } else {
                      setSelectedCategories((prev) => [...new Set([...prev, ...allIds])]);
                    }
                  };
                  return (
                    <div key={parent}>
                      <label style={{
                        display: "flex", alignItems: "center", gap: 8,
                        marginBottom: 8, cursor: "pointer",
                        fontSize: "0.8125rem", fontWeight: 500,
                      }}>
                        <input
                          type="checkbox"
                          checked={allSelected}
                          ref={(el) => { if (el) el.indeterminate = someSelected && !allSelected; }}
                          onChange={toggleGroup}
                          style={{ accentColor: "var(--accent)" }}
                        />
                        {groupLabels[parent] || parent}
                        <span style={{ fontSize: "0.75rem", color: "var(--text-secondary)", fontWeight: 400 }}>
                          ({cats.reduce((s, c) => s + c.task_count, 0)} tasks)
                        </span>
                      </label>
                      <div style={{
                        display: "grid",
                        gridTemplateColumns: "repeat(auto-fill, minmax(200px, 1fr))",
                        gap: 6, paddingLeft: 24,
                      }}>
                        {cats.map((cat) => (
                          <label key={cat.id} style={{
                            display: "flex", alignItems: "center", gap: 8,
                            padding: "8px 12px",
                            background: selectedCategories.includes(cat.id) ? "var(--surface)" : "transparent",
                            border: "1px solid var(--border)", cursor: "pointer",
                            fontSize: "0.8125rem", transition: "background 0.15s ease",
                          }}>
                            <input
                              type="checkbox"
                              checked={selectedCategories.includes(cat.id)}
                              onChange={() => toggleCategory(cat.id)}
                              style={{ accentColor: "var(--accent)" }}
                            />
                            <span>{cat.name}</span>
                            <span style={{
                              marginLeft: "auto", fontSize: "0.6875rem", color: "var(--text-secondary)",
                            }}>
                              {cat.task_count}
                            </span>
                          </label>
                        ))}
                      </div>
                    </div>
                  );
                })}
              </div>
            );
          })()}
        </div>

        <SamplingConfig params={params} onChange={setParams} />

        {/* CUSTOMIZE: Change button label */}
        <button
          onClick={handleStart}
          disabled={!model || selectedCategories.length === 0}
          style={{
            marginTop: 40, width: "100%", padding: "14px 24px",
            fontSize: "1rem", fontWeight: 500, border: "none",
            background: !model || selectedCategories.length === 0 ? "var(--border)" : "var(--accent)",
            color: !model || selectedCategories.length === 0 ? "var(--text-secondary)" : "#fff",
            cursor: !model || selectedCategories.length === 0 ? "not-allowed" : "pointer",
            transition: "background 0.15s ease",
          }}
        >
          Run Eval
        </button>
      </div>
    );
  }

  // =========================================================================
  // Running Screen
  // =========================================================================
  if (screen === "running") {
    return (
      <div style={{ padding: "64px 24px" }}>
        <EvalRunner
          currentCategory={progress.currentCategory}
          currentTask={progress.currentTask}
          currentTaskIndex={progress.currentTaskIndex}
          totalTasks={progress.totalTasks}
          completedTasks={progress.completedTasks}
          streamOutput={progress.streamOutput}
          tokensPerSec={progress.tokensPerSec}
          latencyMs={progress.latencyMs}
          tokensGenerated={progress.tokensGenerated}
          elapsed={elapsed}
          categoryProgress={progress.categoryProgress}
          onCancel={handleCancel}
        />
      </div>
    );
  }

  // =========================================================================
  // Results Screen
  // =========================================================================
  if (screen === "results" && evalResult) {
    return (
      <div style={{ padding: "64px 24px" }}>
        <ResultsView result={evalResult} onReset={handleReset} />
      </div>
    );
  }

  return null;
}

export default App;
