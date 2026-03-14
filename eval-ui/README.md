# Eval App Template

A reusable React/TypeScript frontend template for building LLM evaluation apps. Features a three-screen flow (setup, running, results), real-time WebSocket streaming, radar chart visualization, and a clean minimalist design.

Extracted from [quik-eval](https://github.com/zade/quik-eval).

## Quick Start

```bash
cp -r app-template my-eval-app
cd my-eval-app
npm install
npm run dev
```

The dev server starts at `http://localhost:5173` and proxies `/api` and `/ws` to `http://localhost:8000`.

## Architecture

```
setup → running → results
  │         │         │
  │    WebSocket    Radar chart
  │    streaming    + drill-down
  │         │         │
  └─────────┴─────────┘
       All state in App.tsx
```

### Screens

**Setup** — Model selector, category checkboxes, sampling parameters, start button.

**Running** — Progress bar, category checkmarks, live stats (tok/s, latency), streaming output, cancel button. Nothing renders below the output area to prevent layout jumping.

**Results** — Overall score, radar chart across categories, clickable category cards that expand to show individual task results with response vs expected comparison.

## File Structure

```
src/
├── App.tsx                  # Screen state machine + event routing
├── types.ts                 # All TypeScript interfaces
├── main.tsx                 # React entry point
├── styles/global.css        # Design tokens (CSS custom properties)
├── hooks/
│   └── useWebSocket.ts      # WebSocket client hook
└── components/
    ├── ModelSelector.tsx     # Model dropdown (fetches /api/models)
    ├── SamplingConfig.tsx    # Collapsible parameter editor
    ├── LiveStats.tsx         # Real-time inference metrics
    ├── EvalRunner.tsx        # Live progress + streaming output
    ├── ResultsView.tsx       # Radar chart + category grid
    └── TaskDetail.tsx        # Individual task drill-down
```

## Backend API Contract

The template expects these endpoints:

### REST

| Method | Path | Response |
|--------|------|----------|
| GET | `/api/models` | `{"models": [{"id": "model-name", "object": "model"}]}` |
| GET | `/api/categories` | `{"categories": [{"id": "cat_id", "name": "Cat Name", "description": "...", "task_count": 10}]}` |

### WebSocket

**Endpoint:** `/ws/eval`

**Client sends:**
```json
{"type": "start_eval", "model": "model-id", "categories": ["cat1", "cat2"], "samplingParams": {...}}
```

**Server streams (in order):**
```
→ {"type": "task_start", "category": "cat_id", "taskIndex": 0, "taskName": "task_name"}
→ {"type": "token", "text": "partial output..."}           (repeated per token)
→ {"type": "stats", "tokensPerSec": 42.1, "latencyMs": 500, "tokensGenerated": 21}
→ {"type": "task_complete", "category": "cat_id", "taskIndex": 0, "score": 1.0, "response": "...", "expected": "...", "details": {...}}
→ {"type": "category_complete", "category": "cat_id", "score": 0.85}
→ {"type": "eval_complete", "overallScore": 0.82, "results": {<EvalResult>}}
```

**Error:**
```json
{"type": "error", "message": "description"}
```

## Customization Guide

All customization points are marked with `// CUSTOMIZE:` comments in the source.

### 1. App Title & Branding

Edit `App.tsx` line with `eval-app` and `index.html` title. Adjust design tokens in `styles/global.css`.

### 2. Sampling Parameters

Edit `PARAM_LABELS` in `SamplingConfig.tsx` and `SamplingParams` + `DEFAULT_PARAMS` in `types.ts`.

### 3. Categories

Categories are fetched dynamically from `/api/categories`. Labels are auto-generated from IDs (snake_case → Title Case). No hardcoded mapping needed.

### 4. Task Detail Display

`TaskDetail.tsx` auto-detects code generation tasks by checking for `extracted_code` in `score.details`. To add custom display for other task types:

```tsx
// In TaskDetail.tsx, add detection:
const isMyCustomType = 'my_key' in details;

// Then add a conditional branch in the render:
{isMyCustomType ? (
  <MyCustomDisplay details={details} />
) : isCodeGen ? (
  // existing code gen layout...
```

### 5. WebSocket Protocol

Edit `hooks/useWebSocket.ts` to change the endpoint path or start message format. Edit the `WSMessage` union type in `types.ts` to add/remove message types. Update the `onMessage` handler in `App.tsx` to process new message types.

### 6. Export Format

Edit `ResultsView.tsx` to change the export filename prefix or add additional export formats.

## Design Tokens

Defined in `styles/global.css`:

| Token | Default | Purpose |
|-------|---------|---------|
| `--bg` | `#FAFAF9` | Page background |
| `--text` | `#1A1A1A` | Primary text |
| `--text-secondary` | `#6B7280` | Metadata, labels |
| `--accent` | `#2563EB` | Primary actions, charts |
| `--success` | `#16A34A` | High scores (>=80%) |
| `--warning` | `#D97706` | Medium scores (>=50%) |
| `--error` | `#DC2626` | Low scores, cancel |
| `--surface` | `#FFFFFF` | Cards, input backgrounds |
| `--border` | `#E5E5E5` | Input borders |
| `--border-light` | `#F0F0EF` | Subtle dividers |

## Dependencies

- **react** / **react-dom** — UI framework
- **recharts** — Radar chart visualization
- **vite** — Build tool + dev server
- **typescript** — Type checking
