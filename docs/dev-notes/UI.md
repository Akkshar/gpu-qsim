# Web UI: phase field

This is the plan and the rules for the web page (UI v5, from #103). Antigravity builds the UI; Claude Code adds the engine hooks it needs. Read it together with [WEB.md](WEB.md) (engine decisions and the timing method) and `web/src/engine/api.js` (the contract).

The page stays plain HTML, CSS and ES modules with `// @ts-check` and JSDoc: no framework, build step, bundler, runtime dependency or CDN. Charts are hand-drawn SVG or canvas.

**Contents:** [UI v5: phase field](#ui-v5-phase-field) · [Module map](#module-map) · [Data flow](#data-flow) · [Timing](#timing) · [Results by size](#results-by-size) · [Speed section](#speed-section) · [Fusion](#fusion) · [States](#states) · [Engine hooks](#engine-hooks) · [Old links](#old-links)

## UI v5: phase field

One page, drawn around a real quantum state: 17 qubits as a cube of 131,072 points, with the circuit that made it and the interference between its amplitudes behind it. The prototype is [`web/assets/mockup/v5/`](../../web/assets/mockup/v5/index.html). It is a reference: where a ticket or this section differs from it, they win.

The page is `web/index.html`, styled by `web/style.css`.

### Page outline

| Section | Ground | What it holds | Ticket |
|---|---|---|---|
| `#top` | dark | The state, five gate buttons, a readout and the colour legend | #107 |
| `#how` | dark | "Each qubit doubles it" and "A gate swaps partners" | #108 |
| `#run` | pale | The simulator: circuit, settings, timing and results | #109 |
| `#speed` | pale | CUDA medians, the reader's own GPU beside them, fusion, and the compare suite | #110 |

### Visual rules

- **A bright colour always means phase.** Phase 0 is `#FFB52E`, π/2 is `#FF4F64`, π is `#4C7DFF` and 3π/2 is `#1FD6A4`, blended in between. Buttons, links, states and charts don't use them. Two exceptions: the focus ring on the dark ground is `#FFB52E`, and the brand mark and the closing rule show the whole phase circle.
- **Grounds and text:**

  | Role | Dark half | Pale half |
  |---|---|---|
  | Ground | `#06161C` | `#DCE7E3` |
  | Raised surface | `#0E2830` | `#C6D5D0` |
  | Text | `#E6EEE9` (15.6:1) | `#06161C` (14.6:1) |
  | Quiet text | `#9CB4B4` (8.4:1) | `#3A5058` (6.7:1) |
  | Control border | `#5D828B` (4.4:1) | `#06161C` |
  | Focus ring | `#FFB52E` (10.4:1) | `#06161C` |

  The prototype's button border, `#2B4A53`, is only 1.9:1 on the dark ground. Use it for decoration at most. On the pale ground the phase colours are between 1.4:1 and 2.9:1, so nothing there may depend on them.
- **Light and dark mode** look the same. The page itself goes from dark to pale.
- **Type:** `Anybody` for headlines (weight 800, width 108 to 118), `Instrument Sans` for text, `Martian Mono` for numbers, readouts and QASM, with `font-variant-numeric: tabular-nums`. All three are variable fonts, self-hosted in `web/assets/fonts/`. Set the width with `font-stretch` or the `wdth` axis.
- **Shape:** corner radius at most 8 px. No shadows except on popovers.
- **Top bar:** it never lies over text without a ground of its own. In the prototype it is see-through on the pale half, and headings scroll into the brand.
- **Every moving or decorative thing shows something true about the state on screen.** If it can't be traced to an amplitude, a gate, a qubit or what the reader just did, it goes.
- **Motion:** native scrolling only. With `prefers-reduced-motion: reduce`, nothing moves, and each chapter is a still picture with the same facts.
- **Reading comes first:** the background dims behind text and controls, and stays away from forms and charts.
- **Speed:** 10 ms of GPU time per frame at 2560×1600 on integrated graphics, for everything drawn on the canvas. Nothing is drawn during a timed repetition.
- **Now allowed:** a hero, motion that shows the state or answers the reader, and soft light in the phase colours.
- **Avoid list:** glass, feature cards, pill buttons, emoji, count-up numbers, fade-ins on scroll, shimmer skeletons, stock quantum imagery (atoms, orbits, Schrödinger's cat), fake social proof, hype words, and taking over the scroll. Every UI PR is checked against it.
- **Other people's work:** ideas are fine, code is not. React Bits, for one, doesn't allow its components to be redistributed or ported. Nothing in this repo is copied from a component library.
- **Copy** says what was measured, on what hardware, and how many times. A sentence about growth has to be true for the numbers plotted beside it.

**Every UI PR:** works at 1366×768 and 1920×1080, on WebGPU and on `?cpu`; no console errors or CSP violations, and the page tests pass; before and after screenshots in the PR; limits come from `engine.info`; nothing from the avoid list; keyboard-operable, with visible focus and an aria-live run status.

## Module map

`web/src/field/` draws what it is given and never calls the engine. The page runs circuits through `web/src/engine/api.js` and passes on `RunResult.amplitudes` and the gate list.

| Path | What it does | Owner |
|---|---|---|
| `web/index.html`, `web/style.css` | Page shell, tokens, top bar and sections | Antigravity |
| `web/story.html` | A stub that forwards to `index.html#how` (see [Old links](#old-links)) | Antigravity |
| `web/src/field/layout.js` | Pure maths: index to position, partner of an index, phase to colour | Claude Code |
| `web/src/field/cube.js` | The state as points (WebGL2), and the interface the page uses | Claude Code |
| `web/src/field/backdrop.js` | Waves, circuit wires and blurred points | Claude Code |

All the files below are under `web/src/ui/` (Antigravity). "Reads" lists what each module takes from `api.js`; no UI module imports any other engine file.

| File | Responsibility | Reads from the engine |
|---|---|---|
| `hero.js` | Entry point: reads `?cpu`, creates the field, the session, the runner and the speed section, and drives the hero, the scroll chapters and the hero's gate buttons. Runs one circuit after the first paint; nothing else runs on load. | `OPT_IN_QUBITS` |
| `hero-circuits.js` | The five hero circuits, their readouts and the backend label | `RunResult`, `EngineInfo` |
| `chapters.js` | Pure scroll-chapter calculations and copy (doubling, partners, the open slit) | `stateBytes` |
| `session.js` | The engine's life cycle: create, opt in to 26 or 28 qubits by re-creating the engine, restart after device loss, dispose on `pagehide`. Single-flight `run()` and `benchmark()` with one `AbortController`. Publishes the [state](#states). | `createEngine`, `engine.info`, `run`, `benchmark`, `DeviceLostError`, `OPT_IN_QUBITS` |
| `store.js` | The app state (source, settings, last result, status) and a small subscribe/notify. No DOM. | — |
| `runner.js` | The `#run` section: wires the rail, editor, timing and results views to the session | `BENCH_FAMILIES`, `benchmarkQasm`, `RunResult` |
| `rail.js` | The runner's controls: fields, their limits, validation messages beside each field, Run/Cancel, the aria-live status line. | `info.maxQubits`, `info.optInMaxQubits`, `info.maxSamplingQubits`, `BENCHMARK_LIMITS`, `BENCH_FAMILIES`, `MAX_FUSE_QUBITS` |
| `editor.js` | The QASM textarea, line gutter, and a parse error marked at its line and column. | `engine.parse` |
| `capture-header.js` | The one-line capture header for the result on screen. | `info.backend`, `info.adapter`, `info.gpuTimestamps` |
| `timing-view.js` | `benchmark()` summary and dot strip; `run()`'s single cold time; progress between repetitions; the reference line. | `BenchmarkResult`, `RunResult.timings`, `pairReference`, `CUDA_REFERENCE.meta` |
| `results-view.js` | Chooses the results layout by size (see [Results by size](#results-by-size)). | `info.maxReadbackQubits`, `info.maxTopQubits`, `info.maxSamplingQubits`, `RunResult` |
| `virtual-table.js` | A virtualised table: fixed row height, at most about 200 rows in the DOM, keyboard scrolling. | — |
| `speed.js` | The `#speed` section: the chart, the fusion strip and the compare table | `CUDA_REFERENCE`, `referenceTimes`, `previewFusion` |
| `compare-view.js` | The compare suite's grid, its runner loop and Cancel. | `BENCH_FAMILIES`, `benchmarkQasm`, `referenceTimes`, `pairReference`, `CUDA_REFERENCE`, `engine.benchmark` |
| `story/fusion-scene.js` | Pure data builder for the QFT 16 fusion counts (the folder's name is left over from the old story page) | `parseQasm`, `previewFusion` |
| `charts.js` | SVG primitives: dot strip, log ratio axis centred on 1, horizontal bars, histogram. `createElementNS` and presentation attributes only. | — |
| `format.js` | Milliseconds, bytes (from `stateBytes`), bitstrings grouped in fours, ratios ("1.05, WebGPU took longer"). | `stateBytes` |
| `measurements.js` | Saves this tab's benchmark medians to `sessionStorage` and reads them back with validation. | — |
| `examples.js` | The QASM examples. | — |

Rules for every module: anything a user typed goes in with `textContent` or SVG text; no `innerHTML`, no `setAttribute('style', …)` and no SVG `style=""` (classes, presentation attributes, or `el.style.prop = …`); no network requests.

## Data flow

```
createEngine() ──> session ──> store.info ──> runner (limits), capture header, hero readout
                      │
  hero button ──> session.run(circuit) ──> RunResult ──> field (state, gates) and hero readout
                      │
  #run Run ──> session.run(circuit, { shots, seed, readback, fuse, signal })
                      │            └─> RunResult ──> store.lastRun ──> timing-view (single cold run)
                      │                                             └─> results-view
  #run Benchmark ──> session.benchmark(circuit, { reps, warmup, fuse, signal, onProgress })
                      │            ├─> onProgress between reps ──> status line, timing-view progress
                      │            └─> BenchmarkResult ──> store.lastBench ──> timing-view, measurements
  #speed Run suite ──> for each cell: session.benchmark(...) ──> compare-view row
```

- **engine.info** is read once per engine. A new engine (opt-in, restart) replaces `store.info`, and every view re-reads its limits. No view keeps a copy of a limit.
- **run()** is the default action. It answers "what does this circuit do?" Its `timings.totalMs` is a single cold run; see [Timing](#timing).
- **benchmark()** answers "how fast?" It runs from the runner's Benchmark button and from the compare suite. It returns timing only; results stay those of the last `run()`, with a note when the circuit has changed since.
- **Capture header** shows the settings that produced the result on screen, read from the store when that result arrived, so editing a field never changes the header of an old result.
- **Rendering** happens when a call settles, and on `onProgress` between repetitions. Never inside a timed repetition (see [Timing](#timing)). The field is paused while a benchmark or the compare suite runs.

## Timing

The timing view is honest by construction:

- **benchmark() summary:** median, IQR, min–max and n of `wallMs`. IQR uses linear interpolation between order statistics (the same as NumPy's default), and the view prints n beside it, because with 5 repetitions the IQR is rough.
- **Dot strip:** every repetition is a dot on one horizontal axis in ms, with the median as a tick and the IQR as a band. Overlapping dots stack vertically. The axis runs from 0, or from just below the minimum when that hides detail; the label says which. The drawing is 640 units wide and never drawn narrower, so its labels are at least 11 px on screen; a narrower box scrolls it sideways.
- **Warm-up runs** are excluded and counted: "after 1 warm-up run".
- **Clock provenance:** `wallMs` is labelled "host clock (performance.now, may be coarsened)". When `info.gpuTimestamps` is true, the median of the finite `gpuMs` values sits beside it, labelled "GPU timestamps", with its own n when some were NaN.
- **run():** `totalMs` is labelled "single cold run (allocation, upload, gate pass, readback)" and is never compared with CUDA.
- **Reference line:** when `pairReference` returns a match, one line names it ("CUDA qsim, RTX 3070 Ti Laptop GPU, f32, median of 3 rounds, 2026-11-21") and gives the ratio as a number with its reading ("1.05: above 1 means WebGPU took longer"). Once per view, a note says the ratio mixes hardware, browser and API overhead.
- **Progress:** the status line reads "rep 3/5 · 1.2 s" (or "warm-up 1/1"). It changes only in `onProgress`, which the engine calls between repetitions and awaits before timing the next one. The UI's callback updates the text and resolves after the next frame has painted, so no layout or paint lands inside a timed repetition.
- **Cancelled:** the view keeps the previous result, marked as not from the current settings, and the status line says "Cancelled at rep 3/5".

## Results by size

The limits come from `engine.info`. The UI never writes 20, 24 or 28.

| Circuit size n | What the run asks for | What shows |
|---|---|---|
| n ≤ `maxReadbackQubits` | `readback: true`, `amplitudes: true` | A histogram of the top 32 states, and a virtualised table of all 2^n states (index, bitstring, probability, re, im), in index order with a "sort by probability" toggle. At most about 200 rows in the DOM. |
| `maxReadbackQubits` < n ≤ `maxTopQubits` | `readback: true` | The top 32 states as histogram and table, and a one-line note that full probabilities aren't read back above `maxReadbackQubits`. |
| n ≤ `maxSamplingQubits`, shots > 0 | `shots`, `seed` | Counts: the 32 most frequent outcomes as bars, then one line "and K more outcomes, M shots". Never one row per outcome. |
| n > `maxTopQubits` | `readback: false` | "Timings only", with the reason: "n = 26 is above this adapter's top-state limit of 24 qubits". |

- Bitstrings are written q(n-1)…q0 and grouped in fours from the right (`1011 0010`), in monospace, so 30-character labels fit.
- No view renders an unbounded number of rows or bars. The table virtualises; histograms and counts stop at 32.

## Speed section

`#speed` plots the CUDA `qsim` medians on a log axis with the reader's own GPU beside them, explains fusion from QFT 16, and holds the compare suite. The suite runs the M4 suite on this GPU and sets it beside the CUDA numbers in **one table** across all families, with a summary above it showing the measured ratio range, or live progress while the suite runs.

- **Single table:** columns are Family, Size (with the run checkbox), Fusion, Ops, WebGPU, CUDA, Ratio and Log ratio. Each family uses a `<tbody>` whose `<th scope="rowgroup">` spans all its rows, and each size's `<th scope="row">` spans its unfused/fused rows and any open dot-strip detail row. The log axis header is printed once, so every row lines up on it. Rows that did not run (opt-in sizes, or sizes above the device's cap) remain in the table with the reason. On narrow screens the table scrolls sideways inside its own box with Family and Size pinned; the page itself never scrolls sideways.
- **Ratio** = WebGPU median ÷ CUDA median, as a number, plotted on a log axis centred on 1 (0.1 to 100, widened if a value falls outside). The axis says "above 1: WebGPU took longer". No green or red, no "faster"/"slower" words or badges.
- **Like for like:** unfused WebGPU against `qsim`; fused WebGPU (fuse equal to `M4_META.fuse`, strategy `best`) against `qsim-fused`. Each row shows the fusion setting on both sides. `pairReference` makes the pairing, so the UI never decides it.
- **Secondary backends:** cuStateVec and the Aer variants sit in one collapsed `<details>` under the table, closed by default, with times only and no ratio.
- **Reference line,** at the top: "Reference: RTX 3070 Ti Laptop GPU, f32, median of 3 rounds (each the min of 2 warm runs), measured 2026-11-21." All of it comes from `CUDA_REFERENCE.meta`. Under it: "The ratio mixes hardware, browser and API overhead."
- **Progress:** "7 of 16 · QFT 24 · rep 2/3". Cancel stops before the next repetition.
- **CPU backend:** a notice that the comparison needs WebGPU, and no CPU numbers against CUDA.

## Fusion

`run()` and `benchmark()` take `fuse` (0 off, 1 to 6) and return `fusion: { maxQubits, opsIn, opsOut, ms }`.

- The runner's Fusion select runs Off, 1 … `MAX_FUSE_QUBITS`, default Off.
- The capture header shows "fusion off" or "fusion K=5 (best): opsIn → opsOut ops, fused in ms ms", from `result.fusion`.
- A CUDA ratio appears only when `pairReference` finds a like-for-like reference. For any other K, the line says "no CUDA reference at K=3; M4 used K=5".

## States

| State | Trigger | What shows |
|---|---|---|
| Empty | Page load; nothing has run | Capture header with the engine line only; timing and results say "Not run yet. Choose a circuit and press Run (Ctrl+Enter)." |
| Running | `run()` or `benchmark()` in flight | Run disabled, Cancel enabled; status "Running QFT 24 · rep 3/5 · 1.2 s" (aria-live polite); the previous result stays, dimmed, labelled "previous" |
| Done | The call resolves | Timing and results for it; capture header updated; status "Done in 1.4 s" |
| Cancelled | Cancel, or `AbortError` | Status "Cancelled at rep 3/5"; previous result kept and labelled |
| No WebGPU | `info.backend === 'cpu'` without `?cpu` | A one-line notice under the capture header: "WebGPU unavailable in this browser; running on the CPU reference engine (up to N qubits)". With `?cpu` it says that was requested. The speed section shows its own notice. |
| QASM parse error | `parse()` returns errors | The editor marks the line and column; the message sits under the editor as text; Run is not attempted |
| Value out of range | A field fails its limit, or the engine throws a `RangeError` | The message beside that field (`aria-describedby`), the field marked invalid; Run disabled until fixed |
| Confirm 26/28 qubits | Qubits above `info.maxQubits` and within `info.optInMaxQubits` | A confirm banner: "28 qubits needs 2 GiB of GPU memory (2^28 × 8 B). The tab may stall while it runs." Confirm re-creates the engine at the opt-in cap |
| Device lost | `DeviceLostError`, or `info.lost` | Timing and results say what happened; one "Restart engine" button creates a fresh engine with the same settings. No panel is left blank |

## Engine hooks

Small additions to `api.js`, each added in its own Claude ticket. None changes an existing field.

| Ticket | Hook | Used by |
|---|---|---|
| #48 | `benchmark(…, { onProgress })`: called between repetitions (warm-up and timed) with `{ phase, rep, reps, elapsedMs }`, outside the timed region; when it returns a promise, the engine awaits it before timing the next repetition. Also `BENCHMARK_LIMITS` (reps and warm-up ranges and defaults). | Timing view, speed section, the runner |
| #49 | `M4_META.gpu = 'RTX 3070 Ti Laptop GPU'`, written by `bench/export_web.py`; `CUDA_REFERENCE.meta.gpu` reads it instead of a hand-typed string | Reference lines |
| #50 | `pairReference(family, result)`: the like-for-like CUDA row for a `BenchmarkResult` (`qsim` when unfused, `qsim-fused` when fused with M4's K and strategy), with the ratio, or a reason when there is none | Timing view, speed section |
| #51 | Engine-free exports: `parseQasm(text)`, `stateBytes(n)`, `previewFusion(circuit, fuse)` (the fused circuit and `FusionInfo`, no GPU), `OPT_IN_QUBITS` | The runner's opt-in steps, the fusion strip, the scroll chapters |
| #52 | `run(…, { amplitudes: true })` returns `amplitudes: Float32Array \| null` (interleaved re, im) when n ≤ `maxReadbackQubits` | The amplitude table, the field |

## Old links

- `index.html#compare` (the old Compare tab) lands on `#speed`: `hero.js` rewrites the hash and scrolls there.
- `story.html` (the old walkthrough) is a stub that forwards to `index.html#how` with a `<meta http-equiv="refresh">`.
