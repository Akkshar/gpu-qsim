# Web UI v3: plan

This is the plan for the next round of the web page, from the v3 brief in #46. Antigravity builds the UI; Claude Code adds the engine hooks it needs. Read it together with [WEB.md](WEB.md) (engine decisions and the timing method) and `web/src/engine/api.js` (the contract).

The page stays plain HTML, CSS and ES modules with `// @ts-check` and JSDoc: no framework, build step, bundler, runtime dependency or CDN. Charts are hand-drawn SVG or canvas.

> **UI v5 replaces this look.** The owner picked a new direction in #103, and [UI v5: phase field](#ui-v5-phase-field) has its rules. The rest of this file describes the page that is live until #111 switches it. Its rules on timing, results by size, pairing and states apply to v5 too.

**Contents:** [UI v5: phase field](#ui-v5-phase-field) · [Layout and views](#layout-and-views) · [Module map](#module-map) · [Data flow](#data-flow) · [Timing](#timing) · [Results by size](#results-by-size) · [Compare view](#compare-view) · [Fusion](#fusion) · [States](#states) · [Engine hooks](#engine-hooks) · [Story page](#story-page) · [Phases and tickets](#phases-and-tickets) · [Open questions](#open-questions)

## UI v5: phase field

One page, drawn around a real quantum state: 17 qubits as a cube of 131,072 points, with the circuit that made it and the interference between its amplitudes behind it. The prototype is [`web/assets/mockup/v5/`](../../web/assets/mockup/v5/index.html). It is a reference: where a ticket or this section differs from it, they win.

The new page is built at `web/next.html`, which nothing links to, and becomes `index.html` in #111.

### v5 page outline

| Section | Ground | What it holds | Ticket |
|---|---|---|---|
| `#top` | dark | The state, five gate buttons, a readout and the colour legend | #107 |
| `#how` | dark | "Each qubit doubles it" and "A gate swaps partners" | #108 |
| `#run` | pale | The simulator: circuit, settings, timing and results | #109 |
| `#speed` | pale | CUDA medians, the reader's own GPU beside them, and fusion | #110 |

### v5 visual rules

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
- **Avoid list:** glass, feature cards, pill buttons, emoji, count-up numbers, fade-ins on scroll, shimmer skeletons, stock quantum imagery (atoms, orbits, Schrödinger's cat), fake social proof, hype words, and taking over the scroll. Every v5 UI PR is checked against it.
- **Other people's work:** ideas are fine, code is not. React Bits, for one, doesn't allow its components to be redistributed or ported. Nothing in this repo is copied from a component library.
- **Copy** says what was measured, on what hardware, and how many times. A sentence about growth has to be true for the numbers plotted beside it.

### v5 module map

| Path | What it does | Owner | Ticket |
|---|---|---|---|
| `web/next.html`, `web/next.css` | Page shell, tokens, top bar and sections | Antigravity | #104 |
| `web/src/field/layout.js` | Pure maths: index to position, partner of an index, phase to colour | Claude Code | #105 |
| `web/src/field/cube.js` | The state as points (WebGL2), and the interface the page uses | Claude Code | #105 |
| `web/src/field/backdrop.js` | Waves, circuit wires and blurred points | Claude Code | #106 |
| `web/src/ui/**` | Gate buttons, chapters, runner and speed section, on top of the existing `session.js`, `store.js` and view modules | Antigravity | #107 to #110 |

`web/src/field/` draws what it is given and never calls the engine. The page runs circuits through `web/src/engine/api.js` and passes on `RunResult.amplitudes` and the gate list.

## Layout and views

The page is an instrument for GPU and performance engineers, in the register of Nsight Systems, the DevTools Performance panel or a datasheet. Two views share one page, `web/index.html`:

- **Simulator** (the default, empty hash).
- **Compare** (`#compare`), reached by a tab in the top bar and by the URL hash. The browser's Back button moves between them.

At 1366×768 and wider (the WebGPU numbers in this sketch are placeholders; the mockup, #54, uses measured ones):

```
+--------------------------------------------------------------------------------------+
| gpu-qsim   [Simulator] [Compare]                                   How it works ->   |  top bar, 1 px rule
+--------------------+-----------------------------------------------------------------+
| SOURCE             | WebGPU · <adapter> · Chrome 131 · host clock (performance.now,  |  capture header,
|  (o) Benchmark     |   may be coarsened) + GPU timestamps · 5 reps · 1 warm-up ·     |  one line, wraps
|      [QFT      v]  |   fusion off                                                    |  only if it must
|  ( ) QASM          +-----------------------------------------------------------------+
| QUBITS   [20 ]     | TIMING                                                          |
|  8 MiB of state    |  median 6.41 ms   IQR 6.30–6.58   min–max 6.22–6.93   n = 5     |
| SHOTS    [0   ]    |  |----o--oo-o-----o--------|  wallMs, host clock                 |
| SEED     [7   ]    |  GPU timestamps: median 5.87 ms                                 |
| REPS     [5   ]    |  CUDA qsim (RTX 3070 Ti Laptop GPU): 6.09 ms · ratio 1.05       |
| WARM-UP  [1   ]    +-----------------------------------------------------------------+
| FUSION   [Off  v]  | RESULTS                                                         |
|                    |  top states histogram  |  amplitude table (virtualised)         |
| [ Run ] [Cancel]   |                                                                 |
| status (aria-live) |                                                                 |
+--------------------+-----------------------------------------------------------------+
```

- **Left control rail**, fixed width (about 264 px), scrolls on its own when it is taller than the window. It holds the circuit source (a benchmark family, or QASM in an editor that opens in the main column), qubits, shots, seed, repetitions, warm-up, fusion, and Run/Cancel with the run status under them.
- **Main column**, in this order:
  1. the **capture header**: one line, as in a profiler, listing backend, adapter, browser, clock source, repetitions, warm-up and fusion for the result on screen (not for the controls' current values);
  2. **timing**;
  3. **results**.
- With QASM as the source, the editor sits in the main column above timing, at least 12 lines tall.
- Below 1366 px wide the rail stacks above the main column. The page has to work at 1366×768 and 1920×1080; narrower widths only need to stay usable.

### Visual rules

Bench instrument look (direction B, picked in #86).

- **Type:** self-hosted `Barlow Condensed` (500, 700) for uppercase silkscreen labels (about three words or fewer), top-bar title, keys and table heads; `DSEG7 Classic` (700) reserved for the main numeric readout window; `ui-monospace, "SF Mono", Menlo, Consolas, monospace` for numbers, QASM and body text; `font-variant-numeric: tabular-nums`; a 13 px base size.
- **Grouping:** 1 px bracket lines (`<fieldset>`/`<legend>` on the front-panel rail) and 1 px rules. No cards.
- **Colour:** dark-first graphite chassis (`#2A2C2E`), key face (`#3A3D40`), border (`#868B90`), silkscreen text (`#ECEAE4`), muted text (`#B4B6B2`), amber measure accent (`#F0A500` fill with `#1B2418` ink; `#F0A500` text/line on dark), and reflective LCD grey-green (`#C5CEB8`) with `#1B2418` segment ink. The light theme swaps the chassis to lab grey (`#D8D8D4`), key face to `#E6E6E2`, border to `#6A6E72`, text to `#1B1D1F`, muted text to `#4A4D50`, and accent text/lines to `#7A4F00` (keeping the `#F0A500` fill on keys with a control border, and the `#C5CEB8`/`#1B2418` LCD). Error text is `#FF9A8F` (dark) / `#9E1C12` (light). Themes follow `prefers-color-scheme`; both meet WCAG AA contrast (4.5:1 text, 3:1 borders, controls and focus rings). Colours are CSS custom properties in `web/style.css`, with no hard-coded colours outside tokens.
- **Shape:** corner radius at most 4 px; no shadows except focus rings and popovers; no decorative icons.
- **Avoid list:** everything the brief lists (gradients, glass, glows, stock quantum imagery, hero sections, feature cards, pill buttons, emoji, count-up numbers, fade-ins, parallax, shimmer skeletons, fake social proof, hype words). Every UI PR is checked against it.
- **Copy** says what was measured, on what hardware, and how many times.

## Module map

All files are under `web/src/ui/`. "Reads" lists what each module takes from `api.js`; no UI module imports any other engine file.

| File | Responsibility | Reads from the engine |
|---|---|---|
| `app.js` | Entry point: reads `?cpu`, starts the session, builds the views, wires the router. Nothing runs on load. | `createEngine` (through `session.js`) |
| `session.js` | The engine's life cycle: create, opt in to 26 or 28 qubits by re-creating the engine, restart after device loss, dispose on `pagehide`. Single-flight `run()` and `benchmark()` with one `AbortController`. Publishes the [state](#states). | `createEngine`, `engine.info`, `run`, `benchmark`, `DeviceLostError`, `OPT_IN_QUBITS` |
| `store.js` | The app state (source, settings, last result, view, status) and a small subscribe/notify. No DOM. | — |
| `router.js` | `''` ↔ Simulator and `#compare` ↔ Compare on `hashchange`; sets the tab's `aria-selected`. | — |
| `rail.js` | The control rail: fields, their limits, validation messages beside each field, Run/Cancel, the aria-live status line. | `info.maxQubits`, `info.optInMaxQubits`, `info.maxSamplingQubits`, `BENCHMARK_LIMITS`, `BENCH_FAMILIES`, `MAX_FUSE_QUBITS` |
| `editor.js` | The QASM textarea, line gutter, and a parse error marked at its line and column. | `engine.parse` |
| `capture-header.js` | The one-line capture header for the result on screen. | `info.backend`, `info.adapter`, `info.gpuTimestamps` |
| `timing-view.js` | `benchmark()` summary and dot strip; `run()`'s single cold time; progress between repetitions; the reference line. | `BenchmarkResult`, `RunResult.timings`, `pairReference`, `CUDA_REFERENCE.meta` |
| `results-view.js` | Chooses the results layout by size (see [Results by size](#results-by-size)). | `info.maxReadbackQubits`, `info.maxTopQubits`, `info.maxSamplingQubits`, `RunResult` |
| `virtual-table.js` | A virtualised table: fixed row height, at most about 200 rows in the DOM, keyboard scrolling. | — |
| `compare-view.js` | The `#compare` grid, its runner loop and Cancel. | `BENCH_FAMILIES`, `benchmarkQasm`, `referenceTimes`, `pairReference`, `CUDA_REFERENCE`, `engine.benchmark` |
| `charts.js` | SVG primitives: dot strip, log ratio axis centred on 1, horizontal bars, histogram. `createElementNS` and presentation attributes only. | — |
| `format.js` | Milliseconds, bytes (from `stateBytes`), bitstrings grouped in fours, ratios ("1.05, WebGPU took longer"). | `stateBytes` |
| `dialogs.js` | The 26/28-qubit confirm (a `<dialog>`), device-lost and no-WebGPU notices. | `info.stateBytes`, `info.optInMaxQubits` |
| `measurements.js` | Saves this tab's benchmark medians to `sessionStorage` for the story page, and reads them back with validation. | — |
| `examples.js` | The QASM examples (kept). | — |

`render.js` is split into `timing-view.js`, `results-view.js` and `charts.js` during Phase 2 and then deleted. `benchmarks.js` is deleted by #26. The story page has its own folder, `web/src/ui/story/` (see [Story page](#story-page)).

Rules for every module: anything a user typed goes in with `textContent` or SVG text; no `innerHTML`, no `setAttribute('style', …)` and no SVG `style=""` (classes, presentation attributes, or `el.style.prop = …`); no network requests.

## Data flow

```
createEngine() ──> session ──> store.info ──> rail (limits), capture header, dialogs
                      │
  rail Run ──> session.run(circuit, { shots, seed, readback, fuse, signal })
                      │            └─> RunResult ──> store.lastRun ──> timing-view (single cold run)
                      │                                             └─> results-view
  rail Benchmark ──> session.benchmark(circuit, { reps, warmup, fuse, signal, onProgress })
                      │            ├─> onProgress between reps ──> status line, timing-view progress
                      │            └─> BenchmarkResult ──> store.lastBench ──> timing-view, measurements
  #compare Run suite ──> for each cell: session.benchmark(...) ──> compare-view row
```

- **engine.info** is read once per engine. A new engine (opt-in, restart) replaces `store.info`, and every view re-reads its limits. No view keeps a copy of a limit.
- **run()** is the default action. It answers "what does this circuit do?" Its `timings.totalMs` is a single cold run; see [Timing](#timing).
- **benchmark()** answers "how fast?" It runs from the rail's Benchmark button (added by #26) and from the Compare view. It returns timing only; results stay those of the last `run()`, with a note when the circuit has changed since.
- **Capture header** shows the settings that produced the result on screen, read from the store when that result arrived, so editing a field never changes the header of an old result.
- **Rendering** happens when a call settles, and on `onProgress` between repetitions. Never inside a timed repetition (see [Timing](#timing)).

## Timing

The timing view is honest by construction:

- **benchmark() summary:** median, IQR, min–max and n of `wallMs`. IQR uses linear interpolation between order statistics (the same as NumPy's default), and the view prints n beside it, because with 5 repetitions the IQR is rough.
- **Dot strip:** every repetition is a dot on one horizontal axis in ms, with the median as a tick and the IQR as a band. Overlapping dots stack vertically. The axis runs from 0, or from just below the minimum when that hides detail; the label says which.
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
- Today `maxTopQubits` and `maxSamplingQubits` equal `maxReadbackQubits` on WebGPU. #27 and #29 raise them to `maxQubits`, and #31 checks the page above 20 qubits.

## Compare view

`#compare` runs the M4 suite on this GPU and sets it beside the CUDA numbers in **one table** across all families (with an LCD summary readout above it showing the measured ratio range and finished-run annunciator, or live progress while the suite runs). The full scope is #28 (grid, defaults, runner) and #30 (fused columns); the plan adds:

- **Single table:** columns are Family, Size (with the run checkbox), Fusion, Ops, WebGPU, CUDA, Ratio and Log ratio. Each family uses a `<tbody>` whose `<th scope="rowgroup">` spans all its rows, and each size's `<th scope="row">` spans its unfused/fused rows and any open dot-strip detail row. The log axis header is printed once, so every row lines up on it. Rows that did not run (opt-in sizes, or sizes above the device's cap) remain in the table with the reason. On narrow screens the table scrolls sideways inside its own box with Family and Size pinned; the page itself never scrolls sideways.
- **Ratio** = WebGPU median ÷ CUDA median, as a number, plotted on a log axis centred on 1 (0.1 to 100, widened if a value falls outside). The axis says "above 1: WebGPU took longer". No green or red, no "faster"/"slower" words or badges. The "CUDA N× faster" text in `render.js` goes.
- **Like for like:** unfused WebGPU against `qsim`; fused WebGPU (fuse equal to `M4_META.fuse`, strategy `best`) against `qsim-fused`. Each row shows the fusion setting on both sides. `pairReference` makes the pairing, so the UI never decides it.
- **Secondary backends:** cuStateVec and the Aer variants sit in one collapsed `<details>` under the table, closed by default, with times only and no ratio.
- **Reference line,** at the top: "Reference: RTX 3070 Ti Laptop GPU, f32, median of 3 rounds (each the min of 2 warm runs), measured 2026-11-21." All of it comes from `CUDA_REFERENCE.meta`. Under it: "The ratio mixes hardware, browser and API overhead."
- **Progress:** "7 of 16 · QFT 24 · rep 2/3". Cancel stops before the next repetition.
- **CPU backend:** a notice that the comparison needs WebGPU, and no CPU numbers against CUDA.

## Fusion

#25 has landed: `run()` and `benchmark()` take `fuse` (0 off, 1 to 6) and return `fusion: { maxQubits, opsIn, opsOut, ms }`. #30 adds the control; the plan adds:

- The rail's Fusion select runs Off, 1 … `MAX_FUSE_QUBITS`, default Off.
- The capture header shows "fusion off" or "fusion K=5 (best): opsIn → opsOut ops, fused in ms ms", from `result.fusion`.
- A CUDA ratio appears only when `pairReference` finds a like-for-like reference. For any other K, the line says "no CUDA reference at K=3; M4 used K=5".

## States

| State | Trigger | What shows | Built in |
|---|---|---|---|
| Empty | Page load; nothing has run | Capture header with the engine line only; timing and results say "Not run yet. Choose a circuit and press Run (Ctrl+Enter)." | #56 |
| Running | `run()` or `benchmark()` in flight | Run disabled, Cancel enabled; status "Running QFT 24 · rep 3/5 · 1.2 s" (aria-live polite); the previous result stays, dimmed, labelled "previous" | #43, #56, #57 |
| Done | The call resolves | Timing and results for it; capture header updated; status "Done in 1.4 s" | #57, #58 |
| Cancelled | Cancel, or `AbortError` | Status "Cancelled at rep 3/5"; previous result kept and labelled | #43, #57 |
| No WebGPU | `info.backend === 'cpu'` without `?cpu` | A one-line notice under the capture header: "WebGPU unavailable in this browser; running on the CPU reference engine (up to N qubits)". With `?cpu` it says that was requested. Compare shows its own notice. | #56, #28 |
| QASM parse error | `parse()` returns errors | The editor marks the line and column; the message sits under the editor as text, with "Go to line"; Run is not attempted | #56, #43 |
| Value out of range | A field fails its limit, or the engine throws a `RangeError` | The message beside that field (`aria-describedby`), the field marked invalid; Run disabled until fixed | #56, #43 |
| Confirm 26/28 qubits | Qubits above `info.maxQubits` and within `info.optInMaxQubits` | A `<dialog>`: "28 qubits needs 2 GiB of GPU memory (2^28 × 8 B). The tab may stall while it runs." Confirm re-creates the engine at the opt-in cap | #43 |
| Device lost | `DeviceLostError`, or `info.lost` | Timing and results say what happened; one "Restart engine" button creates a fresh engine with the same settings. No panel is left blank | #43 |

## Engine hooks

Small additions to `api.js`, each in its own Claude ticket. None changes an existing field.

| Ticket | Hook | Used by |
|---|---|---|
| #48 | `benchmark(…, { onProgress })`: called between repetitions (warm-up and timed) with `{ phase, rep, reps, elapsedMs }`, outside the timed region; when it returns a promise, the engine awaits it before timing the next repetition. Also `BENCHMARK_LIMITS` (reps and warm-up ranges and defaults). | Timing view, Compare, the rail |
| #49 | `M4_META.gpu = 'RTX 3070 Ti Laptop GPU'`, written by `bench/export_web.py`; `CUDA_REFERENCE.meta.gpu` reads it instead of a hand-typed string | Reference lines, story scene 4 |
| #50 | `pairReference(family, result)`: the like-for-like CUDA row for a `BenchmarkResult` (`qsim` when unfused, `qsim-fused` when fused with M4's K and strategy), with the ratio, or a reason when there is none | Timing view, Compare, story scene 4 |
| #51 | Engine-free exports: `parseQasm(text)`, `stateBytes(n)`, `previewFusion(circuit, fuse)` (the fused circuit and `FusionInfo`, no GPU), `OPT_IN_QUBITS` | The rail's opt-in steps, the story page (which never creates an engine) |
| #52 | `run(…, { amplitudes: true })` returns `amplitudes: Float32Array \| null` (interleaved re, im) when n ≤ `maxReadbackQubits` | The virtualised amplitude table |
| #53 | CI: `web/story.html` and `web/src/ui/story/` are published by Pages and covered by the #42 security checks | Story page |

## Story page

A scroll-driven page that introduces the simulator, using the technique of the scroll-linked sections on animejs.com and nothing of anime.js's look, branding or code.

### Where it lives: a separate page

The story is `web/story.html`, linked from the simulator's top bar ("How it works") and ending with a link into `index.html`. The simulator stays at `index.html`. Why:

- **It can't slow the simulator.** The story's CSS, scenes and observers are never loaded in the simulator's document. The story page never calls `createEngine()`, so it does no GPU work at all, while scrolling or otherwise.
- **Nothing that exists moves.** `index.html` keeps its URL, the `#compare` hash, the smoke-test ids (#22), the CSP tag (#41) and the #42 checks that name it.
- **The instrument stays an instrument.** A long scroll above the control rail would push the rail and capture header off the first screen, which is the opposite of the brief.

The cost is a second HTML file that has to be published and scanned (#53), and measured times have to cross pages. They do so through `sessionStorage` (`measurements.js`): the simulator writes `{ family, n, fuse, medianMs, reps, adapter, date }` after each benchmark; the story reads it, drops anything that fails validation (known family, integer n within the M4 sizes, finite positive ms), and otherwise shows the reference numbers only.

The site's root URL stays on the simulator; the owner decided this (see [Open questions](#open-questions)).

### Scenes

Each scene is a sticky figure beside a column of short text steps. Steps drive the figure.

1. **The state vector grows.** n goes 1 → 28. Up to 2^12 amplitudes are drawn one dot each; above that each dot stands for 2^(n−12) amplitudes, and the legend says so. A memory counter shows `stateBytes(n)`: 8 B at n = 1, 2 GiB at 28. All frames are drawn once at load, not on scroll.
2. **A gate sweeps through.** A Hadamard on qubit k for k = 0 … n−1 on a 16-amplitude vector; each step highlights the pairs (i, i + 2^k) it updates and prints the stride.
3. **Fusion.** One benchmark circuit (QFT 16 from `benchmarkQasm`, parsed by `parseQasm`) drawn as one tick per op, unfused and fused with `previewFusion` at `M4_META.fuse`. A `clip-path` wipe moves between the two; the counts ("opsIn → opsOut ops") come from `FusionInfo`.
4. **Benchmarks.** Bars for the user's own WebGPU medians next to the CUDA `qsim` and `qsim-fused` numbers for the same family and size, with the same ratio, log axis and like-for-like rules as `#compare`. Until the user has benchmarked, the bars show the reference numbers only and say so.
5. **Run it on your GPU.** A plain link into `index.html`, and one into `index.html#compare`.

### Technique and rules

- CSS scroll-driven animations (`animation-timeline: view()` on the steps, `scroll()` where a whole scene tracks progress), inside `@supports (animation-timeline: view())`. Without support, an `IntersectionObserver` toggles an `is-active` class per step, and CSS transitions do the rest.
- **No dependency:** no anime.js, no CDN, the same CSP as `index.html` (no inline styles or scripts; `el.style.x = …` is fine).
- **Native scrolling only.** No wheel, touch or keyboard capture, no mandatory scroll snapping, no scroll-jacking.
- **`prefers-reduced-motion: reduce`:** each scene is a still figure (its final frame, or small multiples for scene 1), and the wipe becomes the two states side by side.
- **Data:** every number comes from the engine's exports or `m4-reference.js` through `api.js`. None are typed in by hand.
- The story gets the same "Every UI PR" checklist; "works on ?cpu" means the page reads the same with no measurements saved.

## Phases and tickets

Every ticket below is blocked by #46, so nothing starts until the owner ships this plan. Engine tickets (#48–#52, #53) can run in parallel with Phase 1.

**Every UI PR:** works at 1366×768 and 1920×1080, on WebGPU and on `?cpu`; no console errors or CSP violations, and the page tests pass; before and after screenshots in the PR; limits come from `engine.info`; nothing from the avoid list; keyboard-operable, with visible focus and an aria-live run status.

| Phase | Tickets, in build order | Notes |
|---|---|---|
| 0. Engine hooks | #48, #49, #50 (after #49), #51, #52, #53 (after #42) | Claude. Small, independent. |
| 1. Plan and mockup | #46 (this plan), #54 static mockup (`review:owner`) | The owner signs off the mockup before Phase 2 starts. |
| 2. Shell and run flow | #26 (M4 circuits from the engine and the Benchmark action; at `needs:human` today), #55 shell, #56 rail and capture header, #57 timing view, #58 results by size, #43 (run controls, confirm, device loss) | Absorbs the UI side of #43. |
| 3. Compare and big results | #28 compare view, then #31 results above 20 qubits once #27 and #29 land #28 now also waits for #57 and #50, and #31 for #58. #31 no longer waits for #30 (see [Open questions](#open-questions)). |
| 4. Fusion | #30 fusion control and fused comparisons | #25 has landed. |
| 5. Optional | Not ticketed yet; each needs its own engine ticket first. | See below. |
| 6. Story page | #59 page and scenes 1 and 5, #60 scene 2, #61 scene 3, #62 scene 4 | After the simulator phases. |

Related security work, referenced and not changed here: #38 (parser limits, done), #39 (strict arguments and single-flight runs, in review), #40 (GPU caps and device loss, done), #41 (CSP), #42 (CI security checks), #43 (UI controls and states).

### Phase 5 (optional, not ticketed)

Each item waits for the owner's go-ahead, then gets an engine ticket and a UI ticket:

- **State-vector field:** real amplitudes from the GPU buffer (#52 covers n ≤ `maxReadbackQubits`), never drawn during timing, honouring reduced motion, with an off switch.
- **Fused vs unfused circuit diagrams** with a `clip-path` wipe: needs the fused op list, which #51's `previewFusion` provides.
- **Share links:** circuit and settings only, never auto-run, parameters allowlisted and clamped. The engine already rejects bad values (#39).
- **`.qasm` import:** at most 256 KiB, read as text through `parseQasm` and the parser limits of #38.

## Open questions

The owner answered these on 2026-12-21. Each question is kept, with its answer under it.

1. **Root URL.** The story is `web/story.html` and the simulator stays at `index.html`. Should the site root open on the story instead (which would move the simulator and its tests)?
   **Answer: no.** The root stays on the simulator. The audience comes to run things and read numbers, and the page tests and the CSP checks target `index.html`. The story is linked from the top bar's "How it works".
2. **Ownership of the story files.** AGENTS.md gives Antigravity `web/index.html`, `web/src/ui/**`, `web/style.css` and `web/assets/**`, but not `web/story.html`. Should the table add it? (AGENTS.md is a protected path, so that edit is the owner's.)
   **Answer: yes.** AGENTS.md now lists `web/story.html` under Antigravity. `web/src/ui/story/**` was already covered by `web/src/ui/**`. CI's checks of the story page (#53) stay with Claude Code.
3. **#43 order.** #43 isn't blocked by this plan, so it may land on the old layout before #55. Should it wait for #56 instead (add `blocked-by` on #43)?
   **Answer: settled.** #43 landed on the old layout, and #56 carried its controls, the large-qubit confirm and the device-loss handling into the v3 rail.
4. **#31 and #30.** The brief puts #31 in Phase 3 and #30 in Phase 4, but #31 is blocked by #30. Keep that order (fusion first), or drop the blocker?
   **Answer: drop the blocker.** #31 doesn't use fusion, so it waits only for #58. Antigravity runs one ticket at a time, and the dispatcher takes the lowest number first, so #30 still comes before #31 when both are ready. #31 just no longer stalls if #30 does.
5. **Phase 5.** File the optional items now, or wait?
   **Answer: wait.** Revisit them after the story page (#62) ships. Each still needs the owner's go-ahead and an engine ticket first.
6. **#53.** It is a CI ticket rather than an engine hook, but the story page can't be published or checked without it. Keep it, or fold it into #42?
   **Answer: settled.** It stayed a separate ticket and is merged.
