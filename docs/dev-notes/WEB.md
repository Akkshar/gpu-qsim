# gpu-qsim in the browser (WebGPU)

**Goal:** a public page that runs quantum circuits live on the visitor's GPU through WebGPU, with the CUDA results from `BENCH.md` shown alongside for comparison. The engine is a port of the CUDA kernels to WGSL. The page is a QASM editor with runnable results.

## Decisions

- **Location:** everything lives in `web/` in this repo, and GitHub Pages serves `web/` as it is. There is no bundler and no runtime dependencies, which follows the pattern of the author's other WebUSB project.
- **Language:** plain ES modules, typed with `// @ts-check` and JSDoc. Pure-logic tests run with `node --test`. Tests that need a GPU run in headless Chrome through Playwright, which is a dev dependency only.
- **Precision:** f32 (complex64) only, because WGSL has no f64. The CUDA f32 numbers are the ones to compare against.
- **Size limits:**
  - `maxQubits` comes from the adapter's `maxStorageBufferBindingSize`, at 8 bytes per amplitude, and is requested at startup.
  - In W1, full results (probabilities and amplitudes) are read back only for **n ≤ 20**.
  - Larger circuits run in benchmark mode (`readback: false`), which reports timings only. Reductions on the GPU for large n come in W2.
- **CPU reference engine:** a small, plain JS state-vector simulator, intended for n ≤ 16. It serves three purposes:
  - the fallback when WebGPU is missing;
  - the stand-in the UI is built against before the GPU engine exists;
  - the test oracle for the GPU engine.

## Engine contract: `web/src/engine/api.js`

The UI uses only this interface.

```js
/** @typedef {{ gate: string, targets: number[], controls: number[], params: number[] }} Op
 *  gate uses the names of the C++ parser (h, cx, rz, u3, mat, ...). targets[0] is the least
 *  significant bit of the gate's matrix index, as in include/qsim/circuit.hpp. For gate 'mat',
 *  params holds the 2^k x 2^k matrix itself, row-major, as interleaved re,im pairs. */
/** @typedef {{ numQubits: number, ops: Op[] }} Circuit */
/** @typedef {{ line: number, col: number, message: string }} ParseError */
/** @typedef {{ circuit: Circuit | null, errors: ParseError[] }} ParseResult */
/** @typedef {{ index: number, bitstring: string, probability: number, re: number, im: number }} BasisState
 *  bitstring is written q(n-1)...q0, so qubit 0 is the rightmost character (the Qiskit convention). */
/** @typedef {{
 *    numQubits: number,
 *    probabilities: Float32Array | null,      // length 2^n; null when n > 20 or readback is false
 *    top: BasisState[],                       // up to 32 most likely states, sorted by probability; [] when there is no readback
 *    counts: Record<string, number> | null,   // bitstring -> count, when shots > 0
 *    timings: { totalMs: number, gpuMs: number | null },
 *  }} RunResult */
/** @typedef {{
 *    info: { backend: 'webgpu' | 'cpu', adapter: string, maxQubits: number },
 *    parse(qasm: string): ParseResult,
 *    run(circuit: Circuit, opts?: { shots?: number, seed?: number, readback?: boolean }): Promise<RunResult>,
 *    dispose(): void,
 *  }} Engine */

/** Returns the WebGPU engine if available, otherwise the CPU reference engine.
 *  @param {{ prefer?: 'webgpu' | 'cpu' }} [opts] @returns {Promise<Engine>} */
export async function createEngine(opts) {}
```

## Milestones

### W1: engine and first page (tickets on the board)

1. **[claude]** The `web/` scaffold, the contract above, the CPU reference engine and `node --test`. CI runs the web tests, and a Pages deploy workflow is added.
2. **[claude]** Port the OpenQASM 2.0 parser to JS, using the same subset and error messages as `src/io/qasm.cpp`. Port the tests from `tests/test_qasm.cpp`.
3. **[claude]** The WebGPU engine:
   - device and limits, which give `maxQubits`;
   - WGSL kernels for one-target gates with control masks, and for dense k ≤ 5 gates;
   - probability readback;
   - Playwright tests that compare it with the CPU reference to within 1e-5.
4. **[claude]** Seeded shot sampling and `counts`.
5. **[antigravity]** Page v1:
   - QASM editor with example circuits, and a Run control;
   - results as a histogram of the top states, an amplitude table, the backend, adapter, and timings;
   - a clear message when WebGPU isn't available.

   It is built against the CPU reference engine and checked in a browser.
6. **[antigravity]** Switch the page to `createEngine()`, which tries WebGPU and falls back to the CPU engine. Add generated benchmark circuits (GHZ, QFT) with a qubit-count slider.

### W2: speed and comparison (ticketed later)

- Port the fusion pass (`src/fusion/fuse.cpp`).
- Reductions on the GPU (top-k and sampling) for n > 20.
- An in-browser benchmark against the CUDA numbers in `docs/m4_results.json`, plus a comparison page.
