# Fixtures

## `fusion-cpp.json`

Expected `qsim_cli --fuse 5` results for `test/fusion.test.js`. The cross-check test fails without
this file. Regenerate it when `src/fusion/`, the benchmark circuits or `examples/` change.

Shape: `{ "<case>": { "opsIn": n, "opsOut": m, "cost": c } }`, taken from the line
`fusion N ops -> M ops (blocks of <= 5 qubits, ..., cost C passes)`. Cases:

- `qft-16`, `layered-16`, `qaoa-16`, `ghz-16`: write `benchmarkQasm(family, 16)` to a file and run
  `qsim_cli <file> --fuse 5`.
- `examples/<file>.qasm` for every file in `examples/`.

A CPU-only C++ build (`-DQSIM_ENABLE_CUDA=OFF`) is enough.
