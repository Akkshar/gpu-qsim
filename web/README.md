# gpu-qsim web

Plain ES modules with `// @ts-check` and JSDoc types. There is no build step and no runtime
dependencies. The plan is in [../docs/dev-notes/WEB.md](../docs/dev-notes/WEB.md).

## Serve locally

ES modules need http, not `file://`:

```sh
npx serve web
# or
python -m http.server -d web
```

## Tests

Needs Node 22 or later (CI uses 24). From the repo root:

```sh
node --test web/test/*.test.js
```

or `npm test` inside `web/`.

## GPU tests (WebGPU engine)

`web/test/gpu/` checks the WebGPU engine against the CPU reference engine to 1e-5: every circuit
the CPU tests use (`web/test/circuits.js`), random 10-qubit circuits over every gate plus dense
`mat` gates, the 2D dispatch path, and the readback rules. The test serves `web/` on a local port,
opens it in headless Chromium through Playwright, and runs both engines inside the page.

Playwright is a dev dependency only; the page itself still has no dependencies. From the repo root:

```sh
npm ci --prefix web
npx --prefix web playwright install chromium   # optional, see below
node --test web/test/gpu/*.test.js
```

or `npm run test:gpu` inside `web/`.

- **Browser:** Playwright's Chromium if it is installed, otherwise an installed Chrome, then Edge.
  `QSIM_BROWSER_CHANNEL=chromium|chrome|msedge` picks one.
- **Adapter:** the browser's default WebGPU adapter, so a real GPU when there is one.
  `QSIM_SWIFTSHADER=1` forces Chrome's SwiftShader software adapter, which is what CI uses
  (the `web-gpu` job in `.github/workflows/ci.yml`).
- The run fails, rather than skips, when the browser has no WebGPU adapter.
