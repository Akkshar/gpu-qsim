// @ts-check
// Page smoke test: load the real page, /index.html (WebGPU) and /index.html?cpu, in headless Chromium
// and check that it starts, runs its first circuit and reports a bad statement. See web/README.md.
// Server and browser launch, and the environment variables, are in harness.js.
//
// Element ids this test relies on (UI changes that rename them need a test update from the test owner):
//   backend-badge  names the backend: "WebGPU", or "CPU (?cpu)" / "CPU fallback"
//   run-btn        disabled while a run is in progress
//   qasm-editor    the OpenQASM source textarea
//   error-panel    hidden unless there is an error; shows "Line <n>, Col <m>: ..." for a parse error
//   telemetry      the engine and run info; not empty once the page has started

import { test, before, after } from 'node:test';
import assert from 'node:assert/strict';
import { startServer, launchBrowser } from './harness.js';

const FIRST_RUN_MS = 30_000;

// The policy agreed in the CSP ticket (#41), as it is in index.html.
const CSP = "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; font-src 'self'; connect-src 'self'; "
  + "base-uri 'none'; form-action 'none'; object-src 'none'; require-trusted-types-for 'script'; trusted-types 'none'";

const { server, origin } = await startServer();

/** @type {import('playwright').Browser} */
let browser;

before(async () => {
  browser = await launchBrowser();
});

after(async () => {
  await browser?.close();
  server.close();
});

/** @param {string} path @param {RegExp} badge */
async function smoke(path, badge) {
  const page = await browser.newPage();
  try {
    /** @type {string[]} */
    const problems = [];
    page.on('pageerror', (err) => problems.push(`pageerror: ${err.message}`));
    page.on('console', (msg) => { if (msg.type() === 'error') problems.push(`console.error: ${msg.text()}`); });
    page.on('request', (req) => {
      const { protocol, origin: reqOrigin } = new URL(req.url());
      if ((protocol === 'http:' || protocol === 'https:') && reqOrigin !== origin) {
        problems.push(`request to another origin: ${req.url()}`);
      }
    });
    // Collect CSP violations from before the page's own scripts run.
    await page.addInitScript(() => {
      /** @type {any} */ (window).__cspViolations = [];
      document.addEventListener('securitypolicyviolation', (e) => {
        /** @type {any} */ (window).__cspViolations.push(`${e.violatedDirective} blocked ${e.blockedURI}`);
      });
    });

    await page.goto(`${origin}${path}`);

    // The first run starts right after the badge is set, with no await in between, so once the badge
    // has changed an enabled run button means that run has finished.
    try {
      await page.waitForFunction(() => {
        const el = document.getElementById('backend-badge');
        const btn = /** @type {HTMLButtonElement | null} */ (document.getElementById('run-btn'));
        return el && el.textContent !== 'Initializing…' && btn && !btn.disabled;
      }, null, { timeout: FIRST_RUN_MS });
    } catch (err) {
      const panel = await page.textContent('#error-panel');
      assert.fail(`the first run did not finish in ${FIRST_RUN_MS} ms; error panel: ${JSON.stringify(panel)}; `
        + `page problems: ${JSON.stringify(problems)}`);
    }
    assert.deepEqual(problems, []);
    assert.deepEqual(await page.evaluate(() => /** @type {any} */ (window).__cspViolations), [],
      'securitypolicyviolation events');

    // The CSP meta is the element right after <meta charset>, so it applies before anything is loaded.
    const csp = await page.evaluate(() => {
      const charset = document.head.querySelector('meta[charset]');
      const next = charset?.nextElementSibling;
      return next?.getAttribute('http-equiv') === 'Content-Security-Policy' ? next.getAttribute('content') : null;
    });
    assert.equal(csp, CSP, 'the CSP meta is not right after <meta charset>, or its directives changed');

    assert.match((await page.textContent('#backend-badge')) ?? '', badge);
    assert.ok(((await page.textContent('#telemetry')) ?? '').trim().length > 0, 'telemetry is empty');
    assert.equal(await page.isHidden('#error-panel'), true, 'error panel is visible after the first run');

    await page.fill('#qasm-editor', 'OPENQASM 2.0;\nqreg q[2];\nfoo q[0];\n');
    await page.click('#run-btn');
    await page.waitForSelector('#error-panel:not([hidden])', { timeout: 5000 });
    assert.match((await page.textContent('#error-panel')) ?? '', /Line 3\b/);
    assert.deepEqual(problems, []);
    assert.deepEqual(await page.evaluate(() => /** @type {any} */ (window).__cspViolations), [],
      'securitypolicyviolation events');
  } finally {
    await page.close();
  }
}

// The story page never touches the GPU: it loads, scrolls to the end, and stays clean.
test('/story.html scrolls to the end with no CSP violations, errors, other origins or WebGPU use', async () => {
  const page = await browser.newPage();
  try {
    /** @type {string[]} */
    const problems = [];
    page.on('pageerror', (err) => problems.push(`pageerror: ${err.message}`));
    page.on('console', (msg) => { if (msg.type() === 'error') problems.push(`console.error: ${msg.text()}`); });
    page.on('request', (req) => {
      const { protocol, origin: reqOrigin } = new URL(req.url());
      if ((protocol === 'http:' || protocol === 'https:') && reqOrigin !== origin) {
        problems.push(`request to another origin: ${req.url()}`);
      }
    });
    await page.addInitScript(() => {
      const w = /** @type {any} */ (window);
      w.__cspViolations = [];
      w.__gpuCalls = [];
      document.addEventListener('securitypolicyviolation', (e) => {
        w.__cspViolations.push(`${e.violatedDirective} blocked ${e.blockedURI}`);
      });
      // Record any request for an adapter or a device, whichever path the page takes.
      const gpu = navigator.gpu;
      if (gpu) {
        const requestAdapter = gpu.requestAdapter.bind(gpu);
        gpu.requestAdapter = (...args) => { w.__gpuCalls.push('requestAdapter'); return requestAdapter(...args); };
      }
      if (typeof GPUAdapter !== 'undefined') {
        const requestDevice = GPUAdapter.prototype.requestDevice;
        GPUAdapter.prototype.requestDevice = function (...args) {
          w.__gpuCalls.push('requestDevice');
          return requestDevice.apply(this, args);
        };
      }
    });

    await page.goto(`${origin}/story.html`);
    await page.evaluate(async () => {
      // Scroll in steps until the bottom stops moving, so scroll-driven code runs at each position.
      let last = -1;
      while (window.scrollY !== last) {
        last = window.scrollY;
        window.scrollTo(0, document.documentElement.scrollHeight);
        await new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)));
      }
    });

    assert.deepEqual(problems, []);
    assert.deepEqual(await page.evaluate(() => /** @type {any} */ (window).__cspViolations), [],
      'securitypolicyviolation events');
    assert.deepEqual(await page.evaluate(() => /** @type {any} */ (window).__gpuCalls), [],
      'the story page requested a WebGPU adapter or device');
    const csp = await page.evaluate(() => {
      const next = document.head.querySelector('meta[charset]')?.nextElementSibling;
      return next?.getAttribute('http-equiv') === 'Content-Security-Policy' ? next.getAttribute('content') : null;
    });
    assert.equal(csp, CSP, 'the CSP meta is not right after <meta charset>, or its directives changed');
  } finally {
    await page.close();
  }
});

test('/index.html starts on WebGPU, runs, and reports a bad statement', async () => {
  await smoke('/index.html', /^WebGPU$/);
});

test('/index.html?cpu starts on the CPU engine, runs, and reports a bad statement', async () => {
  await smoke('/index.html?cpu', /^CPU \(\?cpu\)$/);
});
