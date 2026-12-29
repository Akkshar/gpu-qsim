// @ts-check
// Page smoke test: load the real page, /index.html (WebGPU) and /index.html?cpu, in headless Chromium
// and check that it starts, runs its first circuit and reports a bad statement. See web/README.md.
// Server and browser launch, and the environment variables, are in harness.js.
//
// Element ids this test relies on (UI changes that rename them need a test update from the test owner):
//   hero-log       "Starting…" until the first hero circuit has run, then a readout that names the backend:
//                  "WebGPU", or "CPU (?cpu)" / "CPU fallback"
//   run-btn        disabled while a run is in progress
//   qasm-editor    the OpenQASM source textarea
//   error-panel    hidden unless there is an error; shows "Line <n>, Col <m>: ..." for a parse error
//   speed          the speed section, where the old #compare link lands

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

/** Collects page errors, console errors, requests to other origins and CSP violations for one page.
 * @param {import('playwright').Page} page @returns {Promise<string[]>} the live list of problems */
async function watch(page) {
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
  return problems;
}

/** @param {import('playwright').Page} page */
async function cspMeta(page) {
  // The CSP meta is the element right after <meta charset>, so it applies before anything is loaded.
  return page.evaluate(() => {
    const charset = document.head.querySelector('meta[charset]');
    const next = charset?.nextElementSibling;
    return next?.getAttribute('http-equiv') === 'Content-Security-Policy' ? next.getAttribute('content') : null;
  });
}

/** @param {string} path @param {RegExp} backend */
async function smoke(path, backend) {
  const page = await browser.newPage();
  try {
    const problems = await watch(page);
    await page.goto(`${origin}${path}`);

    // The hero runs its first circuit once the engine is up and writes the readout into #hero-log. The
    // runner's button is enabled when it is not busy, so an enabled button after the readout means idle.
    try {
      await page.waitForFunction(() => {
        const log = document.getElementById('hero-log');
        const btn = /** @type {HTMLButtonElement | null} */ (document.getElementById('run-btn'));
        const text = log?.textContent ?? '';
        return text !== '' && text !== 'Starting…' && btn && !btn.disabled;
      }, null, { timeout: FIRST_RUN_MS });
    } catch (err) {
      const log = await page.textContent('#hero-log');
      assert.fail(`the first run did not finish in ${FIRST_RUN_MS} ms; hero log: ${JSON.stringify(log)}; `
        + `page problems: ${JSON.stringify(problems)}`);
    }
    assert.deepEqual(problems, []);
    assert.deepEqual(await page.evaluate(() => /** @type {any} */ (window).__cspViolations), [],
      'securitypolicyviolation events');
    assert.equal(await cspMeta(page), CSP, 'the CSP meta is not right after <meta charset>, or its directives changed');

    const log = (await page.textContent('#hero-log')) ?? '';
    assert.doesNotMatch(log, /failed/i, 'the hero run failed');
    assert.match(log, backend);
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

// story.html is a stub that forwards to the "How it works" chapters.
test('/story.html forwards to /index.html#how with no CSP violations or errors', async () => {
  const page = await browser.newPage();
  try {
    const problems = await watch(page);
    await page.goto(`${origin}/story.html`);
    await page.waitForURL(`${origin}/index.html#how`, { timeout: 10_000 });
    assert.deepEqual(problems, []);
    assert.deepEqual(await page.evaluate(() => /** @type {any} */ (window).__cspViolations), [],
      'securitypolicyviolation events');
  } finally {
    await page.close();
  }
});

test('/index.html#compare lands on the speed section', async () => {
  const page = await browser.newPage();
  try {
    const problems = await watch(page);
    await page.goto(`${origin}/index.html#compare`);
    await page.waitForFunction(() => location.hash === '#speed', null, { timeout: 10_000 });
    const top = await page.evaluate(() => document.getElementById('speed')?.getBoundingClientRect().top ?? Infinity);
    // The top edge may sit under the bar; within 400 px of the top of the window counts as landed.
    assert.ok(Math.abs(top) < 400, `the speed section is ${top} px from the top of the window`);
    assert.deepEqual(problems, []);
    assert.deepEqual(await page.evaluate(() => /** @type {any} */ (window).__cspViolations), [],
      'securitypolicyviolation events');
  } finally {
    await page.close();
  }
});

test('/index.html starts on WebGPU, runs, and reports a bad statement', async () => {
  await smoke('/index.html', /WebGPU/);
});

test('/index.html?cpu starts on the CPU engine, runs, and reports a bad statement', async () => {
  await smoke('/index.html?cpu', /CPU \(\?cpu\)/);
});
