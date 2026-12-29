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

test('speed chart visitor markers are distinct, figure.legend is named, and phone text is at least 11 px', async () => {
  const page = await browser.newPage({ viewport: { width: 390, height: 844 } });
  try {
    const problems = await watch(page);
    await page.goto(`${origin}/index.html?cpu`);
    await page.waitForFunction(() => (
      Boolean(document.querySelector('#speed-chart .speed-axis-label'))
      && Boolean(document.querySelector('#fusion-strip svg .speed-axis-label'))
    ), null, { timeout: FIRST_RUN_MS });

    const phone = await page.evaluate(() => {
      const fig = document.querySelector('figure.legend');
      const labelledBy = fig?.getAttribute('aria-labelledby');
      const legendName = fig?.getAttribute('aria-label')
        || (labelledBy ? document.getElementById(labelledBy)?.textContent?.trim() : '')
        || '';

      const axisTextPx = (/** @type {Element | null} */ svg) => {
        if (!svg) return 0;
        const vb = (svg.getAttribute('viewBox') || '').trim().split(/\s+/).map(Number);
        const vbW = vb[2] || 0;
        const text = svg.querySelector('.speed-axis-label');
        if (!vbW || !text) return 0;
        return parseFloat(getComputedStyle(text).fontSize) * (svg.getBoundingClientRect().width / vbW);
      };

      return {
        legendName,
        chartAxisPx: axisTextPx(document.getElementById('speed-chart')),
        fusionAxisPx: axisTextPx(document.querySelector('#fusion-strip svg')),
        pageOverflowsX: document.documentElement.scrollWidth > window.innerWidth + 1,
      };
    });

    assert.ok(phone.legendName.length > 0, 'figure.legend has no accessible name');
    assert.ok(phone.chartAxisPx >= 11, `speed chart axis text ${phone.chartAxisPx.toFixed(2)} px is below 11 px`);
    assert.ok(phone.fusionAxisPx >= 11, `fusion strip text ${phone.fusionAxisPx.toFixed(2)} px is below 11 px`);
    assert.equal(phone.pageOverflowsX, false, 'page scrolls sideways at 390 px wide');

    const chart = await page.evaluate(async () => {
      const { cudaUnfusedSeries, renderSpeedChart } = await import('/src/ui/speed.js');
      const svg = /** @type {SVGElement} */ (/** @type {unknown} */ (document.getElementById('speed-chart')));
      const cuda = cudaUnfusedSeries();
      const user = cuda.map((s) => ({
        id: s.id,
        label: s.label,
        points: s.points.slice(0, 2).map((p) => ({ n: p.n, ms: p.ms * 2 })),
      }));
      renderSpeedChart(svg, { cuda, user, compact: false, adapter: 'Test GPU' });
      const userMarkers = [...svg.querySelectorAll('.speed-marker-user')];
      const sig = (/** @type {Element} */ el) => (
        el.tagName === 'polygon'
          ? `polygon:${(el.getAttribute('points') || '').trim().split(/\s+/).length}`
          : el.tagName
      );
      const wideShapes = [...new Set(userMarkers.map(sig))];
      const wideLabels = [...svg.querySelectorAll('.speed-series-label-user')].map((el) => el.textContent || '');
      renderSpeedChart(svg, { cuda, user, compact: true, adapter: 'Test GPU' });
      const compactLabels = svg.querySelectorAll('.speed-series-label-user').length;
      return { wideShapes, wideLabels, compactLabels };
    });

    assert.equal(chart.wideShapes.length, 4, `expected 4 distinct visitor marker shapes, got ${chart.wideShapes.join(', ')}`);
    assert.equal(chart.wideLabels.length, 4, 'expected 4 visitor end labels on wide chart');
    assert.equal(chart.compactLabels, 0, 'compact chart should omit visitor end labels');
    assert.deepEqual(problems, []);
    assert.deepEqual(await page.evaluate(() => /** @type {any} */ (window).__cspViolations), [],
      'securitypolicyviolation events');
  } finally {
    await page.close();
  }
});
