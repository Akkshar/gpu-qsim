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

test('speed chart keeps text 11 to 14 px across widths, distinguishes all four visitor series, and avoids overlap', async () => {
  const page = await browser.newPage({ viewport: { width: 1366, height: 768 } });
  try {
    const problems = await watch(page);
    await page.goto(`${origin}/index.html?cpu`);
    await page.waitForFunction(() => {
      const log = document.getElementById('hero-log');
      const btn = /** @type {HTMLButtonElement | null} */ (document.getElementById('run-btn'));
      const text = log?.textContent ?? '';
      return text !== '' && text !== 'Starting…' && btn && !btn.disabled;
    }, null, { timeout: FIRST_RUN_MS });

    // Check every requested window width with the live ResizeObserver-driven chart.
    for (const vw of [390, 540, 700, 820, 860, 900, 1024, 1366]) {
      await page.setViewportSize({ width: vw, height: vw < 700 ? 844 : 768 });
      await page.waitForFunction(() => {
        const svg = /** @type {SVGSVGElement | null} */ (document.getElementById('speed-chart'));
        const box = svg?.parentElement;
        if (!svg || !box) return false;
        const raw = Math.round(box.clientWidth);
        const expected = raw > 0 ? Math.max(372, Math.min(960, raw)) : 960;
        return svg.viewBox.baseVal.width === expected;
      }, null, { timeout: 5000 });

      const metrics = await page.evaluate(() => {
        const measure = (/** @type {string} */ sel) => {
          const svg = /** @type {SVGSVGElement | null} */ (document.querySelector(sel));
          if (!svg) return { minPx: 0, maxPx: 0, count: 0, vbWidth: 0, renderedWidth: 0 };
          const renderedWidth = svg.getBoundingClientRect().width;
          const vbWidth = svg.viewBox.baseVal.width;
          const scale = renderedWidth / vbWidth;
          const sizes = [...svg.querySelectorAll('text')].map((t) => parseFloat(getComputedStyle(t).fontSize) * scale);
          return {
            minPx: sizes.length ? Math.min(...sizes) : 0,
            maxPx: sizes.length ? Math.max(...sizes) : 0,
            count: sizes.length,
            vbWidth,
            renderedWidth,
          };
        };
        return {
          scrollW: document.documentElement.scrollWidth,
          innerW: window.innerWidth,
          labels: document.querySelectorAll('#speed-chart .speed-series-label').length,
          fusion: measure('.fusion-strip-svg'),
          chart: measure('#speed-chart'),
        };
      });

      assert.ok(metrics.scrollW <= metrics.innerW, `window ${vw} px scrolled sideways: ${metrics.scrollW} > ${metrics.innerW}`);
      assert.ok(metrics.chart.vbWidth >= 372 && metrics.chart.vbWidth <= 960,
        `window ${vw} px chart viewBox width ${metrics.chart.vbWidth} outside 372..960`);
      assert.ok(Math.abs(metrics.chart.renderedWidth - metrics.chart.vbWidth) <= 2,
        `window ${vw} px chart stretched: rendered ${metrics.chart.renderedWidth} vs viewBox ${metrics.chart.vbWidth}`);
      assert.ok(metrics.chart.count > 0 && metrics.chart.minPx >= 11 && metrics.chart.maxPx <= 14,
        `window ${vw} px chart text out of range: ${metrics.chart.minPx.toFixed(2)}..${metrics.chart.maxPx.toFixed(2)} px`);
      if (metrics.chart.vbWidth < 700) {
        assert.equal(metrics.labels, 0, `window ${vw} px compact chart should omit inline series labels`);
      } else {
        assert.ok(metrics.labels > 0, `window ${vw} px wide chart should show inline series labels`);
      }
      if (vw === 390) {
        assert.ok(metrics.fusion.count > 0 && metrics.fusion.minPx >= 11,
          `fusion strip phone text too small: ${metrics.fusion.minPx} px`);
      }
    }

    // Check all four visitor series, label spacing, and clipping at 820, 860, and 1366 px.
    for (const vw of [820, 860, 1366]) {
      await page.setViewportSize({ width: vw, height: vw <= 820 ? 1180 : 768 });
      await page.waitForFunction(() => {
        const svg = /** @type {SVGSVGElement | null} */ (document.getElementById('speed-chart'));
        const box = svg?.parentElement;
        if (!svg || !box) return false;
        const raw = Math.round(box.clientWidth);
        const expected = raw > 0 ? Math.max(372, Math.min(960, raw)) : 960;
        return svg.viewBox.baseVal.width === expected;
      }, null, { timeout: 5000 });

      const result = await page.evaluate(async () => {
        const fig = document.querySelector('figure.legend');
        const labelledBy = fig?.getAttribute('aria-labelledby');
        const labelEl = labelledBy ? document.getElementById(labelledBy) : null;
        const legendName = (fig?.getAttribute('aria-label') || labelEl?.textContent || '').trim();

        const { cudaUnfusedSeries, userUnfusedSeries, renderSpeedChart, renderSpeedLegend } = await import('/src/ui/speed.js');
        const svg = /** @type {SVGSVGElement} */ (/** @type {unknown} */ (document.getElementById('speed-chart')));
        const box = svg.parentElement;
        const legend = /** @type {HTMLElement} */ (document.getElementById('speed-legend'));
        const note = document.getElementById('speed-chart-note')?.textContent ?? '';

        const cuda = cudaUnfusedSeries();
        const user = userUnfusedSeries([
          { family: 'layered', n: 16, fuse: 0, medianMs: 1.5, reps: 3 },
          { family: 'layered', n: 20, fuse: 0, medianMs: 12, reps: 3 },
          { family: 'layered', n: 24, fuse: 0, medianMs: 140, reps: 3 },
          { family: 'qft', n: 16, fuse: 0, medianMs: 1.1, reps: 3 },
          { family: 'qft', n: 20, fuse: 0, medianMs: 10, reps: 3 },
          { family: 'qft', n: 24, fuse: 0, medianMs: 130, reps: 3 },
          { family: 'qaoa', n: 16, fuse: 0, medianMs: 0.9, reps: 3 },
          { family: 'qaoa', n: 20, fuse: 0, medianMs: 9, reps: 3 },
          { family: 'qaoa', n: 24, fuse: 0, medianMs: 125, reps: 3 },
          { family: 'ghz', n: 16, fuse: 0, medianMs: 0.5, reps: 3 },
          { family: 'ghz', n: 20, fuse: 0, medianMs: 5, reps: 3 },
          { family: 'ghz', n: 24, fuse: 0, medianMs: 80, reps: 3 },
        ]);
        renderSpeedChart(svg, { cuda, user, width: box?.clientWidth ?? 0, adapter: 'Test GPU' });
        renderSpeedLegend(legend, cuda, true);

        const geomOf = (/** @type {Element} */ el) => {
          const tag = el.tagName.toLowerCase();
          if (tag === 'polygon') {
            const pts = (el.getAttribute('points') ?? '').trim().split(/\s+/).filter(Boolean).length;
            return `polygon:${pts}`;
          }
          return tag;
        };
        const userShapes = new Map();
        const cudaShapes = new Map();
        for (const el of svg.querySelectorAll('[data-series="user"][data-family]')) {
          if (el.tagName.toLowerCase() === 'polyline' || el.tagName.toLowerCase() === 'text') continue;
          userShapes.set(el.getAttribute('data-family'), { shape: el.getAttribute('data-shape'), geom: geomOf(el) });
        }
        for (const el of svg.querySelectorAll('[data-series="cuda"][data-family]')) {
          if (el.tagName.toLowerCase() === 'polyline' || el.tagName.toLowerCase() === 'text') continue;
          cudaShapes.set(el.getAttribute('data-family'), { shape: el.getAttribute('data-shape'), geom: geomOf(el) });
        }
        const userLabels = [...svg.querySelectorAll('.speed-series-label-user')].map((el) => {
          const cs = getComputedStyle(el);
          return { text: el.textContent ?? '', paintOrder: cs.paintOrder, stroke: cs.stroke };
        });
        const svgRect = svg.getBoundingClientRect();
        const allLabelRects = [...svg.querySelectorAll('.speed-series-label')].map((el) => ({
          text: el.textContent ?? '',
          r: el.getBoundingClientRect(),
        }));
        /** @type {string[]} */
        const overlaps = [];
        /** @type {string[]} */
        const clipped = [];
        for (let i = 0; i < allLabelRects.length; i++) {
          const a = allLabelRects[i];
          if (a.r.left < svgRect.left - 0.5 || a.r.right > svgRect.right + 0.5
            || a.r.top < svgRect.top - 0.5 || a.r.bottom > svgRect.bottom + 0.5) {
            clipped.push(`${a.text} clipped`);
          }
          for (let j = i + 1; j < allLabelRects.length; j++) {
            const b = allLabelRects[j];
            const hitX = a.r.left < b.r.right && b.r.left < a.r.right;
            const hitY = a.r.top < b.r.bottom && b.r.top < a.r.bottom;
            if (hitX && hitY) overlaps.push(`${a.text} overlaps ${b.text}`);
          }
        }
        return {
          legendName,
          note,
          legendText: legend.textContent ?? '',
          userShapes: Object.fromEntries(userShapes),
          cudaShapes: Object.fromEntries(cudaShapes),
          userLabels,
          overlaps,
          clipped,
        };
      });

      assert.ok(result.legendName.length > 0, 'figure.legend should have an accessible name');
      assert.deepEqual(Object.keys(result.userShapes).sort(), ['ghz', 'layered', 'qaoa', 'qft']);
      assert.equal(new Set(Object.values(result.userShapes).map((v) => v.shape)).size, 4, 'four visitor series need four marker shapes');
      assert.equal(new Set(Object.values(result.userShapes).map((v) => v.geom)).size, 4, 'four visitor markers need four distinct SVG geometries');
      for (const fam of ['ghz', 'layered', 'qaoa', 'qft']) {
        assert.equal(result.userShapes[fam].geom, result.cudaShapes[fam].geom, `${fam} visitor marker should match CUDA shape`);
      }
      assert.deepEqual(result.userLabels.map((l) => l.text).sort(), ['Yours: GHZ', 'Yours: Layered random', 'Yours: QAOA ring', 'Yours: QFT']);
      for (const lbl of result.userLabels) {
        assert.match(lbl.paintOrder, /stroke/, `${lbl.text} should use paint-order stroke for ground outline`);
        assert.notEqual(lbl.stroke, 'none', `${lbl.text} should have a ground-coloured stroke outline`);
      }
      assert.deepEqual(result.overlaps, [], `window ${vw} px series labels should not overlap`);
      assert.deepEqual(result.clipped, [], `window ${vw} px series labels should not be cut off`);
      assert.doesNotMatch(result.legendText, /hollow diamond/i);
      assert.match(result.legendText, /hollow shapes/i);
      assert.doesNotMatch(result.note, /hollow diamond/i);
      assert.match(result.note, /hollow shapes/i);
    }

    assert.deepEqual(problems, []);
    assert.deepEqual(await page.evaluate(() => /** @type {any} */ (window).__cspViolations), [],
      'securitypolicyviolation events');
  } finally {
    await page.close();
  }
});
