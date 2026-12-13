// @ts-check
// Shared launch code for the browser tests: serve web/ on a local port and start headless Chromium.
//
// Environment:
//   QSIM_BROWSER_CHANNEL  Playwright channel: 'chromium' (Playwright's own build), 'chrome' or 'msedge';
//                         unset, the first of these that launches
//   QSIM_SWIFTSHADER=1    force Chrome's SwiftShader software adapter (what CI uses)

import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { extname, join, normalize, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright';

const WEB_ROOT = fileURLToPath(new URL('../../', import.meta.url));
const TYPES = { '.js': 'text/javascript', '.html': 'text/html', '.css': 'text/css', '.json': 'application/json' };

/** Serve web/ on a free local port. @returns {Promise<{ server: import('node:http').Server, origin: string }>} */
export async function startServer() {
  const server = createServer(async (req, res) => {
    const path = normalize(join(WEB_ROOT, decodeURIComponent(new URL(req.url ?? '/', 'http://x').pathname)));
    if (!path.startsWith(WEB_ROOT) || path.includes(`${sep}node_modules${sep}`)) {
      res.writeHead(403).end();
      return;
    }
    try {
      const body = await readFile(path);
      res.writeHead(200, { 'content-type': TYPES[/** @type {keyof TYPES} */ (extname(path))] ?? 'application/octet-stream' });
      res.end(body);
    } catch {
      res.writeHead(404).end();
    }
  });
  await new Promise((resolve) => server.listen(0, '127.0.0.1', () => resolve(undefined)));
  const address = server.address();
  const port = typeof address === 'object' && address ? address.port : 0;
  return { server, origin: `http://127.0.0.1:${port}` };
}

/** Launch headless Chromium with WebGPU enabled. @returns {Promise<import('playwright').Browser>} */
export async function launchBrowser() {
  const args = ['--enable-unsafe-webgpu'];
  if (process.platform === 'linux') args.push('--enable-features=Vulkan');
  if (process.env.QSIM_SWIFTSHADER === '1')
    args.push('--use-webgpu-adapter=swiftshader', '--use-vulkan=swiftshader', '--use-angle=swiftshader');
  // Without a channel set, use Playwright's Chromium, else an installed Chrome or Edge.
  const channels = process.env.QSIM_BROWSER_CHANNEL ? [process.env.QSIM_BROWSER_CHANNEL]
    : ['chromium', 'chrome', 'msedge'];
  for (const channel of channels) {
    try {
      const browser = await chromium.launch({ channel, args });
      console.log(`browser: ${channel} ${browser.version()}`);
      return browser;
    } catch (err) {
      if (channel === channels[channels.length - 1]) throw err;
    }
  }
  throw new Error('no browser channel to try');
}
