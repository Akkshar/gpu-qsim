// @ts-check
// Static security scan of the pages: web/index.html, web/story.html, web/style.css and everything under web/src.
// It keeps out the patterns the page's Content-Security-Policy (see index.html) would block or that
// get around it. The browser side is checked in gpu/page.test.js.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, readdirSync } from 'node:fs';
import { join, relative, sep } from 'node:path';
import { fileURLToPath } from 'node:url';

const webDir = fileURLToPath(new URL('..', import.meta.url));

/** @param {string} dir @returns {string[]} */
function walk(dir) {
  return readdirSync(dir, { withFileTypes: true }).flatMap((e) =>
    e.isDirectory() ? walk(join(dir, e.name)) : [join(dir, e.name)]);
}

const files = [join(webDir, 'index.html'), join(webDir, 'story.html'), join(webDir, 'style.css'), ...walk(join(webDir, 'src'))]
  .map((path) => ({ name: relative(webDir, path).split(sep).join('/'), text: readFileSync(path, 'utf8') }));

const isCode = (/** @type {string} */ name) => name.endsWith('.js');
const isMarkup = (/** @type {string} */ name) => name.endsWith('.html');

/** Drops comments from JS so a comment that names a banned API doesn't fail the scan. Line numbers are kept. */
function stripJsComments(/** @type {string} */ text) {
  return text
    .replace(/\/\*[\s\S]*?\*\//g, (m) => m.replace(/[^\n]/g, ' '))
    .replace(/(^|\s)\/\/.*$/gm, '$1');
}

/** @type {{ what: string, re: RegExp, in: (name: string) => boolean }[]} */
const BANNED = [
  { what: 'innerHTML', re: /\binnerHTML\b/, in: isCode },
  { what: 'outerHTML', re: /\bouterHTML\b/, in: isCode },
  { what: 'insertAdjacentHTML', re: /\binsertAdjacentHTML\b/, in: isCode },
  { what: 'document.write', re: /\bdocument\s*\.\s*write(ln)?\b/, in: isCode },
  // `eval(` as a call; `.eval(` is a method of the QASM expression class and a definition has a body after it.
  { what: 'eval', re: /(?<![.\w])eval\s*\((?![^)]*\)\s*\{)/, in: isCode },
  { what: 'new Function', re: /\bnew\s+Function\b|(?<![.\w])Function\s*\(/, in: isCode },
  { what: 'setTimeout/setInterval with a string', re: /\bset(Timeout|Interval)\s*\(\s*['"`]/, in: isCode },
  { what: "setAttribute('style'", re: /setAttribute\s*\(\s*['"`]style['"`]/i, in: isCode },
  { what: 'inline style= attribute', re: /\sstyle\s*=/i, in: isMarkup },
  { what: 'on*= event attribute', re: /\son[a-z]+\s*=/i, in: isMarkup },
  { what: 'inline style= in a template', re: /\sstyle\s*=\s*\\?["']/i, in: isCode },
  { what: 'on*= event attribute in a template', re: /<[a-z][^>]*\son[a-z]+\s*=/i, in: isCode },
];

for (const rule of BANNED) {
  test(`no ${rule.what} in web/`, () => {
    /** @type {string[]} */
    const hits = [];
    for (const { name, text } of files) {
      if (!rule.in(name)) continue;
      const body = isCode(name) ? stripJsComments(text) : text;
      body.split('\n').forEach((line, i) => { if (rule.re.test(line)) hits.push(`${name}:${i + 1}: ${line.trim()}`); });
    }
    assert.deepEqual(hits, []);
  });
}

const ALLOWED_URLS = [
  'https://github.com/Akkshar/gpu-qsim',
  'https://developer.mozilla.org/',
];

// Identifiers rather than origins: nothing is requested from them. They match the whole URL, not a prefix.
const ALLOWED_NAMESPACES = [
  'http://www.w3.org/2000/svg', // for document.createElementNS in web/src/ui/charts.js
];

/** @param {string} url */
const isAllowedUrl = (url) => ALLOWED_NAMESPACES.includes(url) || ALLOWED_URLS.some((ok) => url.startsWith(ok));

test('the SVG namespace is allowed only as an exact match', () => {
  assert.equal(isAllowedUrl('http://www.w3.org/2000/svg'), true);
  assert.equal(isAllowedUrl('http://www.w3.org/2000/svg/x'), false);
  assert.equal(isAllowedUrl('http://www.w3.org/'), false);
  assert.equal(isAllowedUrl('https://www.w3.org/2000/svg'), false);
});

test('URLs to other origins are limited to the allowlist', () => {
  /** @type {string[]} */
  const hits = [];
  for (const { name, text } of files) {
    const body = isCode(name) ? stripJsComments(text) : text;
    body.split('\n').forEach((line, i) => {
      // Protocol-relative URLs (//host/...) in markup and CSS count too.
      const urls = line.match(/(?:\b[a-z][a-z0-9+.-]*:)?\/\/[^\s'"`)<>]+/gi) ?? [];
      for (const url of urls) {
        if (/^(?:https?|wss?|ftp):\/\//i.test(url) || (url.startsWith('//') && !isCode(name))) {
          if (!isAllowedUrl(url)) hits.push(`${name}:${i + 1}: ${url}`);
        }
      }
    });
  }
  assert.deepEqual(hits, []);
});
