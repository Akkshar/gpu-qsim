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
