// @ts-check
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createCpuEngine } from '../src/engine/cpu.js';
import { withFieldPaused } from '../src/ui/runner.js';

function makeFakeField() {
  /** @type {string[]} */
  const events = [];
  let paused = false;
  return {
    events,
    get paused() {
      return paused;
    },
    pause() {
      paused = true;
      events.push('pause');
    },
    resume() {
      paused = false;
      events.push('resume');
    },
  };
}

test('withFieldPaused keeps the field paused for the whole of a benchmark', async () => {
  const engine = createCpuEngine();
  const field = makeFakeField();
  const parsed = engine.parse('OPENQASM 2.0;\nqreg q[3];\nh q[0];\ncx q[0], q[1];\ncx q[1], q[2];\n');
  assert.ok(parsed.circuit);
  const circuit = parsed.circuit;

  /** @type {boolean[]} */
  const pausedDuringProgress = [];
  const result = await withFieldPaused(field, () =>
    engine.benchmark(circuit, {
      reps: 4,
      warmup: 2,
      onProgress() {
        pausedDuringProgress.push(field.paused);
        field.events.push('progress');
      },
    }),
  );

  assert.equal(result.reps, 4);
  assert.equal(pausedDuringProgress.length, 6);
  assert.ok(pausedDuringProgress.every(Boolean), 'field must stay paused during every warm-up and timed rep');
  assert.equal(field.paused, false);
  assert.equal(field.events[0], 'pause');
  assert.equal(field.events.at(-1), 'resume');
});

test('withFieldPaused resumes the field on abort and on error, and tolerates null field', async () => {
  const engine = createCpuEngine();
  const field = makeFakeField();
  const parsed = engine.parse('OPENQASM 2.0;\nqreg q[2];\nh q[0];\n');
  assert.ok(parsed.circuit);
  const circuit = parsed.circuit;

  const controller = new AbortController();
  await assert.rejects(
    withFieldPaused(field, () =>
      engine.benchmark(circuit, {
        reps: 5,
        warmup: 0,
        signal: controller.signal,
        onProgress() {
          assert.equal(field.paused, true);
          controller.abort();
        },
      }),
    ),
    { name: 'AbortError' },
  );
  assert.equal(field.paused, false);
  assert.equal(field.events[0], 'pause');
  assert.equal(field.events.at(-1), 'resume');

  await assert.rejects(
    withFieldPaused(field, async () => {
      assert.equal(field.paused, true);
      throw new Error('boom');
    }),
    { message: 'boom' },
  );
  assert.equal(field.paused, false);

  const value = await withFieldPaused(null, async () => 42);
  assert.equal(value, 42);
});
