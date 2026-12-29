// @ts-check
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { chapterProgress, doublingCopy, doublingQubits, partnerCopy, sceneForScroll } from '../src/ui/chapters.js';

const SECTIONS = {
  hero: { top: 0, h: 800 },
  doubling: { top: 800, h: 3040 },
  pairs: { top: 3840, h: 1760 },
  open: { top: 5600, h: 1440 },
  pale: { top: 7040, h: 1200 },
};

test('doubling counts 0..28, caps the cube at 17, and computes memory via stateBytes', () => {
  assert.equal(doublingQubits(0, 28, 17), 0);
  assert.equal(doublingQubits(0.73, 28, 17), 17);
  assert.equal(doublingQubits(1, 28, 17), 28);
  assert.equal(doublingQubits(0.1, 28, 17, true), 28);

  const zero = doublingCopy(0, 17, 28);
  assert.equal(zero.qubitsLabel, '0 qubits');
  assert.equal(zero.countText, '1');
  assert.equal(zero.bytesText, '8 B at single precision');
  assert.equal(zero.cubeQubits, 0);

  const one = doublingCopy(1, 17, 28);
  assert.equal(one.qubitsLabel, '1 qubit');
  assert.equal(one.bytesText, '16 B at single precision');

  const high = doublingCopy(28, 17, 28);
  assert.equal(high.cubeQubits, 17);
  assert.equal(high.countText, '268,435,456');
  assert.equal(high.bytesText, '2 GiB at single precision');
  assert.match(high.noteText, /not drawn/);
  assert.match(high.noteText, /28/);
});

test('partnerCopy computes stride, memory distance, pairs, and live announcement for any qubit cap', () => {
  const gpu = partnerCopy(5, 17);
  assert.equal(gpu.strideText, '32');
  assert.equal(gpu.bytesText, '256 B');
  assert.equal(gpu.pairsText, '65,536');
  assert.match(gpu.announcement, /qubit 5.*32.*256 B.*65,536/);

  const cpu = partnerCopy(20, 16);
  assert.equal(cpu.k, 15);
  assert.equal(cpu.maxK, 15);
  assert.equal(cpu.strideText, '32,768');
  assert.equal(cpu.bytesText, '256 KiB');
  assert.equal(cpu.pairsText, '32,768');
});

test('sceneForScroll maps hero, chapters, open slit, pale half, and reduced motion deterministically', () => {
  assert.equal(chapterProgress(800, 3040, 800, 800), 0);
  assert.equal(chapterProgress(800, 3040, 800, 3040), 1);

  const hero = sceneForScroll({ scrollY: 0, viewH: 800, reduced: false, sections: SECTIONS, fieldQubits: 17, maxDoublingQubits: 28, k: 5 });
  assert.equal(hero.mode, 'hero');
  assert.equal(hero.gates, 1);
  assert.equal(hero.paleBar, false);

  const ch1 = sceneForScroll({ scrollY: 3040, viewH: 800, reduced: false, sections: SECTIONS, fieldQubits: 17, maxDoublingQubits: 28, k: 5 });
  assert.equal(ch1.mode, 'doubling');
  assert.equal(ch1.gates, 0);
  assert.equal(ch1.wires, 28);
  assert.equal(ch1.cubeQubits, 17);

  const ch2 = sceneForScroll({ scrollY: 4200, viewH: 800, reduced: false, sections: SECTIONS, fieldQubits: 17, maxDoublingQubits: 28, k: 9 });
  assert.equal(ch2.mode, 'pairs');
  assert.equal(ch2.target, 9);
  assert.equal(ch2.gates, 0);

  const end = sceneForScroll({ scrollY: 7500, viewH: 800, reduced: false, sections: SECTIONS, fieldQubits: 17, maxDoublingQubits: 28, k: 9 });
  assert.equal(end.mode, 'pale');
  assert.equal(end.paleActive, true);
  assert.equal(end.paleBar, true);
  assert.equal(end.light, 1);

  const still = sceneForScroll({ scrollY: 1200, viewH: 800, reduced: true, sections: SECTIONS, fieldQubits: 17, maxDoublingQubits: 28, k: 5 });
  assert.equal(still.mode, 'doubling');
  assert.equal(still.shownQubits, 28);
  assert.equal(still.wires, 28);
  assert.equal(still.cubeQubits, 17);
  assert.equal(still.light, 0);
});
