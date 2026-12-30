// @ts-check
// createWebGpuEngine() against a stand-in navigator.gpu: what happens before any engine exists.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createWebGpuEngine } from '../src/engine/webgpu.js';

test('a failed pipeline creation destroys the device and rethrows', async () => {
  let destroyed = 0;
  const device = {
    features: new Set(),
    lost: new Promise(() => {}),
    limits: {
      maxStorageBufferBindingSize: 2 ** 27, maxBufferSize: 2 ** 28,
      maxComputeWorkgroupsPerDimension: 65535, minUniformBufferOffsetAlignment: 256,
    },
    createBindGroupLayout: () => ({}),
    createShaderModule: () => ({}),
    createPipelineLayout: () => ({}),
    createComputePipelineAsync: () => Promise.reject(new Error('pipeline failed')),
    destroy: () => { destroyed++; },
  };
  const adapter = { features: new Set(), limits: device.limits, info: {}, requestDevice: async () => device };
  Object.defineProperty(globalThis.navigator, 'gpu', { configurable: true, value: { requestAdapter: async () => adapter } });
  Object.assign(globalThis, { GPUShaderStage: { COMPUTE: 4 } });
  await assert.rejects(createWebGpuEngine(), /pipeline failed/);
  assert.equal(destroyed, 1);
});
