import assert from "node:assert/strict";
import {WebGpuResidentRijEngine} from "./webgpu-rij.mjs";

/** Minimal mock WebGPU device handle with pushErrorScope / popErrorScope injection
 * to verify out-of-memory and validation error capture in WebGpuResidentRijEngine. */
function makeErrorScopeMockHandle({failOnBufferLabel = null, failOnSubmitCount = 0} = {}) {
  const scopeStack = [];
  let submitCount = 0;
  let destroyedBuffers = 0;

  const recordError = (type, message) => {
    for (let i = scopeStack.length - 1; i >= 0; --i) {
      if (scopeStack[i].filter === type && !scopeStack[i].error) {
        scopeStack[i].error = {message};
        return;
      }
    }
  };

  const device = {
    pushErrorScope(filter) {
      scopeStack.push({filter, error: null});
    },
    async popErrorScope() {
      const top = scopeStack.pop();
      return top?.error ?? null;
    },
    createBuffer({label, size}) {
      if (failOnBufferLabel && label === failOnBufferLabel) {
        recordError("out-of-memory", `OOM allocating ${label}`);
      }
      const data = new ArrayBuffer(Math.max(4, size));
      return {
        label,
        size,
        async mapAsync() {},
        getMappedRange(off = 0, len = data.byteLength) { return data.slice(off, off + len); },
        unmap() {},
        destroy() { destroyedBuffers += 1; },
      };
    },
    createShaderModule() { return {}; },
    createComputePipeline() { return {getBindGroupLayout: () => ({})}; },
    createBindGroup() { return {}; },
    createCommandEncoder() {
      return {
        beginComputePass() {
          return {setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, end() {}};
        },
        copyBufferToBuffer() {},
        clearBuffer() {},
        finish() { return {}; },
      };
    },
    queue: {
      writeBuffer() {},
      submit() {
        submitCount += 1;
        if (failOnSubmitCount > 0 && submitCount === failOnSubmitCount) {
          recordError("validation", `Validation failure on submit #${submitCount}`);
        }
      },
      async onSubmittedWorkDone() {},
    },
  };

  return {
    device,
    lost: false,
    limits: {
      maxStorageBufferBindingSize: 64 * 1024,
      maxBufferSize: 64 * 1024,
      maxComputeWorkgroupsPerDimension: 65535,
    },
    get destroyedBuffers() { return destroyedBuffers; },
  };
}

// 1. OOM during prepare() (e.g. rij-r-ds allocation) is captured by verifyPendingErrors() and state can be released.
{
  const handle = makeErrorScopeMockHandle({failOnBufferLabel: "rij-r-ds"});
  const eng = new WebGpuResidentRijEngine(handle, {maxVramBytes: 64 * 1024});
  const prep = eng.prepare(8, 4, 8, new Float32Array(2 * 4 * 4));
  assert.equal(prep.ok, true);
  const err = await eng.verifyPendingErrors();
  assert.ok(err && /OOM allocating rij-r-ds/.test(err.message), `Expected OOM error, got ${err}`);
  eng.release();
  assert.equal(eng.state, null);
  assert.ok(handle.destroyedBuffers > 0, "release() must destroy partially allocated buffers");
}

// 2. Validation error during chunk upload causes finishUpload() to reject and release partial state.
{
  const handle = makeErrorScopeMockHandle({failOnSubmitCount: 1});
  const eng = new WebGpuResidentRijEngine(handle, {maxVramBytes: 64 * 1024});
  const prep = eng.prepare(8, 4, 8, new Float32Array(2 * 4 * 4));
  assert.equal(prep.ok, true);
  assert.equal(await eng.verifyPendingErrors(), null);
  eng.uploadChunkDs(0, 8, new Float32Array(2 * 8 * 4));
  await assert.rejects(() => eng.finishUpload(), /Validation failure on submit #1/);
  assert.equal(eng.state, null, "finishUpload() must release partial state on GPU error");
}

// 3. Validation error during evalContract() rejects and releases state before returning stale readback.
{
  const handle = makeErrorScopeMockHandle({failOnSubmitCount: 2});
  const eng = new WebGpuResidentRijEngine(handle, {maxVramBytes: 64 * 1024});
  eng.prepare(8, 4, 8, new Float32Array(2 * 4 * 4));
  assert.equal(await eng.verifyPendingErrors(), null);
  eng.uploadChunkDs(0, 8, new Float32Array(2 * 8 * 4));
  await eng.finishUpload();
  await assert.rejects(() => eng.evalContract(new Float32Array(8)), /Validation failure on submit #2/);
  assert.equal(eng.state, null, "evalContract() must release state on GPU error");
}

// 4. Clean error-scope lifecycle succeeds without false errors.
{
  const handle = makeErrorScopeMockHandle();
  const eng = new WebGpuResidentRijEngine(handle, {maxVramBytes: 64 * 1024});
  const prep = eng.prepare(8, 4, 8, new Float32Array(2 * 4 * 4));
  assert.equal(prep.ok, true);
  assert.equal(await eng.verifyPendingErrors(), null);
  eng.uploadChunkDs(0, 8, new Float32Array(2 * 8 * 4));
  await eng.finishUpload();
  const res = await eng.evalContract(new Float32Array(8));
  assert.equal(res.jPairF32.length, 8);
  eng.destroy();
}

console.log("webgpu-rij-unit-test passed");
