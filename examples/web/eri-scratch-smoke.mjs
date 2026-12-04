import assert from "node:assert/strict";
import {openEriScratch} from "./eri-scratch.mjs";

const backing = new Uint8Array(8);
let shortRead = false, quotaExceeded = false, truncations = 0, closes = 0;
const handle = {
  truncate(size) { assert.equal(size, 0); backing.fill(0); ++truncations; },
  close() { ++closes; },
  read(bytes, {at}) {
    if (shortRead) return 1;
    bytes.set(backing.subarray(at, at + bytes.length));
    return bytes.length;
  },
  write(bytes, {at}) {
    if (quotaExceeded) throw new Error("Quota exceeded");
    backing.set(bytes, at);
    return bytes.length;
  },
};
const storage = {
  async getDirectory() {
    return {async getFileHandle(name, options) {
      assert.match(name, /generativeqc-eri-scratch/);
      assert.deepEqual(options, {create: true});
      return {async createSyncAccessHandle() { return handle; }};
    }};
  },
};
assert.equal(await openEriScratch({}), null);
assert.equal(await openEriScratch({async getDirectory() { throw new Error("Denied"); }}), null);
const scratch = await openEriScratch(storage);
const bytes = new Uint8Array([4, 5, 6]);
const received = new Uint8Array(3);
assert.equal(scratch.transfer(false, bytes, 2), 0);
assert.equal(scratch.lease(true), 1);
assert.equal(scratch.lease(true), 0);
assert.equal(scratch.transfer(false, bytes, 2), 1);
assert.equal(scratch.transfer(true, received, 2), 1);
assert.deepEqual(received, bytes);
assert.deepEqual(scratch.stats, {writtenBytes: 3, readBytes: 3, failures: 0});
if (typeof SharedArrayBuffer === "function") {
  const sharedWrite = new Uint8Array(new SharedArrayBuffer(3));
  sharedWrite.set([7, 8, 9]);
  const sharedRead = new Uint8Array(new SharedArrayBuffer(3));
  assert.equal(scratch.transfer(false, sharedWrite, 5), 1);
  assert.equal(scratch.transfer(true, sharedRead, 5), 1);
  assert.deepEqual(Array.from(sharedRead), [7, 8, 9]);
  assert.deepEqual(scratch.stats, {writtenBytes: 6, readBytes: 6, failures: 0});
}
shortRead = quotaExceeded = true;
assert.equal(scratch.transfer(true, received, 2), 0);
assert.equal(scratch.transfer(false, bytes, 2), 0);
const expectedBytes = typeof SharedArrayBuffer === "function" ? 6 : 3;
assert.deepEqual(scratch.stats, {writtenBytes: expectedBytes, readBytes: expectedBytes, failures: 2});
scratch.close();
scratch.close();
assert.equal(scratch.lease(true), 0);
assert.equal(truncations, 2);
assert.equal(closes, 1);
console.log("OPFS scratch lifecycle and failure smoke passed");
