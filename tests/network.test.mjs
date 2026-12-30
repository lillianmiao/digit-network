// Checks that docs/network.js gives the same answers as src/network.py.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import { indexOfMax, parseNetwork, predict, softmax } from "../docs/network.js";
import { loadSavedNetwork } from "./helpers.mjs";

test("matches Python's probabilities on validation images", (t) => {
  const samples = JSON.parse(readFileSync(new URL("validation_samples.json", import.meta.url)));
  const images = Buffer.from(samples.images, "base64");
  const network = loadSavedNetwork();
  assert.ok(samples.count >= 100);

  let largest = 0;
  for (let n = 0; n < samples.count; n++) {
    const pixels = Float32Array.from(images.subarray(n * 784, (n + 1) * 784), (v) => v / 255);
    const actual = predict(network, pixels);
    const expected = samples.probabilities[n];
    assert.equal(actual.length, 10);
    assert.equal(indexOfMax(actual), indexOfMax(expected), `image ${n}`);
    expected.forEach((p, k) => { largest = Math.max(largest, Math.abs(p - actual[k])); });
  }
  t.diagnostic(`largest difference over ${samples.count} images: ${largest.toExponential(2)}`);
  assert.ok(largest < 1e-4);
});

test("parses arrays in order and rejects a file of the wrong size", () => {
  const layout = { arrays: [{ name: "a", shape: [2, 1] }, { name: "b", shape: [1] }] };
  const view = new DataView(new ArrayBuffer(12));
  [1.5, -2, 3].forEach((value, i) => view.setFloat32(i * 4, value, true));
  const parsed = parseNetwork(layout, view.buffer);
  assert.deepEqual([...parsed.a.values], [1.5, -2]);
  assert.deepEqual([...parsed.b.values], [3]);
  assert.throws(() => parseNetwork(layout, new ArrayBuffer(16)), /wrong size/);
});

test("softmax stays finite for very large scores", () => {
  assert.deepEqual(softmax([1e4, -1e4, -1e4]), [1, 0, 0]);
  assert.deepEqual(softmax([1e4, 1e4]), [0.5, 0.5]);
});
