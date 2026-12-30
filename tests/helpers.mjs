// Shared by the JavaScript tests.

import { readFileSync } from "node:fs";

import { parseNetwork } from "../docs/network.js";

export const CANVAS_SIZE = 560; // the size used in docs/app.js

/** Load the exported weights from disk. */
export function loadSavedNetwork() {
  const read = (name) => readFileSync(new URL(`../docs/${name}`, import.meta.url));
  const weights = read("weights.bin");
  const buffer = weights.buffer.slice(
    weights.byteOffset, weights.byteOffset + weights.byteLength);
  return parseNetwork(JSON.parse(read("weights.json")), buffer);
}

/** Return a canvas-sized drawing with ink wherever `isInk(x, y)` is true. */
export function draw(isInk) {
  const ink = new Float32Array(CANVAS_SIZE * CANVAS_SIZE);
  for (let y = 0; y < CANVAS_SIZE; y++) {
    for (let x = 0; x < CANVAS_SIZE; x++) {
      if (isInk(x, y)) ink[y * CANVAS_SIZE + x] = 1;
    }
  }
  return ink;
}
