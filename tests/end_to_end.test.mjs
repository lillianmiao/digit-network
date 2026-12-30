// Runs enlarged, off-center validation digits through the whole demo.
// The images come from data/validation.bin, which python -m src.export_web writes.

import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import test from "node:test";

import { indexOfMax, predict } from "../docs/network.js";
import { findInkBox, prepareDrawing } from "../docs/preprocess.js";
import { CANVAS_SIZE, loadSavedNetwork } from "./helpers.mjs";

const DATA = new URL("../data/validation.bin", import.meta.url);
const TOTAL = 10_000;
const COUNT = Number(process.env.IMAGES ?? 2_000);
const PYTHON_ACCURACY = 0.9805;
const ZOOM = CANVAS_SIZE / 28;

/** Return a repeatable random number generator with values from 0 to 1. */
function seededRandom(seed) {
  return () => {
    seed = (seed * 1103515245 + 12345) % 2 ** 31;
    return seed / 2 ** 31;
  };
}

/** Enlarge a 28x28 image smoothly to canvas size, moved by (moveX, moveY). */
function enlarge(image, moveX, moveY) {
  const ink = new Float32Array(CANVAS_SIZE * CANVAS_SIZE);
  const at = (x, y) => (x < 0 || y < 0 || x > 27 || y > 27 ? 0 : image[y * 28 + x]);
  for (let y = 0; y < CANVAS_SIZE; y++) {
    const v = (y - moveY + 0.5) / ZOOM - 0.5;
    const [y0, fy] = [Math.floor(v), v - Math.floor(v)];
    for (let x = 0; x < CANVAS_SIZE; x++) {
      const u = (x - moveX + 0.5) / ZOOM - 0.5;
      const [x0, fx] = [Math.floor(u), u - Math.floor(u)];
      ink[y * CANVAS_SIZE + x] = (1 - fy) * ((1 - fx) * at(x0, y0) + fx * at(x0 + 1, y0))
        + fy * ((1 - fx) * at(x0, y0 + 1) + fx * at(x0 + 1, y0 + 1));
    }
  }
  return ink;
}

test("enlarged, off-center digits are read almost as well as the originals", {
  skip: !existsSync(DATA) && "run python -m src.export_web first",
}, (t) => {
  const data = readFileSync(DATA);
  const network = loadSavedNetwork();
  const random = seededRandom(1);
  // Pick a move that leaves half an image pixel of blur inside the canvas.
  const pickMove = (start, length) => {
    const lowest = -(start - 0.5) * ZOOM;
    const highest = (28 - start - length - 0.5) * ZOOM;
    return Math.round(lowest + random() * (highest - lowest));
  };

  let originalCorrect = 0, demoCorrect = 0, moved = 0;
  for (let n = 0; n < COUNT; n++) {
    const image = Float32Array.from(data.subarray(n * 784, (n + 1) * 784), (v) => v / 255);
    const label = data[TOTAL * 784 + n];
    const box = findInkBox(image, 28, 28);
    const [moveX, moveY] = [pickMove(box.left, box.width), pickMove(box.top, box.height)];
    const prepared = prepareDrawing(enlarge(image, moveX, moveY), CANVAS_SIZE, CANVAS_SIZE);
    originalCorrect += indexOfMax(predict(network, image)) === label;
    demoCorrect += indexOfMax(predict(network, prepared)) === label;
    moved += Math.hypot(moveX, moveY) / ZOOM;
  }
  const percent = (count) => `${((100 * count) / COUNT).toFixed(2)}%`;
  t.diagnostic(`${COUNT} images, moved ${(moved / COUNT).toFixed(1)} pixels on average (28x28 scale)`);
  t.diagnostic(`original images ${percent(originalCorrect)}, through the demo ${percent(demoCorrect)}`);
  assert.ok(demoCorrect / COUNT > PYTHON_ACCURACY - 0.02);
});
