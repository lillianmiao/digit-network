// Checks how docs/preprocess.js scales and centers drawings.

import assert from "node:assert/strict";
import test from "node:test";

import { indexOfMax, predict } from "../docs/network.js";
import { findInkBox, prepareDrawing } from "../docs/preprocess.js";
import { CANVAS_SIZE, draw, loadSavedNetwork } from "./helpers.mjs";

const rectangle = (left, top, width, height) => draw(
  (x, y) => x >= left && x < left + width && y >= top && y < top + height);
const prepare = (ink) => prepareDrawing(ink, CANVAS_SIZE, CANVAS_SIZE);
const sum = (values) => values.reduce((a, b) => a + b, 0);

/** Return the size of the ink and its center of mass in a 28x28 image. */
function measure(image) {
  const box = findInkBox(image, 28, 28);
  const mass = sum(image);
  const x = sum(image.map((v, i) => v * (i % 28))) / mass;
  const y = sum(image.map((v, i) => v * Math.floor(i / 28))) / mass;
  return { ...box, x, y };
}

/** Check that the ink after scaling is what the change in area predicts. */
function assertNoInkLost(ink, image) {
  const box = findInkBox(ink, CANVAS_SIZE, CANVAS_SIZE);
  const scale = 20 / Math.max(box.width, box.height);
  const expected = sum(ink) * scale ** 2;
  assert.ok(Math.abs(sum(image) - expected) < 1e-3 * expected);
}

function assertCentered({ x, y }) {
  // Moving by whole pixels leaves the center within half a pixel of 14.
  assert.ok(Math.abs(x - 14) <= 0.501 && Math.abs(y - 14) <= 0.501, `center ${x}, ${y}`);
}

test("an empty drawing gives nothing", () => {
  assert.equal(prepare(draw(() => false)), null);
});

const shapes = {
  "a tiny drawing": { ink: rectangle(300, 200, 4, 6), width: 14, height: 20 },
  "a drawing in a corner": { ink: rectangle(0, 0, 200, 300), width: 14, height: 20 },
  "a drawing in the far corner": { ink: rectangle(360, 260, 200, 300), width: 14, height: 20 },
  "a thin 1": { ink: rectangle(270, 60, 10, 400), width: 1, height: 20 },
  "a wide shape": { ink: rectangle(20, 250, 500, 50), width: 20, height: 2 },
  "a full canvas": { ink: draw(() => true), width: 20, height: 20 },
};
for (const [name, { ink, width, height }] of Object.entries(shapes)) {
  test(`${name} is scaled to 20 pixels, centered and complete`, () => {
    const image = prepare(ink);
    const result = measure(image);
    assert.equal(image.length, 784);
    assert.ok(image.every((v) => v >= 0 && v <= 1));
    assert.deepEqual([result.width, result.height], [width, height]);
    assertCentered(result);
    assertNoInkLost(ink, image);
  });
}

test("a lopsided drawing keeps all its ink", () => {
  // Nearly all the ink is at the left end of a long thin line, so centering the
  // mass exactly would push the line over the right edge.
  const ink = draw((x, y) => (x < 100 && y >= 200 && y < 300) || (x < 500 && y === 250));
  const image = prepare(ink);
  assert.equal(measure(image).width, 20);
  assertNoInkLost(ink, image);
});

test("rows and columns are in the same order as Python", () => {
  // An L: the upright is on the left and the foot is at the bottom.
  const image = prepare(draw((x, y) => (
    x >= 200 && x < 400 && y >= 100 && y < 500 && (x < 240 || y >= 460))));
  const { left, top, width, height } = measure(image);
  const pixel = (row, column) => image[row * 28 + column];
  assert.ok(pixel(top, left) > 0.9 && pixel(top + height - 1, left + width - 1) > 0.9);
  assert.equal(pixel(top, left + width - 1), 0);
});

test("the same drawing gives the same result anywhere on the canvas", () => {
  const network = loadSavedNetwork();
  // A 7 made from a bar and a slanted stroke.
  const seven = (left, top) => draw((x, y) => {
    const [dx, dy] = [x - left, y - top];
    if (dx < 0 || dx >= 220 || dy < 0 || dy >= 300) return false;
    return dy < 40 || Math.abs(dx - (200 - dy * 0.45)) < 20;
  });
  const [first, ...others] = [[0, 0], [170, 130], [340, 260], [7, 253]].map(
    ([left, top]) => predict(network, prepare(seven(left, top))));
  assert.equal(indexOfMax(first), 7);
  for (const other of others) {
    other.forEach((p, k) => assert.ok(Math.abs(p - first[k]) < 1e-6));
  }
});
