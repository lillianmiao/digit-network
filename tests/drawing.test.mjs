// Checks how docs/drawing.js scales strokes to a standard size.

import assert from "node:assert/strict";
import test from "node:test";

import { drawCurves, standardView } from "../docs/drawing.js";

/** Turn [x, y] points into the curves that a stroke through them would leave. */
const curvesThrough = (points) => points.map(([x, y]) => {
  const point = { x, y };
  return { from: point, control: point, to: point };
});

test("a drawing of any size is scaled to the standard size around its middle", () => {
  // The line is 348 pixels long. A 52-pixel brush then makes the digit 400 tall.
  assert.deepEqual(standardView(curvesThrough([[100, 50], [130, 398]]), 560, 560),
    { scale: 1, x: 115, y: 224 });
  assert.deepEqual(standardView(curvesThrough([[300, 200], [315, 374]]), 560, 560),
    { scale: 2, x: 307.5, y: 287 });
});

test("a dot is not blown up", () => {
  const dot = standardView(curvesThrough([[200, 200], [201, 202]]), 560, 560);
  assert.equal(dot.scale, 348 / 48);
});

test("points outside the canvas are counted at its edge", () => {
  const { x, y } = standardView(curvesThrough([[400, 300], [900, 300], [400, -80]]), 560, 560);
  assert.deepEqual([x, y], [480, 150]);
});

test("separate strokes are not joined", () => {
  const calls = [];
  const context = new Proxy({}, {
    get: (_, name) => (...values) => calls.push([name, ...values]),
    set: () => true,
  });
  const [a, b, c, d, e] = [0, 1, 2, 3, 4].map((i) => ({ x: i, y: 0 }));
  drawCurves(context, [
    { from: a, control: a, to: b }, { from: b, control: b, to: c }, { from: d, control: d, to: e },
  ], 10);
  assert.deepEqual(calls.filter(([name]) => name === "moveTo"), [["moveTo", 0, 0], ["moveTo", 3, 0]]);
});
