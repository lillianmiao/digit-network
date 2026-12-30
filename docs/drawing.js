// Drawing with a mouse, finger or stylus on a canvas.

// Strokes in MNIST are about 2.6 pixels thick on a digit 20 pixels tall. A digit
// that fills the guide box is about 380 of the canvas's 560 pixels tall, so the
// matching brush is 2.6 / 20 * 380, or about 48.
const BRUSH_WIDTH = 48;
const INK_COLOR = "#14251b";

/**
 * Let the visitor draw on `canvas`.
 *
 * Calls `onDraw` whenever ink is added and `onEnd` after each stroke. Returns
 * functions to clear the canvas and to read its ink.
 */
export function createPad(canvas, { onDraw, onEnd }) {
  const context = canvas.getContext("2d", { willReadFrequently: true });
  let stroke = null; // the stroke being drawn: {pointerId, last, middle}

  /** Return where a pointer event happened, in canvas pixels. */
  function position(event) {
    const box = canvas.getBoundingClientRect();
    return {
      x: ((event.clientX - box.left) / box.width) * canvas.width,
      y: ((event.clientY - box.top) / box.height) * canvas.height,
    };
  }

  function startStroke(event) {
    if (stroke || event.button !== 0) return; // ignore extra fingers and right clicks
    event.preventDefault();
    // Capturing keeps the stroke going if it leaves the canvas and comes back.
    canvas.setPointerCapture(event.pointerId);
    const point = position(event);
    stroke = { pointerId: event.pointerId, last: point, middle: point };
    drawCurve(point, point, point); // a tap leaves a dot
    onDraw();
  }

  function continueStroke(event) {
    if (event.pointerId !== stroke?.pointerId) return;
    // Fast movement can bundle several points into one event.
    const bundled = event.getCoalescedEvents?.() ?? [];
    for (const point of (bundled.length ? bundled : [event]).map(position)) {
      // Curving between midpoints turns the points into a smooth line.
      const middle = { x: (stroke.last.x + point.x) / 2, y: (stroke.last.y + point.y) / 2 };
      drawCurve(stroke.middle, stroke.last, middle);
      stroke.last = point;
      stroke.middle = middle;
    }
    onDraw();
  }

  function endStroke(event) {
    if (event.pointerId !== stroke?.pointerId) return;
    drawCurve(stroke.middle, stroke.last, stroke.last);
    stroke = null;
    onEnd();
  }

  function drawCurve(from, control, to) {
    context.lineWidth = BRUSH_WIDTH;
    context.lineCap = "round";
    context.strokeStyle = INK_COLOR;
    context.beginPath();
    context.moveTo(from.x, from.y);
    context.quadraticCurveTo(control.x, control.y, to.x, to.y);
    context.stroke();
  }

  canvas.addEventListener("pointerdown", startStroke);
  canvas.addEventListener("pointermove", continueStroke);
  canvas.addEventListener("pointerup", endStroke);
  canvas.addEventListener("pointercancel", endStroke);

  return {
    clear() {
      stroke = null;
      context.clearRect(0, 0, canvas.width, canvas.height);
    },

    /** Return how much ink each canvas pixel has, from 0 to 1. */
    readInk() {
      const { data } = context.getImageData(0, 0, canvas.width, canvas.height);
      const values = new Float32Array(canvas.width * canvas.height);
      for (let i = 0; i < values.length; i++) values[i] = data[i * 4 + 3] / 255; // opacity
      return values;
    },
  };
}
