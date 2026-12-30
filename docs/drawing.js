// Drawing with a mouse, finger or stylus on a canvas.
//
// The strokes are kept as curves, so they can be redrawn at a standard size and
// thickness for the network, however large or small the visitor draws.

const SCREEN_BRUSH = 32; // only affects how the drawing looks on the page
const INK_COLOR = "#14251b";

// Strokes in MNIST are about 2.6 pixels thick on a digit 20 pixels tall. Here the
// digit is drawn 400 pixels tall, so the matching brush is 2.6 / 20 * 400 = 52.
const STANDARD_SIZE = 400;
const STANDARD_BRUSH = 52;

// Anything smaller than this many canvas pixels counts as a dot, so that a shaky
// tap is not blown up into a scribble.
const SMALLEST_DIGIT = 48;

/**
 * Let the visitor draw on `canvas`.
 *
 * Calls `onDraw` whenever ink is added and `onEnd` after each stroke. Returns the
 * curves drawn so far, and functions to clear them and to read the ink.
 */
export function createPad(canvas, { onDraw, onEnd }) {
  const context = canvas.getContext("2d");
  const standard = document.createElement("canvas"); // never shown
  standard.width = canvas.width;
  standard.height = canvas.height;
  const standardContext = standard.getContext("2d", { willReadFrequently: true });

  const curves = []; // each is {from, control, to}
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
    addCurve(point, point, point); // a tap leaves a dot
    onDraw();
  }

  function continueStroke(event) {
    if (event.pointerId !== stroke?.pointerId) return;
    // Fast movement can bundle several points into one event.
    const bundled = event.getCoalescedEvents?.() ?? [];
    for (const point of (bundled.length ? bundled : [event]).map(position)) {
      // Curving between midpoints turns the points into a smooth line.
      const middle = { x: (stroke.last.x + point.x) / 2, y: (stroke.last.y + point.y) / 2 };
      addCurve(stroke.middle, stroke.last, middle);
      stroke.last = point;
      stroke.middle = middle;
    }
    onDraw();
  }

  function endStroke(event) {
    if (event.pointerId !== stroke?.pointerId) return;
    addCurve(stroke.middle, stroke.last, stroke.last);
    stroke = null;
    onEnd();
  }

  function addCurve(from, control, to) {
    const curve = { from, control, to };
    curves.push(curve);
    drawCurves(context, [curve], SCREEN_BRUSH);
  }

  canvas.addEventListener("pointerdown", startStroke);
  canvas.addEventListener("pointermove", continueStroke);
  canvas.addEventListener("pointerup", endStroke);
  canvas.addEventListener("pointercancel", endStroke);

  return {
    curves,

    clear() {
      stroke = null;
      curves.length = 0;
      context.clearRect(0, 0, canvas.width, canvas.height);
    },

    /**
     * Redraw the strokes at the standard size and thickness, and return how much
     * ink each canvas pixel has, from 0 to 1.
     */
    readInk() {
      const { width, height } = canvas;
      standardContext.clearRect(0, 0, width, height);
      if (curves.length > 0) {
        const { scale, x, y } = standardView(curves, width, height);
        standardContext.save();
        standardContext.translate(width / 2, height / 2);
        standardContext.scale(scale, scale);
        standardContext.translate(-x, -y);
        // Leave out anything drawn past the edge, since the visitor cannot see it.
        standardContext.beginPath();
        standardContext.rect(0, 0, width, height);
        standardContext.clip();
        drawCurves(standardContext, curves, STANDARD_BRUSH / scale);
        standardContext.restore();
      }
      const { data } = standardContext.getImageData(0, 0, width, height);
      const values = new Float32Array(width * height);
      for (let i = 0; i < values.length; i++) values[i] = data[i * 4 + 3] / 255; // opacity
      return values;
    },
  };
}

/** Draw the curves as one smooth line, `brush` pixels thick. */
export function drawCurves(context, curves, brush) {
  context.lineWidth = brush;
  context.lineCap = "round";
  context.lineJoin = "round";
  context.strokeStyle = INK_COLOR;
  context.beginPath();
  let end = null;
  for (const { from, control, to } of curves) {
    if (from !== end) context.moveTo(from.x, from.y); // a new stroke
    if (from === to) {
      context.lineTo(to.x + 0.01, to.y); // a tap: lines with no length are not drawn
    } else {
      context.quadraticCurveTo(control.x, control.y, to.x, to.y);
    }
    end = to;
  }
  context.stroke();
}

/**
 * Find the middle of the drawing, and the scale that makes it the standard size.
 *
 * Only the part inside the canvas counts.
 */
export function standardView(curves, width, height) {
  const points = curves.map(({ to }) => to);
  const [left, right] = range(points.map(({ x }) => x), width);
  const [top, bottom] = range(points.map(({ y }) => y), height);
  const longer = Math.max(right - left, bottom - top, SMALLEST_DIGIT);
  return {
    scale: (STANDARD_SIZE - STANDARD_BRUSH) / longer, // the brush adds its own width
    x: (left + right) / 2,
    y: (top + bottom) / 2,
  };
}

/** Return the lowest and highest value, both limited to between 0 and `limit`. */
function range(values, limit) {
  const inside = values.map((value) => Math.min(Math.max(value, 0), limit));
  return [Math.min(...inside), Math.max(...inside)];
}
