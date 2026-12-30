// The page: drawing, and showing what the network makes of it.

import { indexOfMax, loadNetwork, predict } from "./network.js";
import { IMAGE_SIZE, prepareDrawing } from "./preprocess.js";

// Strokes in MNIST are about 2.6 pixels thick on a digit 20 pixels tall. A digit
// that fills the guide box is about 380 of the canvas's 560 pixels tall, so the
// matching brush is 2.6 / 20 * 380, or about 48.
const BRUSH_WIDTH = 48;
const INK_COLOR = "#14251b";
const SURE = 0.6;

const byId = (id) => document.getElementById(id);
const pad = byId("pad");
const ink = pad.getContext("2d", { willReadFrequently: true });
const preview = byId("preview").getContext("2d");
const bars = Array.from({ length: 10 }, (_, digit) => addBar(digit));

let network = null;
let loadFailed = false;
let stroke = null; // the stroke being drawn: {pointerId, last, middle}
let updateQueued = false;

// Drawing

/** Return where a pointer event happened, in canvas pixels. */
function position(event) {
  const box = pad.getBoundingClientRect();
  return {
    x: ((event.clientX - box.left) / box.width) * pad.width,
    y: ((event.clientY - box.top) / box.height) * pad.height,
  };
}

function startStroke(event) {
  if (stroke || event.button !== 0) return; // ignore extra fingers and right clicks
  event.preventDefault();
  // Capturing keeps the stroke going if it leaves the canvas and comes back.
  pad.setPointerCapture(event.pointerId);
  const point = position(event);
  stroke = { pointerId: event.pointerId, last: point, middle: point };
  drawCurve(point, point, point); // a tap leaves a dot
  byId("hint").hidden = true;
  queueUpdate();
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
  queueUpdate();
}

function endStroke(event) {
  if (event.pointerId !== stroke?.pointerId) return;
  drawCurve(stroke.middle, stroke.last, stroke.last);
  stroke = null;
  update();
  byId("announcement").textContent = byId("status").textContent;
}

function drawCurve(from, control, to) {
  ink.lineWidth = BRUSH_WIDTH;
  ink.lineCap = "round";
  ink.strokeStyle = INK_COLOR;
  ink.beginPath();
  ink.moveTo(from.x, from.y);
  ink.quadraticCurveTo(control.x, control.y, to.x, to.y);
  ink.stroke();
}

function clearDrawing() {
  stroke = null;
  ink.clearRect(0, 0, pad.width, pad.height);
  byId("hint").hidden = false;
  update();
  byId("announcement").textContent = "Drawing cleared";
}

// Prediction

/** Update at most once per screen refresh, however fast the pointer moves. */
function queueUpdate() {
  if (updateQueued) return;
  updateQueued = true;
  requestAnimationFrame(() => {
    updateQueued = false;
    update();
  });
}

function update() {
  const pixels = prepareDrawing(readInk(), pad.width, pad.height);
  showPreview(pixels);
  showPrediction(network && pixels ? predict(network, pixels) : null);
}

/** Return how much ink each canvas pixel has, from 0 to 1. */
function readInk() {
  const { data } = ink.getImageData(0, 0, pad.width, pad.height);
  const values = new Float32Array(pad.width * pad.height);
  for (let i = 0; i < values.length; i++) values[i] = data[i * 4 + 3] / 255; // opacity
  return values;
}

function showPreview(pixels) {
  const image = preview.createImageData(IMAGE_SIZE, IMAGE_SIZE);
  for (let i = 0; i < IMAGE_SIZE ** 2; i++) {
    image.data.fill((pixels?.[i] ?? 0) * 255, i * 4, i * 4 + 3);
    image.data[i * 4 + 3] = 255;
  }
  preview.putImageData(image, 0, 0);
}

/** Show the probabilities, or the starting state if there are none. */
function showPrediction(probabilities) {
  const best = probabilities ? indexOfMax(probabilities) : null;
  byId("guess").textContent = best ?? "?";
  byId("guess").classList.toggle("known", best !== null && probabilities[best] >= SURE);
  byId("status").textContent = statusText(probabilities, best);
  bars.forEach((bar, digit) => {
    bar.fill.style.width = `${100 * (probabilities?.[digit] ?? 0)}%`;
    bar.percent.textContent = probabilities ? asPercent(probabilities[digit]) : "–";
    bar.row.classList.toggle("top", digit === best);
  });
}

function statusText(probabilities, best) {
  if (loadFailed) return "The network could not load. Check your connection and reload the page.";
  if (!network) return "Loading the network…";
  if (!probabilities) return "Ready when you are";
  const percent = asPercent(probabilities[best]);
  if (probabilities[best] < SURE) return `Not sure. Best guess is ${best}, at ${percent}`;
  return `Looks like ${best === 8 ? "an" : "a"} ${best}, ${percent} sure`;
}

/** Format a probability, without rounding up to a certain-looking 100%. */
function asPercent(probability) {
  return probability >= 0.9995 ? ">99.9%" : `${(100 * probability).toFixed(1)}%`;
}

/** Add an empty row for one digit and return the parts that change. */
function addBar(digit) {
  const row = document.createElement("li");
  row.innerHTML = `<span class="bubble">${digit}</span>`
    + '<span class="track"><span class="fill"></span></span><span class="percent">–</span>';
  byId("bars").append(row);
  return { row, fill: row.querySelector(".fill"), percent: row.querySelector(".percent") };
}

// Start

pad.addEventListener("pointerdown", startStroke);
pad.addEventListener("pointermove", continueStroke);
pad.addEventListener("pointerup", endStroke);
pad.addEventListener("pointercancel", endStroke);
byId("clear").addEventListener("click", clearDrawing);

try {
  network = await loadNetwork(".");
} catch (error) {
  console.error(error);
  loadFailed = true;
}
update(); // reads anything drawn while the network was loading
