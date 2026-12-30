// The page: showing what the network makes of a drawing.

import { createPad } from "./drawing.js";
import { indexOfMax, loadNetwork, predict } from "./network.js";
import { IMAGE_SIZE, prepareDrawing } from "./preprocess.js";

const SURE = 0.6;

const byId = (id) => document.getElementById(id);
const canvas = byId("pad");
const pad = createPad(canvas, { onDraw: showInk, onEnd: finishStroke });
const preview = byId("preview").getContext("2d");
const bars = Array.from({ length: 10 }, (_, digit) => addBar(digit));

let network = null;
let loadFailed = false;
let updateQueued = false;

// Drawing

function showInk() {
  byId("hint").hidden = true;
  queueUpdate();
}

function finishStroke() {
  update();
  byId("announcement").textContent = byId("status").textContent;
}

function clearDrawing() {
  pad.clear();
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
  const pixels = prepareDrawing(pad.readInk(), canvas.width, canvas.height);
  showPreview(pixels);
  showPrediction(network && pixels ? predict(network, pixels) : null);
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

byId("clear").addEventListener("click", clearDrawing);

try {
  network = await loadNetwork(".");
} catch (error) {
  console.error(error);
  loadFailed = true;
}
update(); // reads anything drawn while the network was loading
