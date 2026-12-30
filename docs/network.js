// The network from src/network.py, running in JavaScript:
//   784 pixels -> linear -> ReLU -> linear -> softmax -> 10 probabilities
// Matrices are flat arrays stored row by row, as NumPy stores them.

/** Download the weights from `folder` and return the network. */
export async function loadNetwork(folder) {
  const [layout, weights] = await Promise.all([
    download(`${folder}/weights.json`),
    download(`${folder}/weights.bin`),
  ]);
  return parseNetwork(await layout.json(), await weights.arrayBuffer());
}

async function download(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url} returned ${response.status}`);
  return response;
}

/** Split the binary weights into {W1, b1, W2, b2}, each {shape, values}. */
export function parseNetwork(layout, buffer) {
  const view = new DataView(buffer);
  const network = {};
  let offset = 0;
  for (const { name, shape } of layout.arrays) {
    const values = new Float32Array(shape.reduce((a, b) => a * b));
    for (let i = 0; i < values.length; i++) {
      values[i] = view.getFloat32(offset, true); // true means little-endian
      offset += 4;
    }
    network[name] = { shape, values };
  }
  if (offset !== buffer.byteLength) throw new Error("The weights file has the wrong size");
  return network;
}

/** Return the 10 class probabilities for 784 pixel values between 0 and 1. */
export function predict(network, pixels) {
  const hidden = linear(pixels, network.W1, network.b1).map((z) => Math.max(z, 0)); // ReLU
  return softmax(linear(hidden, network.W2, network.b2));
}

/** Return input @ weights + bias, where weights has shape (inputs, outputs). */
function linear(input, weights, bias) {
  const [inputs, outputs] = weights.shape;
  const result = Float64Array.from(bias.values);
  for (let i = 0; i < inputs; i++) {
    if (input[i] === 0) continue; // most pixels are blank and add nothing
    for (let j = 0; j < outputs; j++) {
      result[j] += input[i] * weights.values[i * outputs + j];
    }
  }
  return result;
}

/** Turn scores into probabilities. Subtracting the max stops exp overflowing. */
export function softmax(scores) {
  const max = Math.max(...scores);
  const exps = scores.map((score) => Math.exp(score - max));
  const sum = exps.reduce((a, b) => a + b);
  return exps.map((value) => value / sum);
}

/** Return the position of the largest value. */
export function indexOfMax(values) {
  return values.indexOf(Math.max(...values));
}
