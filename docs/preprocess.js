// Turn a drawing into the kind of 28x28 image the network was trained on.
//
// The steps copy how MNIST was made: scale the digit to fit a 20x20 box, then
// move it by whole pixels so that its center of mass is in the middle.

export const IMAGE_SIZE = 28;
const DIGIT_SIZE = 20;

// Averaged over MNIST, the center of mass is at row and column 14, counting from 0.
const CENTER = 14;

/**
 * Prepare a drawing for the network.
 *
 * `ink` has width * height values from 0 (blank) to 1 (ink), row by row.
 * Returns 784 values in the same order, or null if there is no ink.
 */
export function prepareDrawing(ink, width, height) {
  const box = findInkBox(ink, width, height);
  if (!box) return null;
  const digit = scaleToFit(ink, width, box);
  return centerByMass(digit);
}

/** Return the smallest box that holds all the ink, or null if there is none. */
export function findInkBox(ink, width, height) {
  let left = width, right = -1, top = height, bottom = -1;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      if (ink[y * width + x] > 0) {
        left = Math.min(left, x);
        right = Math.max(right, x);
        top = Math.min(top, y);
        bottom = y;
      }
    }
  }
  if (right < 0) return null;
  return { left, top, width: right - left + 1, height: bottom - top + 1 };
}

/**
 * Scale the box so that its longer side is 20 pixels, keeping its proportions.
 *
 * Each new pixel is the average of the area it covers in the drawing, which
 * gives smooth gray edges.
 */
function scaleToFit(ink, inkWidth, box) {
  const longer = Math.max(box.width, box.height);
  const scale = longer / DIGIT_SIZE; // drawing pixels per new pixel
  const columns = coverage(box.width, Math.ceil((box.width * DIGIT_SIZE) / longer), scale);
  const rows = coverage(box.height, Math.ceil((box.height * DIGIT_SIZE) / longer), scale);

  const pixels = [];
  for (const row of rows) {
    for (const column of columns) {
      let sum = 0;
      row.weights.forEach((rowWeight, i) => {
        const start = (box.top + row.first + i) * inkWidth + box.left + column.first;
        for (let j = 0; j < column.weights.length; j++) {
          sum += rowWeight * column.weights[j] * ink[start + j];
        }
      });
      pixels.push(sum);
    }
  }
  return { pixels, width: columns.length, height: rows.length };
}

/**
 * Along one side, find which drawing pixels each new pixel covers.
 *
 * Returns the first drawing pixel and the share of the new pixel that each one
 * fills. If the side does not divide evenly, the leftover is split between ends.
 */
function coverage(length, newLength, scale) {
  const margin = (newLength * scale - length) / 2;
  return Array.from({ length: newLength }, (_, i) => {
    const start = i * scale - margin;
    const end = start + scale;
    const first = Math.max(0, Math.floor(start));
    const last = Math.min(length, Math.ceil(end));
    const weights = [];
    for (let p = first; p < last; p++) {
      weights.push((Math.min(end, p + 1) - Math.max(start, p)) / scale);
    }
    return { first, weights };
  });
}

/** Place the digit on a blank 28x28 image with its center of mass in the middle. */
function centerByMass({ pixels, width, height }) {
  let mass = 0, sumX = 0, sumY = 0;
  pixels.forEach((value, i) => {
    mass += value;
    sumX += value * (i % width);
    sumY += value * Math.floor(i / width);
  });
  const left = offsetFor(sumX / mass, width);
  const top = offsetFor(sumY / mass, height);

  const image = new Float32Array(IMAGE_SIZE * IMAGE_SIZE);
  pixels.forEach((value, i) => {
    const x = left + (i % width);
    const y = top + Math.floor(i / width);
    image[y * IMAGE_SIZE + x] = Math.min(value, 1); // rounding can give 1.0000001
  });
  return image;
}

/** Return the whole-pixel offset that centers the mass and keeps all the ink. */
function offsetFor(centerOfMass, size) {
  const offset = Math.round(CENTER - centerOfMass);
  return Math.min(Math.max(offset, 0), IMAGE_SIZE - size);
}
