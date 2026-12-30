"""Random distortions that give the network more varied training digits.

Each image is stretched, slanted and rotated a little, then centered again the way
docs/preprocess.js centers a drawing.
"""

import numpy as np

from src.data import IMAGE_SIZE

MAX_ROTATION = 15  # degrees, either way
MAX_SCALE = 0.15  # width and height each change by up to this share
MAX_SLANT = 0.2  # sideways shift per pixel of height, either way

# MNIST digits have their center of mass at row and column 14, counting from 0.
CENTER = 14


def distort(images, rng):
    """Return randomly distorted copies of (n, 784) images, in the same order."""
    grid = images.reshape(-1, IMAGE_SIZE, IMAGE_SIZE)
    warped = warp(grid, random_transforms(len(grid), rng))
    return center_by_mass(warped).reshape(images.shape)


def random_transforms(n, rng):
    """Return n random (2, 2) matrices that act on (x, y) positions, shape (n, 2, 2)."""
    angle = np.radians(rng.uniform(-MAX_ROTATION, MAX_ROTATION, n))
    width, height = 1 + rng.uniform(-MAX_SCALE, MAX_SCALE, (2, n))
    slant = rng.uniform(-MAX_SLANT, MAX_SLANT, n)
    zero, one = np.zeros(n), np.ones(n)
    rotation = stack_matrices(np.cos(angle), -np.sin(angle), np.sin(angle), np.cos(angle))
    return rotation @ stack_matrices(one, slant, zero, one) @ stack_matrices(width, zero, zero, height)


def stack_matrices(a, b, c, d):
    """Build n matrices [[a, b], [c, d]] from four (n,) arrays, shape (n, 2, 2)."""
    return np.stack([a, b, c, d], axis=1).reshape(-1, 2, 2)


def warp(images, transforms):
    """Apply (n, 2, 2) transforms to (n, 28, 28) images, around the center pixel.

    For each output pixel, this finds the position it came from and blends the four
    pixels around that position (bilinear interpolation).
    """
    n = len(images)
    rows, columns = np.indices((IMAGE_SIZE, IMAGE_SIZE)).reshape(2, -1) - CENTER
    sources = np.linalg.inv(transforms) @ np.stack([columns, rows]) + CENTER  # (n, 2, 784)
    # Positions off the image land on a blank border, added on every side.
    x, y = np.moveaxis(np.clip(sources, -1, IMAGE_SIZE), 1, 0)  # (n, 784) each
    size = IMAGE_SIZE + 3
    bordered = np.pad(images, ((0, 0), (1, 2), (1, 2))).reshape(n, -1)  # (n, size * size)

    left, top = np.floor(x).astype(int), np.floor(y).astype(int)
    right_share, bottom_share = x - left, y - top
    corner = (top + 1) * size + left + 1  # (n, 784), the pixel up and to the left

    def pixels(offset):
        return np.take_along_axis(bordered, corner + offset, axis=1)

    upper = (1 - right_share) * pixels(0) + right_share * pixels(1)
    lower = (1 - right_share) * pixels(size) + right_share * pixels(size + 1)
    blended = (1 - bottom_share) * upper + bottom_share * lower
    return blended.reshape(images.shape).clip(0, 1).astype(images.dtype)


def center_by_mass(images):
    """Move (n, 28, 28) images by whole pixels so their mass is centered.

    As in the demo, no image moves so far that ink would be cut off.
    """
    down = centering_shift(images.sum(axis=2))  # (n,)
    right = centering_shift(images.sum(axis=1))  # (n,)
    bordered = np.pad(images, ((0, 0), (1, 1), (1, 1)))
    positions = np.arange(IMAGE_SIZE)
    # Row r of the output comes from row r - down. Rows off the image are blank.
    rows = np.clip(positions - down[:, None], -1, IMAGE_SIZE) + 1  # (n, 28)
    columns = np.clip(positions - right[:, None], -1, IMAGE_SIZE) + 1  # (n, 28)
    return bordered[np.arange(len(images))[:, None, None], rows[:, :, None], columns[:, None, :]]


def centering_shift(profile):
    """Return the whole-pixel shift for each row of (n, 28) ink totals, shape (n,)."""
    mass = np.maximum(profile.sum(axis=1), 1e-12)  # avoids dividing by 0 if blank
    center = profile @ np.arange(IMAGE_SIZE) / mass
    shift = np.floor(CENTER - center + 0.5).astype(int)
    has_ink = profile > 0
    blank_before = has_ink.argmax(axis=1)
    blank_after = has_ink[:, ::-1].argmax(axis=1)
    return np.clip(shift, -blank_before, blank_after)
