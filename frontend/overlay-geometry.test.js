"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const { isInFrame, isVisible, layoutPoint, backingSize } = require("./overlay-geometry.js");

test("mirrored coordinates map to the same image at different CSS sizes", () => {
  assert.deepEqual(layoutPoint({ x: 0.25, y: 0.5 }, 640, 480), [479.25, 239.5]);
  assert.deepEqual(layoutPoint({ x: 0.25, y: 0.5 }, 390, 293), [291.75, 146]);
  assert.deepEqual(layoutPoint({ x: 0.25, y: 0.5 }, 640, 480, false), [159.75, 239.5]);
});

test("points outside the image are not laid out or treated as visible", () => {
  for (const point of [{ x: -0.01, y: 0.5, v: 1 }, { x: 1.01, y: 0.5, v: 1 }, { x: 0.5, y: 1.01, v: 1 }]) {
    assert.equal(isInFrame(point), false);
    assert.equal(isVisible(point, 0.5), false);
    assert.equal(layoutPoint(point, 640, 480), null);
  }
});

test("visibility threshold dims low scores and device pixel ratio scales the backing buffer", () => {
  assert.equal(isVisible({ x: 0.5, y: 0.5, v: 0.3 }, 0.5), false);
  assert.equal(isVisible({ x: 0.5, y: 0.5, v: 0.5 }, 0.5), true);
  assert.deepEqual(backingSize(640, 480, 2), { width: 1280, height: 960, scale: 2 });
});
