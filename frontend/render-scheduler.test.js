"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const { createRenderScheduler } = require("./render-scheduler.js");

function deferred() {
  let resolve;
  const promise = new Promise((done) => { resolve = done; });
  return { promise, resolve };
}

async function flush() {
  await Promise.resolve();
  await Promise.resolve();
}

test("decodes one frame at a time, drops stale frames, and draws on the scheduled frame", async () => {
  const decodes = [];
  const rafs = [];
  const drawn = [];
  const closed = [];
  const scheduler = createRenderScheduler({
    decode: (message) => {
      const gate = deferred();
      decodes.push({ message, gate });
      return gate.promise;
    },
    scheduleFrame: (callback) => rafs.push(callback),
    draw: (message, bitmap) => drawn.push([message.id, bitmap.id]),
  });

  scheduler.submit({ id: "old" });
  await flush();
  scheduler.submit({ id: "new" });
  const oldBitmap = { id: "old", close: () => closed.push("old") };
  decodes[0].gate.resolve(oldBitmap);
  await flush();
  assert.deepEqual(drawn, []);
  assert.deepEqual(closed, ["old"]);
  assert.equal(decodes[1].message.id, "new");

  const newBitmap = { id: "new", close: () => closed.push("new") };
  decodes[1].gate.resolve(newBitmap);
  await flush();
  assert.equal(rafs.length, 1);
  assert.deepEqual(drawn, []);
  rafs.shift()();
  assert.deepEqual(drawn, [["new", "new"]]);
  assert.deepEqual(closed, ["old", "new"]);
});

test("pausing drops a decoded image and does not draw until a fresh frame arrives", async () => {
  const decodes = [];
  const rafs = [];
  const drawn = [];
  const closed = [];
  const scheduler = createRenderScheduler({
    decode: (message) => {
      const gate = deferred();
      decodes.push({ message, gate });
      return gate.promise;
    },
    scheduleFrame: (callback) => rafs.push(callback),
    draw: (message) => drawn.push(message.id),
  });

  scheduler.submit({ id: "during-decode" });
  await flush();
  scheduler.setPaused(true);
  decodes[0].gate.resolve({ close: () => closed.push("paused") });
  await flush();
  assert.deepEqual(drawn, []);
  assert.deepEqual(closed, ["paused"]);

  scheduler.setPaused(false);
  scheduler.submit({ id: "fresh" });
  await flush();
  decodes[1].gate.resolve({ close: () => closed.push("fresh") });
  await flush();
  rafs.shift()();
  assert.deepEqual(drawn, ["fresh"]);
});
