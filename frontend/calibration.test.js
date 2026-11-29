"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const {
  messageFor,
  displayEdge,
  streamWarning,
  holdProgress,
  createSession,
  STEP_LABELS,
} = require("./calibration.js");

const CONTRACT_PATH = path.join(__dirname, "../docs/sprints/19-calibration.contract.json");
const contract = JSON.parse(fs.readFileSync(CONTRACT_PATH, "utf8"));

const BANNED = [/\bidle\b/i, /\bparado\b/i, /%/, /\bconfiança\b/i];

function assertClean(text) {
  assert.equal(typeof text, "string");
  for (const pattern of BANNED) {
    assert.equal(pattern.test(text), false, `"${text}" contains banned pattern ${pattern}`);
  }
}

const noBody = contract.examples.no_body;
const partial = contract.examples.partial_left_arm_out;
const tooFar = contract.examples.too_far;
const tooClose = contract.examples.too_close;
const warming = contract.examples.ready_warming;
const stable = contract.examples.ready_stable;
const degraded = contract.examples.ready_degraded;

test("every contract example yields a non-empty PT-BR message", () => {
  for (const [name, guidance] of Object.entries(contract.examples)) {
    const text = messageFor(guidance);
    assert.ok(text.length > 0, `${name} should produce a message`);
    assertClean(text);
  }
});

test("no_body says nobody was detected and never idle", () => {
  const text = messageFor(noBody);
  assert.equal(text, "Nenhuma pessoa detectada.");
  assert.equal(/idle|parado/i.test(text), false);
});

test("mirrors raw left/right edges for on-screen copy", () => {
  assert.equal(displayEdge("left"), "direita");
  assert.equal(displayEdge("right"), "esquerda");
  assert.equal(displayEdge("top"), "superior");
  assert.equal(displayEdge("bottom"), "inferior");

  const leftEdge = messageFor({
    ...partial,
    missing_joints: [],
    edges: ["left"],
  });
  assert.match(leftEdge, /direita/);
  assert.equal(/borda esquerda/.test(leftEdge), false);

  const partialText = messageFor(partial);
  assert.match(partialText, /cotovelo esquerdo/i);
  assert.match(partialText, /punho esquerdo/i);
  // Payload edge is raw "right" → screen left.
  assert.match(partialText, /esquerda/);
  assert.equal(/borda direita/.test(partialText), false);
});

test("too_far and too_close never invent posture or health claims", () => {
  const far = messageFor(tooFar);
  const close = messageFor(tooClose);
  assert.match(far, /Aproxime-se/);
  assert.match(close, /Afaste-se da câmera/);
  assert.match(close, /superior/);
  for (const text of [far, close]) {
    assert.equal(/postura|saúde|confiança/i.test(text), false);
    assertClean(text);
  }
});

test("ready warming vs stable copy", () => {
  assert.equal(messageFor(warming), "Mantenha a posição.");
  assert.equal(messageFor(stable), "Enquadramento estável.");
});

test("hold progress is ready_seconds / hello.guidance.stable_seconds, capped at 1", () => {
  const hello = { version: 1, stable_seconds: 1.0, min_fps: 10.0 };
  assert.equal(holdProgress(warming, hello), 0.4);
  assert.equal(holdProgress(stable, hello), 1);
  assert.equal(holdProgress(degraded, { stable_seconds: 1.0 }), 1);
});

test("stream degraded warns without using banned words", () => {
  assert.equal(streamWarning(stable), "");
  const warning = streamWarning(degraded);
  assert.ok(warning.length > 0);
  assertClean(warning);
});

test("no message (state, warning, or step label) contains banned words", () => {
  for (const guidance of Object.values(contract.examples)) {
    assertClean(messageFor(guidance));
    assertClean(streamWarning(guidance));
  }
  for (const label of Object.values(STEP_LABELS)) assertClean(label);
});

test("step machine: framing → gesture on stable, then done on arm_raised", () => {
  const session = createSession();
  const hello = { stable_seconds: 1.0 };

  let view = session.update({ guidance: warming, gestures: [], timestamp: 1.0 }, hello);
  assert.equal(view.step, "framing");
  assert.equal(view.stepLabel, "Enquadramento");

  view = session.update({ guidance: stable, gestures: [], timestamp: 2.2 }, hello);
  assert.equal(view.step, "gesture");
  assert.equal(view.stepLabel, "Gesto");

  view = session.update(
    { guidance: stable, gestures: [{ name: "arm_raised", side: "left" }], timestamp: 2.4 },
    hello,
  );
  assert.equal(view.step, "done");
  assert.equal(view.stepLabel, "Concluído");
});

test("arm_raised during framing does not skip the gesture step", () => {
  const session = createSession();
  const view = session.update({
    guidance: warming,
    gestures: [{ name: "arm_raised", side: "right" }],
    timestamp: 0.5,
  });
  assert.equal(view.step, "framing");
});

test("returns to framing when state stays off ready for more than 1.0s", () => {
  const session = createSession();
  session.update({ guidance: stable, gestures: [], timestamp: 10.0 });
  session.update({
    guidance: stable,
    gestures: [{ name: "arm_raised" }],
    timestamp: 10.2,
  });
  let view = session.update({ guidance: tooFar, gestures: [], timestamp: 10.3 });
  assert.equal(view.step, "done");

  view = session.update({ guidance: tooFar, gestures: [], timestamp: 11.3 });
  assert.equal(view.step, "done", "exactly 1.0s off-ready stays put");

  view = session.update({ guidance: tooFar, gestures: [], timestamp: 11.31 });
  assert.equal(view.step, "framing");
});

test("brief off-ready dips under 1.0s do not reset the step", () => {
  const session = createSession();
  session.update({ guidance: stable, gestures: [], timestamp: 0 });
  let view = session.update({ guidance: partial, gestures: [], timestamp: 0.4 });
  assert.equal(view.step, "gesture");
  view = session.update({ guidance: stable, gestures: [], timestamp: 0.8 });
  assert.equal(view.step, "gesture");
});

test("degraded stream does not change the step", () => {
  const session = createSession();
  session.update({ guidance: stable, gestures: [], timestamp: 1 });
  const view = session.update({ guidance: degraded, gestures: [], timestamp: 1.5 });
  assert.equal(view.step, "gesture");
  assert.ok(view.streamWarning.length > 0);
  assert.equal(view.message, messageFor(degraded));
});

test("reset restarts at framing", () => {
  const session = createSession();
  session.update({
    guidance: stable,
    gestures: [{ name: "arm_raised" }],
    timestamp: 3,
  });
  session.reset();
  const view = session.update({ guidance: warming, gestures: [], timestamp: 4 });
  assert.equal(view.step, "framing");
});

test("missing guidance hides the view without advancing steps", () => {
  const session = createSession();
  session.update({ guidance: stable, gestures: [], timestamp: 1 });
  const view = session.update({ gestures: [], timestamp: 2 });
  assert.equal(view.visible, false);
  assert.equal(view.message, "");
});
