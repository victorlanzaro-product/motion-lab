"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const {
  messageFor,
  messageForStep,
  displayEdge,
  streamWarning,
  holdProgress,
  createSession,
  STEP_LABELS,
  GESTURE_PROMPT,
  DONE_MESSAGE,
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
  assert.equal(leftEdge, "Vá um pouco para a direita.");

  const partialText = messageFor(partial);
  assert.match(partialText, /cotovelo esquerdo/i);
  assert.match(partialText, /punho esquerdo/i);
  // Payload edge is raw "right" → screen left.
  assert.match(partialText, /Vá um pouco para a esquerda\./);
});

test("edge copy gives concrete mirrored camera instructions", () => {
  const close = messageFor(tooClose);
  assert.equal(close, "Afaste-se um pouco ou abaixe a câmera.");
  assert.equal(tooClose.edges[0], "top");

  const fromLeft = messageFor({ ...tooClose, edges: ["left"] });
  assert.equal(fromLeft, "Vá um pouco para a direita.");

  const fromRight = messageFor({ ...tooClose, edges: ["right"] });
  assert.equal(fromRight, "Vá um pouco para a esquerda.");

  const bottom = messageFor({ ...partial, missing_joints: [], edges: ["bottom"] });
  assert.equal(bottom, "Afaste-se da câmera para mostrar os braços inteiros.");
});

test("LEFT_* joint names stay anatomical esquerdo, not mirrored", () => {
  const text = messageFor({
    ...partial,
    missing_joints: ["LEFT_WRIST"],
    edges: ["left"],
  });
  assert.match(text, /punho esquerdo/i);
  assert.equal(/punho direito/i.test(text), false);
  assert.match(text, /Vá um pouco para a direita\./);
});

test("three or more missing joints use a short summary and preserve edge advice", () => {
  const text = messageFor({
    ...partial,
    missing_joints: ["LEFT_ELBOW", "LEFT_WRIST", "RIGHT_ELBOW", "RIGHT_WRIST"],
    edges: ["bottom"],
  });
  assert.equal(text, "Braços fora do quadro. Afaste-se da câmera para mostrar os braços inteiros.");
  assert.equal(/cotovelo|punho/i.test(text), false);
  assertClean(text);
});

test("too_far and too_close never invent posture or health claims", () => {
  const far = messageFor(tooFar);
  const close = messageFor(tooClose);
  assert.match(far, /Aproxime-se/);
  assert.match(close, /abaixe a câmera/);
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

test("no message (state, warning, step copy, or step label) contains banned words", () => {
  for (const guidance of Object.values(contract.examples)) {
    assertClean(messageFor(guidance));
    assertClean(streamWarning(guidance));
    for (const step of ["framing", "gesture", "done"]) {
      assertClean(messageForStep(step, guidance));
    }
  }
  assertClean(GESTURE_PROMPT);
  assertClean(DONE_MESSAGE);
  for (const label of Object.values(STEP_LABELS)) assertClean(label);
});

test("snapshot message follows the step, not only guidance.state", () => {
  const session = createSession();
  const hello = { stable_seconds: 1.0 };

  let view = session.update({ guidance: warming, gestures: [], timestamp: 1 }, hello);
  assert.equal(view.step, "framing");
  assert.equal(view.message, messageFor(warming));
  assert.equal(view.canRepeat, false);

  view = session.update({ guidance: stable, gestures: [], timestamp: 2.2 }, hello);
  assert.equal(view.step, "gesture");
  assert.equal(view.message, GESTURE_PROMPT);
  assert.equal(view.message, "Levante um braço acima do ombro.");

  view = session.update({ guidance: partial, gestures: [], timestamp: 2.5 }, hello);
  assert.equal(view.step, "gesture");
  assert.equal(view.message, messageFor(partial), "framing problem wins while still in gesture");

  view = session.update({ guidance: stable, gestures: [], timestamp: 2.8 }, hello);
  assert.equal(view.message, GESTURE_PROMPT);

  view = session.update(
    { guidance: stable, gestures: [{ name: "arm_raised", side: "left" }], timestamp: 3.0 },
    hello,
  );
  assert.equal(view.step, "done");
  assert.equal(view.message, DONE_MESSAGE);
  assert.equal(view.canRepeat, true);
});

test("arm_raised on the frame that first becomes stable stays at gesture", () => {
  const session = createSession();
  const view = session.update({
    guidance: stable,
    gestures: [{ name: "arm_raised", side: "left" }],
    timestamp: 1.2,
  });
  assert.equal(view.step, "gesture");
  assert.equal(view.message, GESTURE_PROMPT);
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

test("gesture returns to framing when state stays off ready for more than 1.0s", () => {
  const session = createSession();
  session.update({ guidance: stable, gestures: [], timestamp: 10.0 });
  let view = session.update({ guidance: tooFar, gestures: [], timestamp: 10.3 });
  assert.equal(view.step, "gesture");

  view = session.update({ guidance: tooFar, gestures: [], timestamp: 11.3 });
  assert.equal(view.step, "gesture", "exactly 1.0s off-ready stays put");

  view = session.update({ guidance: tooFar, gestures: [], timestamp: 11.31 });
  assert.equal(view.step, "framing");
});

test("done stays done after more than 1s off-ready; only reset leaves it", () => {
  const session = createSession();
  session.update({ guidance: stable, gestures: [], timestamp: 10.0 });
  session.update({
    guidance: stable,
    gestures: [{ name: "arm_raised" }],
    timestamp: 10.2,
  });
  let view = session.update({ guidance: tooFar, gestures: [], timestamp: 12.0 });
  assert.equal(view.step, "done");
  assert.equal(view.message, DONE_MESSAGE);
  assert.equal(view.canRepeat, true);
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
  assert.equal(view.message, GESTURE_PROMPT);
});

test("reset restarts at framing", () => {
  const session = createSession();
  session.update({ guidance: stable, gestures: [], timestamp: 2 });
  session.update({
    guidance: stable,
    gestures: [{ name: "arm_raised" }],
    timestamp: 3,
  });
  session.reset();
  const view = session.update({ guidance: warming, gestures: [], timestamp: 4 });
  assert.equal(view.step, "framing");
  assert.equal(view.message, messageFor(warming));
  assert.equal(view.canRepeat, false);
});

test("redo requires a fresh hold even when guidance.stable stays true", () => {
  const session = createSession();
  const hello = { stable_seconds: 1.0 };
  session.update({ guidance: stable, gestures: [], timestamp: 2 }, hello);
  session.update(
    { guidance: stable, gestures: [{ name: "arm_raised" }], timestamp: 3 },
    hello,
  );
  session.reset();
  let view = session.snapshot();
  assert.equal(view.step, "framing");
  assert.equal(view.holdProgress, 0);
  assert.equal(view.canRepeat, false);

  view = session.update({ guidance: stable, gestures: [], timestamp: 10 }, hello);
  assert.equal(view.step, "framing");
  assert.equal(view.holdProgress, 0);

  view = session.update({ guidance: stable, gestures: [], timestamp: 10.5 }, hello);
  assert.equal(view.step, "framing");
  assert.equal(view.holdProgress, 0.5);

  view = session.update({ guidance: stable, gestures: [], timestamp: 11 }, hello);
  assert.equal(view.step, "gesture");
  assert.equal(view.holdProgress, 1);
});

test("non-numeric timestamp does not advance or reset timers", () => {
  const session = createSession();
  const hello = { stable_seconds: 1.0 };
  let view = session.update({ guidance: warming, gestures: [], timestamp: 1 }, hello);
  assert.equal(view.step, "framing");

  view = session.update({ guidance: stable, gestures: [], timestamp: "1.5" }, hello);
  assert.equal(view.step, "framing");

  view = session.update({ guidance: stable, gestures: [], timestamp: 2.2 }, hello);
  assert.equal(view.step, "gesture");

  session.update({ guidance: tooFar, gestures: [], timestamp: 2.3 }, hello);
  view = session.update({ guidance: tooFar, gestures: [], timestamp: NaN }, hello);
  assert.equal(view.step, "gesture", "NaN must not fire the off-ready timeout");

  view = session.update({ guidance: tooFar, gestures: [], timestamp: 3.31 }, hello);
  assert.equal(view.step, "framing");
});

test("hold bar in index.html uses a 0..1 progressbar scale", () => {
  const html = fs.readFileSync(path.join(__dirname, "index.html"), "utf8");
  assert.match(html, /id="calibration-hold-bar"/);
  assert.match(html, /id="calibration-reset"/);
  const barChunk = html.slice(html.indexOf("calibration-hold-bar") - 80, html.indexOf("calibration-hold-fill"));
  assert.match(barChunk, /role="progressbar"/);
  assert.match(barChunk, /aria-valuemin="0"/);
  assert.match(barChunk, /aria-valuemax="1"/);
  assert.match(barChunk, /aria-valuenow="0"/);
  assert.match(barChunk, /aria-valuetext="mantenha a posição"/);
});

test("missing guidance hides the view without advancing steps", () => {
  const session = createSession();
  session.update({ guidance: stable, gestures: [], timestamp: 1 });
  const view = session.update({ gestures: [], timestamp: 2 });
  assert.equal(view.visible, false);
  assert.equal(view.message, "");
});
