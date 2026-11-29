"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const {
  createActionsView,
  applyEvent,
  keyIntent,
  escapePriority,
  markerText,
  ARMED_BANNER,
  ARMED_BANNER_REMOTE,
  MODE_LABELS,
  ERROR_TEXT,
  REASON_TEXT,
  ALLOWED_ACTIONS,
} = require("./actions.js");

const CONTRACT_PATH = path.join(__dirname, "../docs/sprints/20-actions.contract.json");
const contract = JSON.parse(fs.readFileSync(CONTRACT_PATH, "utf8"));

const BANNED = [/%/, /\bconfiança\b/i];

function assertClean(text) {
  assert.equal(typeof text, "string");
  for (const pattern of BANNED) {
    assert.equal(pattern.test(text), false, `"${text}" contains banned pattern ${pattern}`);
  }
}

test("every contract example reduces without throwing", () => {
  for (const [name, example] of Object.entries(contract.examples)) {
    const session = createActionsView();
    if (name.startsWith("hello_")) {
      const view = session.applyHello(example);
      assert.equal(typeof view.visible, "boolean", name);
      assertClean(view.modeLabel);
      assertClean(view.statusLine);
      assertClean(view.armedBanner);
      assertClean(view.error);
      assertClean(view.lastReason);
    } else if (name.startsWith("status_")) {
      session.applyHello(contract.examples.hello_actions_enabled);
      const view = session.applyStatus(example);
      assert.equal(view.mode, example.mode, name);
      assert.equal(view.modeLabel, MODE_LABELS[example.mode], name);
      assertClean(view.modeLabel);
      assertClean(view.statusLine);
      assertClean(view.armedBanner);
      assertClean(view.error);
      assertClean(view.lastReason);
    } else if (name.startsWith("event_")) {
      session.applyHello(contract.examples.hello_actions_enabled);
      session.applyStatus(contract.examples.status_warming);
      const effect = session.applyEvent(example);
      if (example.outcome === "committed" && ALLOWED_ACTIONS.includes(example.action)) {
        assert.deepEqual(effect, { action: example.action, timestamp: example.timestamp }, name);
      } else {
        assert.equal(effect, null, name);
      }
    } else {
      assert.fail(`unexpected example ${name}`);
    }
  }
});

test("hello.actions.enabled drives panel visibility", () => {
  const session = createActionsView();
  let view = session.applyHello(contract.examples.hello_actions_disabled);
  assert.equal(view.visible, false);
  view = session.applyHello({ actions: contract.examples.hello_actions_enabled });
  assert.equal(view.visible, true);
  session.reset();
  view = session.applyHello({ version: 1 });
  assert.equal(view.visible, false);
});

test("armed banner is visible in every tab when mode is not disarmed", () => {
  const session = createActionsView();
  session.applyHello(contract.examples.hello_actions_enabled);

  let view = session.applyStatus(contract.examples.status_disarmed);
  assert.equal(view.armedBanner, "");

  view = session.applyStatus(contract.examples.status_warming);
  assert.equal(view.armedBanner, ARMED_BANNER);
  assert.equal(view.armedBanner, "AÇÕES ARMADAS");
  assert.equal(view.showControls, true);

  view = session.applyStatus(contract.examples.status_pending);
  assert.equal(view.armedBanner, ARMED_BANNER);

  view = session.applyStatus(contract.examples.status_cooldown);
  assert.equal(view.armedBanner, ARMED_BANNER);

  view = session.applyStatus({ ...contract.examples.status_warming, owner: false });
  assert.equal(view.armedBanner, ARMED_BANNER_REMOTE);
  assert.equal(view.armedBanner, "AÇÕES ARMADAS em outra aba");
  assert.equal(view.showControls, false);
  assert.equal(view.canArm, false);
  assert.equal(view.canDisarm, false);
  assert.equal(view.canCancel, false);

  view = session.applyStatus({ ...contract.examples.status_pending, owner: false });
  assert.equal(view.armedBanner, ARMED_BANNER_REMOTE);
  assert.equal(view.showControls, false);
  assert.equal(view.canCancel, false);

  view = session.applyStatus(contract.examples.status_disarmed_timeout);
  assert.equal(view.armedBanner, "");
});

test("countdown uses frame timestamp, never wall clock", () => {
  const session = createActionsView();
  session.applyHello(contract.examples.hello_actions_enabled);
  let view = session.applyStatus(contract.examples.status_pending);
  assert.equal(view.pendingRemaining, null);

  view = session.applyFrame({ timestamp: 12.0 });
  assert.equal(view.pendingRemaining, 0.8);

  view = session.applyFrame({ timestamp: 12.4 });
  assert.equal(view.pendingRemaining, 0.4);

  view = session.applyFrame({ timestamp: 12.8 });
  assert.equal(view.pendingRemaining, 0);

  view = session.applyFrame({ timestamp: 13.5 });
  assert.equal(view.pendingRemaining, 0);

  view = session.applyFrame({ timestamp: "12.9" });
  assert.equal(view.pendingRemaining, 0, "non-numeric timestamp is ignored");
});

test("every contract error has PT-BR copy without banned words", () => {
  assert.deepEqual(Object.keys(ERROR_TEXT).sort(), [...contract.errors].sort());
  const expected = {
    disabled: "Ações desligadas neste servidor.",
    busy: "Outra aba já armou as ações.",
    no_frame: "Câmera ainda não está ao vivo.",
    not_owner: "Só a aba que armou pode controlar.",
    nothing_pending: "Nada pendente para cancelar.",
  };
  const session = createActionsView();
  session.applyHello(contract.examples.hello_actions_enabled);
  for (const code of contract.errors) {
    assert.equal(ERROR_TEXT[code], expected[code], code);
    assertClean(ERROR_TEXT[code]);
    const view = session.applyStatus({
      ...contract.examples.status_disarmed,
      error: code,
    });
    assert.equal(view.error, ERROR_TEXT[code], code);
    assertClean(view.error);
  }
  const disabled = session.applyStatus(contract.examples.status_disabled_refusal);
  assert.equal(disabled.error, ERROR_TEXT.disabled);
  assert.equal(disabled.visible, false);
  assert.equal(disabled.canArm, false);
});

test("last_reason from timeout status is shown", () => {
  const session = createActionsView();
  session.applyHello(contract.examples.hello_actions_enabled);
  const view = session.applyStatus(contract.examples.status_disarmed_timeout);
  assert.equal(view.lastReason, REASON_TEXT.timeout);
  assert.equal(view.last_reason, REASON_TEXT.timeout);
  assertClean(view.lastReason);
});

test("effects only for committed allowlisted actions when visible owner", () => {
  const owner = { visible: true, owner: true };
  assert.deepEqual(applyEvent(contract.examples.event_committed, owner), {
    action: "mark",
    timestamp: 12.8,
  });
  assert.equal(applyEvent(contract.examples.event_cancelled_user, owner), null);
  assert.equal(applyEvent(contract.examples.event_ignored_unmapped, owner), null);
  assert.equal(
    applyEvent({ type: "action_event", outcome: "committed", action: "wave", timestamp: 1 }, owner),
    null,
  );
  assert.equal(applyEvent({ outcome: "committed", action: "unknown", timestamp: 1 }, owner), null);
  assert.equal(applyEvent(null, owner), null);
  assert.equal(applyEvent(contract.examples.event_committed), null);
  assert.equal(applyEvent(contract.examples.event_committed, { visible: false, owner: true }), null);
  assert.equal(applyEvent(contract.examples.event_committed, { visible: true, owner: false }), null);

  for (const action of ALLOWED_ACTIONS) {
    const effect = applyEvent({ outcome: "committed", action, timestamp: 3 }, owner);
    assert.deepEqual(effect, { action, timestamp: 3 });
  }
});

test("committed mark appends a marker string; other effects do not", () => {
  const session = createActionsView();
  session.applyHello(contract.examples.hello_actions_enabled);
  session.applyStatus(contract.examples.status_warming);
  const effect = session.applyEvent(contract.examples.event_committed);
  assert.equal(effect.action, "mark");
  const view = session.snapshot();
  assert.deepEqual(view.markers, [markerText(12.8)]);
  assert.equal(view.markers[0], "Marcador em 12.8s");

  session.applyEvent({ outcome: "committed", action: "toggle_freeze", timestamp: 14 });
  assert.equal(session.snapshot().markers.length, 1);

  session.applyStatus({ ...contract.examples.status_warming, owner: false });
  assert.equal(session.applyEvent(contract.examples.event_committed), null);
  assert.equal(session.snapshot().markers.length, 1);
});

test("Esc intent: cancel when pending, else disarm when armed, else null", () => {
  const session = createActionsView();
  session.applyHello(contract.examples.hello_actions_enabled);

  let view = session.applyStatus(contract.examples.status_pending);
  assert.equal(keyIntent("Escape", view), "action_cancel");
  assert.equal(view.canCancel, true);

  view = session.applyStatus({
    ...contract.examples.status_warming,
    mode: "armed",
    warming_until: null,
  });
  assert.equal(keyIntent("Escape", view), "action_disarm");
  assert.equal(view.canDisarm, true);
  assert.equal(view.canCancel, false);

  view = session.applyStatus(contract.examples.status_warming);
  assert.equal(keyIntent("Escape", view), "action_disarm");

  view = session.applyStatus(contract.examples.status_cooldown);
  assert.equal(keyIntent("Escape", view), "action_disarm");

  view = session.applyStatus(contract.examples.status_disarmed);
  assert.equal(keyIntent("Escape", view), null);
  assert.equal(keyIntent("Enter", view), null);

  view = session.applyStatus({ ...contract.examples.status_warming, owner: false });
  assert.equal(keyIntent("Escape", view), null);
});

test("Esc priority: recorder countdown wins over action intent", () => {
  assert.equal(
    escapePriority({ recorderCancellable: true, actionIntent: "action_cancel" }),
    "recorder",
  );
  assert.equal(
    escapePriority({ recorderCancellable: true, actionIntent: "action_disarm" }),
    "recorder",
  );
  assert.equal(
    escapePriority({ recorderCancellable: false, actionIntent: "action_disarm" }),
    "action_disarm",
  );
  assert.equal(
    escapePriority({ recorderCancellable: false, actionIntent: "action_cancel" }),
    "action_cancel",
  );
  assert.equal(escapePriority({ recorderCancellable: false, actionIntent: null }), null);
  assert.equal(escapePriority({ recorderCancellable: false }), null);
  assert.equal(escapePriority({}), null);
});

test("owner controls: arm, disarm, cancel", () => {
  const session = createActionsView();
  session.applyHello(contract.examples.hello_actions_enabled);

  let view = session.applyStatus(contract.examples.status_disarmed);
  assert.equal(view.canArm, true);
  assert.equal(view.canDisarm, false);
  assert.equal(view.canCancel, false);

  view = session.applyStatus(contract.examples.status_warming);
  assert.equal(view.canArm, true);
  assert.equal(view.canDisarm, true);
  assert.equal(view.canCancel, false);

  view = session.applyStatus(contract.examples.status_pending);
  assert.equal(view.canCancel, true);
  assert.equal(view.canDisarm, true);

  view = session.applyStatus({ ...contract.examples.status_pending, owner: false });
  assert.equal(view.canCancel, false);
  assert.equal(view.canDisarm, false);
  assert.equal(view.canArm, false);
  assert.equal(view.showControls, false);
});

test("no copy mentions confiança or percent", () => {
  const session = createActionsView();
  session.applyHello(contract.examples.hello_actions_enabled);
  for (const example of Object.values(contract.examples)) {
    if (example.type === "action_status") {
      const view = session.applyStatus(example);
      assertClean(view.modeLabel);
      assertClean(view.statusLine);
      assertClean(view.armedBanner);
      assertClean(view.error);
      assertClean(view.lastReason);
    }
  }
  for (const text of Object.values(MODE_LABELS)) assertClean(text);
  for (const text of Object.values(ERROR_TEXT)) assertClean(text);
  for (const text of Object.values(REASON_TEXT)) assertClean(text);
  assertClean(ARMED_BANNER);
  assertClean(ARMED_BANNER_REMOTE);
  assertClean(markerText(1.25));
});

test("index.html wires labelled buttons, live status, markers, and banners", () => {
  const html = fs.readFileSync(path.join(__dirname, "index.html"), "utf8");
  assert.match(html, /id="actions-panel"/);
  assert.match(html, /id="action-arm"/);
  assert.match(html, /id="action-disarm"/);
  assert.match(html, /id="action-cancel"/);
  assert.match(html, />Armar</);
  assert.match(html, />Desarmar</);
  assert.match(html, />Cancelar</);
  assert.match(html, /id="actions-status"/);
  assert.match(html, /aria-live="polite"/);
  assert.match(html, /id="actions-markers"/);
  assert.match(html, /Marcadores/);
  assert.match(html, /id="armed-banner"/);
  assert.match(html, /id="armed-banner-text"/);
  assert.match(html, /AÇÕES ARMADAS/);
  assert.match(html, /id="frozen-banner"/);
  assert.match(html, /Imagem congelada/);
  assert.match(html, /src="\/static\/actions\.js"/);
  assert.equal(/confiança/i.test(html.slice(html.indexOf("actions-panel"), html.indexOf("face-panel"))), false);
});
