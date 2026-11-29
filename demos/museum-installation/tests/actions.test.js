import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import {
  ACTION_DEFAULTS,
  ACTION_MAPPING,
  arm,
  advance,
  cancel,
  createActionsState,
  disarm,
  emit,
  update,
} from '../actions.js';
import { mountActionsDemo } from '../actions-demo.js';

const html = readFileSync(new URL('../index.html', import.meta.url), 'utf8');
const actionsSource = readFileSync(new URL('../actions.js', import.meta.url), 'utf8');
const demoSource = readFileSync(new URL('../actions-demo.js', import.meta.url), 'utf8');

const controlIds = [
  'actions-banner', 'actions-clock', 'actions-mode', 'actions-countdown', 'actions-reason',
  'actions-arm', 'actions-disarm', 'actions-cancel', 'actions-off-frame',
  'actions-tick-01', 'actions-tick-08', 'actions-tick-10', 'actions-tick-20',
  'actions-clap', 'actions-wave', 'actions-swipe-right',
  'actions-arm-raised', 'actions-arms-crossed', 'actions-arms-open',
  'actions-log', 'actions-markers', 'actions-freeze', 'actions-panel', 'actions-visual', 'actions-scene',
];

function fakeDocument() {
  const elements = new Map(controlIds.map((id) => [id, {
    id, textContent: '', innerHTML: '', className: '', disabled: false, hidden: false,
    attributes: {}, classes: new Set(), listeners: {},
    setAttribute(name, value) { this.attributes[name] = value; },
    addEventListener(name, callback) { this.listeners[name] = callback; },
    click() { if (!this.disabled) this.listeners.click?.(); },
    classList: { toggle(name, force) { if (force) elements.get(id).classes.add(name); else elements.get(id).classes.delete(name); } },
  }]));
  return { getElementById: (id) => elements.get(id), elements };
}

function last(log) {
  return log[log.length - 1];
}

function armAndWarm(state = createActionsState()) {
  return advance(arm(state, 0), ACTION_DEFAULTS.warmup_seconds);
}

test('commit: clear mapped gesture after warming commits one visual event', () => {
  let state = armAndWarm();
  assert.equal(state.mode, 'armed');
  state = emit(state, ['clap']);
  assert.equal(state.mode, 'pending');
  assert.equal(state.pending.action, 'mark');
  assert.equal(state.pending.commit_at, 1.8);
  state = advance(state, ACTION_DEFAULTS.pending_seconds);
  assert.equal(state.mode, 'cooldown');
  assert.equal(state.log.filter((entry) => entry.outcome === 'committed').length, 1);
  const committed = last(state.log);
  assert.deepEqual(committed, {
    outcome: 'committed', action: 'mark', gesture: 'clap', reason: null, timestamp: 1.8,
  });
});

test('cancel: Cancelar during pending yields cancelled/user and returns to armed', () => {
  let state = emit(armAndWarm(), ['wave']);
  state = cancel(state, state.now);
  assert.equal(state.mode, 'armed');
  assert.equal(last(state.log).outcome, 'cancelled');
  assert.equal(last(state.log).reason, 'user');
  assert.equal(last(state.log).action, 'toggle_freeze');
});

test('ignored-while-warming: mapped gesture is ignored/warming', () => {
  const state = emit(arm(createActionsState(), 0), ['clap']);
  assert.equal(state.mode, 'warming');
  assert.deepEqual(last(state.log), {
    outcome: 'ignored', action: 'mark', gesture: 'clap', reason: 'warming', timestamp: 0,
  });
});

test('old posture gestures are ignored/unmapped while armed', () => {
  let state = armAndWarm();
  for (const gesture of ['arm_raised', 'arms_crossed', 'arms_open']) {
    state = emit(state, [gesture]);
    assert.equal(last(state.log).outcome, 'ignored');
    assert.equal(last(state.log).action, null);
    assert.equal(last(state.log).gesture, gesture);
    assert.equal(last(state.log).reason, 'unmapped');
    assert.equal(state.mode, 'armed');
    assert.equal(state.pending, null);
    assert.equal(ACTION_MAPPING[gesture], undefined);
  }
});

test('not_ready cancel: fora do quadro cancels pending with not_ready', () => {
  let state = emit(armAndWarm(), ['swipe_right']);
  assert.equal(state.mode, 'pending');
  state = update(state, state.now, [], null, 'ok');
  assert.equal(state.mode, 'armed');
  assert.equal(last(state.log).outcome, 'cancelled');
  assert.equal(last(state.log).reason, 'not_ready');
  assert.equal(last(state.log).action, 'toggle_panel');
});

test('cooldown ignore: mapped gesture during cooldown is ignored/cooldown', () => {
  let state = advance(emit(armAndWarm(), ['clap']), ACTION_DEFAULTS.pending_seconds);
  assert.equal(state.mode, 'cooldown');
  state = emit(state, ['clap']);
  assert.equal(last(state.log).outcome, 'ignored');
  assert.equal(last(state.log).reason, 'cooldown');
  assert.equal(state.log.filter((entry) => entry.outcome === 'committed').length, 1);
});

test('disarm: Desarmar cancels pending with disarm and returns to disarmed', () => {
  let state = emit(armAndWarm(), ['clap']);
  state = disarm(state, state.now, 'user');
  assert.equal(state.mode, 'disarmed');
  assert.equal(state.last_reason, 'user');
  assert.equal(last(state.log).outcome, 'cancelled');
  assert.equal(last(state.log).reason, 'disarm');
});

test('gesture never arms the engine', () => {
  const idle = emit(createActionsState(), ['clap']);
  assert.equal(idle.mode, 'disarmed');
  assert.equal(last(idle.log).reason, 'disarmed');
});

test('simulated clock is page-driven and sources never use wall-clock', () => {
  assert.doesNotMatch(actionsSource, /Date\.now|performance\.now|setTimeout|setInterval/);
  assert.doesNotMatch(demoSource, /Date\.now|performance\.now|setTimeout|setInterval/);
  const pending = emit(armAndWarm(), ['clap']);
  const jumped = update(pending, 1.5, []);
  assert.equal(jumped.mode, 'warming');
  assert.equal(last(jumped.log).outcome, 'cancelled');
  assert.equal(last(jumped.log).reason, 'gap');
  const interpolated = advance(pending, ACTION_DEFAULTS.pending_seconds);
  assert.equal(interpolated.mode, 'cooldown');
  assert.equal(last(interpolated.log).outcome, 'committed');
});

test('DOM wiring: arm, tick, commit, cancel, off-frame, cooldown, disarm', () => {
  const document = fakeDocument();
  const demo = mountActionsDemo(document);
  const get = (id) => document.getElementById(id);

  get('actions-clap').click();
  assert.equal(demo.getState().mode, 'disarmed');
  assert.match(get('actions-log').innerHTML, /ignored/);
  assert.match(get('actions-log').innerHTML, /disarmed/);

  get('actions-arm').click();
  assert.equal(demo.getState().mode, 'warming');
  assert.equal(get('actions-banner').hidden, false);
  assert.equal(get('actions-banner').textContent, 'AÇÕES ARMADAS');
  get('actions-clap').click();
  assert.match(get('actions-log').innerHTML, /ignored/);
  assert.match(get('actions-log').innerHTML, /warming/);

  get('actions-tick-10').click();
  assert.equal(demo.getState().mode, 'armed');
  get('actions-arms-crossed').click();
  assert.match(get('actions-log').innerHTML, /unmapped/);

  get('actions-clap').click();
  assert.equal(demo.getState().mode, 'pending');
  assert.equal(get('actions-cancel').disabled, false);
  get('actions-cancel').click();
  assert.equal(demo.getState().mode, 'armed');
  assert.match(get('actions-log').innerHTML, /cancelled/);
  assert.match(get('actions-log').innerHTML, /reason=user/);

  get('actions-clap').click();
  get('actions-off-frame').click();
  assert.equal(demo.getState().offFrame, true);
  assert.equal(demo.getState().mode, 'armed');
  assert.match(get('actions-log').innerHTML, /not_ready/);
  get('actions-off-frame').click();
  assert.equal(demo.getState().offFrame, false);

  get('actions-clap').click();
  get('actions-tick-08').click();
  assert.equal(demo.getState().mode, 'cooldown');
  assert.equal(demo.getState().lastVisual, 'mark');
  assert.equal(get('actions-markers').textContent, '1,800');
  assert.match(get('actions-visual').textContent, /evento visual: mark/);
  get('actions-swipe-right').click();
  assert.match(get('actions-log').innerHTML, /cooldown/);

  get('actions-disarm').click();
  assert.equal(demo.getState().mode, 'disarmed');
  assert.equal(demo.getState().last_reason, 'user');
});

test('not_ready and degraded take precedence over mode as ignore reasons', () => {
  const warming = arm(createActionsState(), 0);
  assert.equal(last(update(warming, 0, ['clap'], null, 'ok').log).reason, 'not_ready');
  assert.equal(last(update(warming, 0, ['clap'], 'ready', 'degraded').log).reason, 'degraded');
  assert.equal(last(emit(warming, ['clap']).log).reason, 'warming');

  const disarmed = createActionsState();
  assert.equal(last(update(disarmed, 0, ['clap'], null, 'ok').log).reason, 'not_ready');
  assert.equal(last(update(disarmed, 0, ['clap'], 'ready', 'degraded').log).reason, 'degraded');

  const cooling = advance(emit(armAndWarm(), ['clap']), ACTION_DEFAULTS.pending_seconds);
  assert.equal(cooling.mode, 'cooldown');
  assert.equal(last(update(cooling, cooling.now, ['clap'], null, 'ok').log).reason, 'not_ready');
  assert.equal(last(update(cooling, cooling.now, ['clap'], 'ready', 'degraded').log).reason, 'degraded');
  assert.equal(last(emit(cooling, ['clap']).log).reason, 'cooldown');
});

test('gap while warming restarts warmup and does not skip to armed', () => {
  const jumped = update(arm(createActionsState(), 0), 1.0, []);
  assert.equal(jumped.mode, 'warming');
  assert.equal(jumped.warming_until, 2.0);
});

test('page labels the actions scene as synthetic and loads only local modules', () => {
  assert.match(html, /SIMULAÇÃO/);
  assert.match(html, /não valida reconhecimento/i);
  assert.match(html, /<script type="module" src="\.\/actions-demo\.js"><\/script>/);
  assert.doesNotMatch(html, /https?:\/\/|\bfetch\s*\(|\bWebSocket\b|getUserMedia|localStorage|sessionStorage/i);
  assert.equal(ACTION_DEFAULTS.warmup_seconds, 1);
  assert.equal(ACTION_DEFAULTS.pending_seconds, 0.8);
  assert.equal(ACTION_DEFAULTS.cooldown_seconds, 2);
});
