import {
  ACTION_DEFAULTS,
  ACTION_MAPPING,
  arm,
  advance,
  cancel,
  countdown,
  createActionsState,
  disarm,
  emit,
} from './actions.js';

function formatTime(value) {
  return value.toFixed(3).replace('.', ',');
}

function formatOutcome(entry) {
  const reason = entry.reason ? ` reason=${entry.reason}` : '';
  const action = entry.action ? ` ${entry.action}` : '';
  const gesture = entry.gesture ? ` ← ${entry.gesture}` : '';
  return `${entry.outcome}${action}${gesture}${reason} @ ${formatTime(entry.timestamp)}`;
}

export function createActionsUiState() {
  return {
    engine: createActionsState(),
    offFrame: false,
    freeze: false,
    panelOpen: false,
    markers: [],
    lastVisual: null,
  };
}

function applyCommitted(ui, entry) {
  if (entry.outcome !== 'committed') return ui;
  const markers = entry.action === 'mark' ? [...ui.markers, entry.timestamp] : ui.markers;
  const freeze = entry.action === 'toggle_freeze' ? !ui.freeze : ui.freeze;
  const panelOpen = entry.action === 'toggle_panel' ? !ui.panelOpen : ui.panelOpen;
  return { ...ui, markers, freeze, panelOpen, lastVisual: entry.action };
}

function withEngine(ui, engine) {
  let next = { ...ui, engine };
  for (const entry of engine.lastOutcomes) next = applyCommitted(next, entry);
  return next;
}

export function mountActionsDemo(document) {
  let ui = createActionsUiState();
  const byId = (id) => document.getElementById(id);
  const guidance = () => (ui.offFrame ? null : 'ready');

  function render() {
    const { engine } = ui;
    const left = countdown(engine);
    byId('actions-clock').textContent = `${formatTime(engine.now)} s`;
    byId('actions-mode').textContent = engine.mode;
    byId('actions-banner').hidden = engine.mode === 'disarmed';
    byId('actions-banner').textContent = engine.mode === 'disarmed' ? '' : 'AÇÕES ARMADAS';
    byId('actions-cancel').disabled = engine.mode !== 'pending';
    byId('actions-off-frame').setAttribute('aria-pressed', String(ui.offFrame));
    byId('actions-freeze').textContent = ui.freeze ? 'congelada' : 'ao vivo';
    byId('actions-panel').textContent = ui.panelOpen ? 'aberto' : 'fechado';
    byId('actions-markers').textContent = ui.markers.length
      ? ui.markers.map((stamp) => formatTime(stamp)).join(', ')
      : 'nenhum';
    byId('actions-scene').classList.toggle('frozen', ui.freeze);
    byId('actions-scene').classList.toggle('panel-open', ui.panelOpen);
    byId('actions-visual').classList.toggle('active', ui.lastVisual != null && engine.mode === 'cooldown');
    if (engine.mode === 'pending') {
      byId('actions-countdown').textContent = `pendente ${engine.pending.action} · confirma em ${formatTime(left)} s`;
    } else if (engine.mode === 'warming') {
      byId('actions-countdown').textContent = `aquecendo · ${formatTime(left)} s`;
    } else if (engine.mode === 'cooldown') {
      byId('actions-countdown').textContent = `espera · ${formatTime(left)} s`;
    } else if (engine.mode === 'armed') {
      byId('actions-countdown').textContent = 'armada · aguardando gesto sintético';
    } else {
      byId('actions-countdown').textContent = 'desarmada · Armar nunca acontece por gesto';
    }
    byId('actions-reason').textContent = engine.last_reason ? engine.last_reason : '—';
    const visual = byId('actions-visual');
    if (ui.lastVisual && engine.mode === 'cooldown') {
      visual.textContent = `evento visual: ${ui.lastVisual}`;
    } else if (engine.mode === 'pending') {
      visual.textContent = 'contagem do pendente';
    } else {
      visual.textContent = ui.offFrame ? 'fora do quadro' : 'sem evento visual';
    }
    const log = engine.log.length
      ? engine.log.map((entry) => `<li>${formatOutcome(entry)}</li>`).join('')
      : '<li>nenhum outcome ainda</li>';
    byId('actions-log').innerHTML = log;
  }

  byId('actions-arm').addEventListener('click', () => {
    ui = withEngine(ui, arm(ui.engine, ui.engine.now));
    render();
  });
  byId('actions-disarm').addEventListener('click', () => {
    ui = withEngine(ui, disarm(ui.engine, ui.engine.now, 'user'));
    render();
  });
  byId('actions-cancel').addEventListener('click', () => {
    ui = withEngine(ui, cancel(ui.engine, ui.engine.now));
    render();
  });
  byId('actions-off-frame').addEventListener('click', () => {
    ui = { ...ui, offFrame: !ui.offFrame };
    ui = withEngine(ui, emit(ui.engine, [], guidance()));
    render();
  });
  const ticks = { 'actions-tick-01': 0.1, 'actions-tick-08': 0.8, 'actions-tick-10': 1.0, 'actions-tick-20': 2.0 };
  for (const [id, delta] of Object.entries(ticks)) {
    byId(id).addEventListener('click', () => {
      ui = withEngine(ui, advance(ui.engine, delta, { guidance_state: guidance() }));
      render();
    });
  }
  const gestures = {
    'actions-clap': 'clap',
    'actions-wave': 'wave',
    'actions-swipe-right': 'swipe_right',
    'actions-arm-raised': 'arm_raised',
    'actions-arms-crossed': 'arms_crossed',
    'actions-arms-open': 'arms_open',
  };
  for (const [id, gesture] of Object.entries(gestures)) {
    byId(id).addEventListener('click', () => {
      ui = withEngine(ui, emit(ui.engine, [gesture], guidance()));
      render();
    });
  }

  render();
  return {
    getState: () => ({
      ...ui.engine,
      pending: ui.engine.pending && { ...ui.engine.pending },
      log: ui.engine.log.map((entry) => ({ ...entry })),
      offFrame: ui.offFrame,
      freeze: ui.freeze,
      panelOpen: ui.panelOpen,
      markers: [...ui.markers],
      lastVisual: ui.lastVisual,
      mapping: { ...ACTION_MAPPING },
      defaults: { ...ACTION_DEFAULTS },
    }),
  };
}

if (typeof document !== 'undefined') mountActionsDemo(document);
