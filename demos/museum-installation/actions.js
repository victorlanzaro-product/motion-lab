export const ACTION_MAPPING = {
  arm_raised: 'mark',
  arms_crossed: 'toggle_freeze',
  arms_open: 'toggle_panel',
};

export const ACTION_DEFAULTS = {
  warmup_seconds: 1.0,
  pending_seconds: 0.8,
  cooldown_seconds: 2.0,
  armed_timeout_seconds: 60.0,
  max_gap: 0.30,
};

export const FRAME_STEP = 0.1;

export function round3(value) {
  return Math.round(value * 1000) / 1000;
}

export function createActionsState() {
  return {
    now: 0,
    last: null,
    mode: 'disarmed',
    pending: null,
    warming_until: null,
    cooldown_until: null,
    expires_at: null,
    last_reason: null,
    lastOutcomes: [],
    log: [],
  };
}

function outcome(fields) {
  return {
    outcome: fields.outcome,
    action: fields.action ?? null,
    gesture: fields.gesture ?? null,
    reason: fields.reason ?? null,
    timestamp: fields.timestamp,
  };
}

function append(state, outcomes) {
  return { ...state, lastOutcomes: outcomes, log: [...state.log, ...outcomes] };
}

export function arm(state, now = state.now) {
  now = round3(now);
  if (state.mode === 'disarmed') {
    return append({
      ...state,
      now,
      last: now,
      mode: 'warming',
      pending: null,
      warming_until: round3(now + ACTION_DEFAULTS.warmup_seconds),
      cooldown_until: null,
      expires_at: round3(now + ACTION_DEFAULTS.armed_timeout_seconds),
      last_reason: null,
    }, []);
  }
  return append({
    ...state,
    now,
    last: now,
    expires_at: round3(now + ACTION_DEFAULTS.armed_timeout_seconds),
  }, []);
}

export function cancel(state, now = state.now) {
  now = round3(now);
  if (state.mode !== 'pending' || !state.pending) {
    return append({ ...state, now, last: now }, []);
  }
  const cancelled = outcome({
    outcome: 'cancelled',
    action: state.pending.action,
    gesture: state.pending.gesture,
    reason: 'user',
    timestamp: now,
  });
  return append({
    ...state,
    now,
    last: now,
    mode: 'armed',
    pending: null,
  }, [cancelled]);
}

export function disarm(state, now = state.now, reason = 'user') {
  now = round3(now);
  const outcomes = [];
  if (state.mode === 'pending' && state.pending) {
    outcomes.push(outcome({
      outcome: 'cancelled',
      action: state.pending.action,
      gesture: state.pending.gesture,
      reason: reason === 'user' ? 'disarm' : reason,
      timestamp: now,
    }));
  }
  return append({
    ...state,
    now,
    last: now,
    mode: 'disarmed',
    pending: null,
    warming_until: null,
    cooldown_until: null,
    expires_at: null,
    last_reason: reason,
  }, outcomes);
}

export function update(state, timestamp, gestures = [], guidance_state = 'ready', stream = 'ok') {
  timestamp = round3(timestamp);
  const outcomes = [];
  let next = {
    ...state,
    now: timestamp,
    pending: state.pending ? { ...state.pending } : null,
  };

  if (next.last != null && timestamp - next.last > ACTION_DEFAULTS.max_gap) {
    if (next.mode === 'pending' && next.pending) {
      outcomes.push(outcome({
        outcome: 'cancelled',
        action: next.pending.action,
        gesture: next.pending.gesture,
        reason: 'gap',
        timestamp,
      }));
      next.pending = null;
    }
    if (next.mode === 'armed' || next.mode === 'pending' || next.mode === 'cooldown') {
      next.mode = 'warming';
      next.warming_until = round3(timestamp + ACTION_DEFAULTS.warmup_seconds);
      next.cooldown_until = null;
      next.pending = null;
    }
  }

  if (next.expires_at != null && timestamp >= next.expires_at) {
    if (next.mode === 'pending' && next.pending) {
      outcomes.push(outcome({
        outcome: 'cancelled',
        action: next.pending.action,
        gesture: next.pending.gesture,
        reason: 'timeout',
        timestamp,
      }));
      next.pending = null;
    }
    next.mode = 'disarmed';
    next.last_reason = 'timeout';
    next.warming_until = null;
    next.cooldown_until = null;
    next.expires_at = null;
  }

  if (next.mode === 'warming' && next.warming_until != null && timestamp >= next.warming_until) {
    next.mode = 'armed';
    next.warming_until = null;
  }
  if (next.mode === 'cooldown' && next.cooldown_until != null && timestamp >= next.cooldown_until) {
    next.mode = 'armed';
    next.cooldown_until = null;
  }

  let startedPending = false;
  if (next.mode === 'pending' && next.pending) {
    if (guidance_state !== 'ready') {
      outcomes.push(outcome({
        outcome: 'cancelled',
        action: next.pending.action,
        gesture: next.pending.gesture,
        reason: 'not_ready',
        timestamp,
      }));
      next.pending = null;
      next.mode = 'armed';
    } else if (stream === 'degraded') {
      outcomes.push(outcome({
        outcome: 'cancelled',
        action: next.pending.action,
        gesture: next.pending.gesture,
        reason: 'degraded',
        timestamp,
      }));
      next.pending = null;
      next.mode = 'armed';
    } else if (timestamp >= next.pending.commit_at) {
      outcomes.push(outcome({
        outcome: 'committed',
        action: next.pending.action,
        gesture: next.pending.gesture,
        reason: null,
        timestamp,
      }));
      next.mode = 'cooldown';
      next.cooldown_until = round3(timestamp + ACTION_DEFAULTS.cooldown_seconds);
      next.expires_at = round3(timestamp + ACTION_DEFAULTS.armed_timeout_seconds);
      next.pending = null;
    }
  }

  for (const gesture of gestures) {
    const mapped = ACTION_MAPPING[gesture] ?? null;
    if (mapped == null) {
      outcomes.push(outcome({ outcome: 'ignored', action: null, gesture, reason: 'unmapped', timestamp }));
      continue;
    }
    if (next.mode === 'armed' && next.pending == null && !startedPending) {
      if (guidance_state !== 'ready') {
        outcomes.push(outcome({ outcome: 'ignored', action: mapped, gesture, reason: 'not_ready', timestamp }));
        continue;
      }
      if (stream === 'degraded') {
        outcomes.push(outcome({ outcome: 'ignored', action: mapped, gesture, reason: 'degraded', timestamp }));
        continue;
      }
      next.mode = 'pending';
      next.pending = {
        action: mapped,
        gesture,
        commit_at: round3(timestamp + ACTION_DEFAULTS.pending_seconds),
      };
      startedPending = true;
      continue;
    }
    const reason = next.mode === 'armed' ? 'pending' : next.mode;
    outcomes.push(outcome({ outcome: 'ignored', action: mapped, gesture, reason, timestamp }));
  }

  next.last = timestamp;
  return append(next, outcomes);
}

export function advance(state, delta, options = {}) {
  const frameStep = options.frameStep ?? FRAME_STEP;
  const target = round3(state.now + delta);
  const gestures = options.gestures ?? [];
  const guidance_state = options.guidance_state === undefined ? 'ready' : options.guidance_state;
  const stream = options.stream ?? 'ok';
  if (delta <= 0) {
    return update(state, target, gestures, guidance_state, stream);
  }
  let next = state;
  let cursor = state.now;
  while (cursor < target) {
    const stepTo = round3(Math.min(cursor + frameStep, target));
    const atEnd = stepTo === target;
    next = update(next, stepTo, atEnd ? gestures : [], guidance_state, stream);
    cursor = stepTo;
  }
  return next;
}

export function emit(state, gestures, guidance_state = 'ready', stream = 'ok') {
  return update(state, state.now, gestures, guidance_state, stream);
}

export function countdown(state) {
  if (state.mode === 'warming' && state.warming_until != null) {
    return round3(Math.max(0, state.warming_until - state.now));
  }
  if (state.mode === 'pending' && state.pending) {
    return round3(Math.max(0, state.pending.commit_at - state.now));
  }
  if (state.mode === 'cooldown' && state.cooldown_until != null) {
    return round3(Math.max(0, state.cooldown_until - state.now));
  }
  return null;
}
