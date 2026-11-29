/* Sprint 20 — gesture actions view model (pure, no DOM).
 *
 * The server owns modes, pending timers, and commit. This module only reduces
 * `hello.actions`, `action_status`, `action_event`, and `frame.timestamp` into
 * PT-BR copy and a small effect descriptor. Countdown uses the pipeline clock
 * from the last frame, never wall time.
 */

(function (global) {
  "use strict";

  const ALLOWED_ACTIONS = Object.freeze(["mark", "toggle_freeze", "toggle_panel"]);
  const ALLOWED = new Set(ALLOWED_ACTIONS);

  const ARMED_BANNER = "AÇÕES ARMADAS";
  const ARMED_BANNER_REMOTE = "AÇÕES ARMADAS em outra aba";

  const MODE_LABELS = Object.freeze({
    disarmed: "Desarmada",
    warming: "Aquecendo",
    armed: "Armada",
    pending: "Pendente",
    cooldown: "Espera",
  });

  const ERROR_TEXT = Object.freeze({
    disabled: "Ações desligadas neste servidor.",
    busy: "Outra aba já armou as ações.",
    no_frame: "Câmera ainda não está ao vivo.",
    not_owner: "Só a aba que armou pode controlar.",
    nothing_pending: "Nada pendente para cancelar.",
  });

  const REASON_TEXT = Object.freeze({
    user: "Cancelado pelo usuário.",
    disarm: "Desarmada.",
    not_ready: "Enquadramento instável.",
    degraded: "Captura lenta.",
    gap: "Pausa na captura.",
    reconnect: "Câmera reconectou.",
    owner_left: "A aba que armou saiu.",
    timeout: "Tempo esgotado.",
  });

  const ACTION_LABELS = Object.freeze({
    mark: "marcar",
    toggle_freeze: "congelar imagem",
    toggle_panel: "painel de calibração",
  });

  function formatSeconds(value) {
    if (typeof value !== "number" || !Number.isFinite(value)) return "0";
    const rounded = Math.round(value * 1000) / 1000;
    return String(rounded);
  }

  function markerText(timestamp) {
    return `Marcador em ${formatSeconds(timestamp)}s`;
  }

  function isHelloActions(value) {
    return Boolean(value && typeof value === "object" && typeof value.enabled === "boolean");
  }

  function extractHelloActions(hello) {
    if (!hello || typeof hello !== "object") return null;
    if (isHelloActions(hello.actions)) return hello.actions;
    if (isHelloActions(hello) && hello.mapping !== undefined && hello.type === undefined) {
      return hello;
    }
    return null;
  }

  function applyEvent(event, view) {
    if (!view || !view.visible || !view.owner) return null;
    if (!event || typeof event !== "object") return null;
    if (event.outcome !== "committed") return null;
    if (!ALLOWED.has(event.action)) return null;
    return { action: event.action, timestamp: event.timestamp };
  }

  function keyIntent(key, view) {
    if (key !== "Escape" || !view) return null;
    if (view.canCancel) return "action_cancel";
    if (view.canDisarm) return "action_disarm";
    return null;
  }

  // Recorder countdown is about to write samples — it wins over action Esc.
  function escapePriority(input) {
    const opts = input || {};
    if (opts.recorderCancellable) return "recorder";
    return opts.actionIntent || null;
  }

  function createActionsView() {
    let helloActions = null;
    let status = null;
    let lastFrameTimestamp = null;
    let markers = [];

    function reset() {
      helloActions = null;
      status = null;
      lastFrameTimestamp = null;
      markers = [];
    }

    function applyHello(hello) {
      helloActions = extractHelloActions(hello);
      return snapshot();
    }

    function applyStatus(message) {
      if (!message || typeof message !== "object") return snapshot();
      if (message.type && message.type !== "action_status") return snapshot();
      status = message;
      return snapshot();
    }

    function applyFrame(frame) {
      const timestamp = frame && frame.timestamp;
      if (typeof timestamp === "number" && Number.isFinite(timestamp)) {
        lastFrameTimestamp = timestamp;
      }
      return snapshot();
    }

    function applyIncomingEvent(event) {
      const effect = applyEvent(event, snapshot());
      if (effect && effect.action === "mark") {
        markers = markers.concat(markerText(effect.timestamp));
      }
      return effect;
    }

    function snapshot() {
      const helloEnabled = helloActions ? Boolean(helloActions.enabled) : null;
      const statusEnabled = status && typeof status.enabled === "boolean" ? status.enabled : null;
      const visible =
        helloEnabled === false || statusEnabled === false
          ? false
          : helloEnabled === true || statusEnabled === true;
      const mode = (status && status.mode) || "disarmed";
      const owner = Boolean(status && status.owner);
      const pending = status && status.pending && typeof status.pending === "object" ? status.pending : null;
      const errorCode = status && typeof status.error === "string" ? status.error : null;
      const lastReasonCode = status && typeof status.last_reason === "string" ? status.last_reason : null;

      let pendingRemaining = null;
      if (pending && typeof pending.commit_at === "number" && Number.isFinite(pending.commit_at)) {
        if (typeof lastFrameTimestamp === "number" && Number.isFinite(lastFrameTimestamp)) {
          pendingRemaining = Math.max(
            0,
            Math.round((pending.commit_at - lastFrameTimestamp) * 1000) / 1000,
          );
        }
      }

      const canArm = visible && (mode === "disarmed" || owner) && errorCode !== "disabled";
      const canDisarm = visible && owner && mode !== "disarmed";
      const canCancel = visible && owner && mode === "pending" && Boolean(pending);
      const showControls = visible && (owner || mode === "disarmed");
      let armedBanner = "";
      if (visible && mode !== "disarmed") {
        armedBanner = owner ? ARMED_BANNER : ARMED_BANNER_REMOTE;
      }
      const error = errorCode ? ERROR_TEXT[errorCode] || "" : "";
      const lastReason = lastReasonCode ? REASON_TEXT[lastReasonCode] || lastReasonCode : "";
      const modeLabel = MODE_LABELS[mode] || mode;

      let statusLine = "";
      if (error) statusLine = error;
      else if (pending && pendingRemaining !== null) {
        const actionLabel = ACTION_LABELS[pending.action] || pending.action;
        statusLine = `${actionLabel} em ${formatSeconds(pendingRemaining)}s`;
      } else if (pending) {
        statusLine = ACTION_LABELS[pending.action] || "Pendente";
      } else if (lastReason && mode === "disarmed") {
        statusLine = lastReason;
      } else {
        statusLine = modeLabel;
      }

      return {
        visible,
        mode,
        modeLabel,
        owner,
        armedBanner,
        canArm,
        canDisarm,
        canCancel,
        showControls,
        pendingRemaining,
        error,
        lastReason,
        last_reason: lastReason,
        markers: markers.slice(),
        statusLine,
      };
    }

    return {
      applyHello,
      applyStatus,
      applyFrame,
      applyEvent: applyIncomingEvent,
      snapshot,
      reset,
    };
  }

  const Actions = {
    ALLOWED_ACTIONS,
    ARMED_BANNER,
    ARMED_BANNER_REMOTE,
    MODE_LABELS,
    ERROR_TEXT,
    REASON_TEXT,
    applyEvent,
    keyIntent,
    escapePriority,
    markerText,
    createActionsView,
  };

  if (typeof module !== "undefined" && module.exports) {
    module.exports = Actions;
  } else {
    global.Actions = Actions;
  }
})(typeof window !== "undefined" ? window : globalThis);
