/* Sprint 19 — guided calibration view model (pure, no DOM).
 *
 * Guidance arrives already decided on the wire. This module only turns that
 * payload into PT-BR copy, a framing → gesture → done step machine, and a
 * hold-progress fraction. It never computes pose features or distances.
 *
 * `edges` on the payload are RAW (unmirrored). Display flips left/right so
 * the instruction matches the mirrored camera image the person is looking at.
 */

(function (global) {
  "use strict";

  const OFF_READY_SECONDS = 1.0;
  const DEFAULT_STABLE_SECONDS = 1.0;

  const STEPS = Object.freeze(["framing", "gesture", "done"]);

  const STEP_LABELS = Object.freeze({
    framing: "Enquadramento",
    gesture: "Gesto",
    done: "Concluído",
  });

  const GESTURE_PROMPT = "Levante um braço acima do ombro.";
  const DONE_MESSAGE = "Calibração concluída.";

  const JOINT_LABELS = Object.freeze({
    LEFT_SHOULDER: "ombro esquerdo",
    LEFT_ELBOW: "cotovelo esquerdo",
    LEFT_WRIST: "punho esquerdo",
    RIGHT_SHOULDER: "ombro direito",
    RIGHT_ELBOW: "cotovelo direito",
    RIGHT_WRIST: "punho direito",
  });

  // Raw camera-space edge → actionable direction on the mirrored preview.
  const EDGE_INSTRUCTIONS = Object.freeze({
    top: "Afaste-se um pouco ou abaixe a câmera.",
    bottom: "Afaste-se da câmera para mostrar os braços inteiros.",
    left: "Vá um pouco para a direita.",
    right: "Vá um pouco para a esquerda.",
  });

  function displayEdge(raw) {
    return raw === "left" ? "direita" : raw === "right" ? "esquerda" :
      raw === "top" ? "superior" : raw === "bottom" ? "inferior" : null;
  }

  function listPhrase(items) {
    if (!items.length) return "";
    if (items.length === 1) return items[0];
    if (items.length === 2) return `${items[0]} e ${items[1]}`;
    return `${items.slice(0, -1).join(", ")} e ${items[items.length - 1]}`;
  }

  function jointLabels(names) {
    if (!Array.isArray(names)) return [];
    return names.map((name) => JOINT_LABELS[name] || name).filter(Boolean);
  }

  function edgePhrase(edges) {
    if (!Array.isArray(edges) || !edges.length) return "";
    return [...new Set(edges.map((edge) => EDGE_INSTRUCTIONS[edge]).filter(Boolean))].join(" ");
  }

  function partialMessage(guidance) {
    const joints = jointLabels(guidance.missing_joints);
    const edgeHint = edgePhrase(guidance.edges);
    const parts = [];
    if (joints.length >= 3) {
      parts.push("Braços fora do quadro.");
    } else if (joints.length) {
      const listed = listPhrase(joints);
      const verb = joints.length === 1 ? "não está visível" : "não estão visíveis";
      parts.push(`${listed.charAt(0).toUpperCase()}${listed.slice(1)} ${verb}.`);
    }
    if (edgeHint) parts.push(edgeHint);
    if (!parts.length) return "Mostre os dois braços por inteiro.";
    return parts.join(" ");
  }

  function messageFor(guidance) {
    if (!guidance || typeof guidance !== "object") return "";
    switch (guidance.state) {
      case "no_body":
        return "Nenhuma pessoa detectada.";
      case "partial":
        return partialMessage(guidance);
      case "too_far":
        return "Aproxime-se da câmera.";
      case "too_close": {
        const edgeHint = edgePhrase(guidance.edges);
        return edgeHint || "Afaste-se da câmera.";
      }
      case "ready":
        return guidance.stable ? "Enquadramento estável." : "Mantenha a posição.";
      default:
        return "Ajuste o enquadramento.";
    }
  }

  function messageForStep(step, guidance) {
    if (step === "done") return DONE_MESSAGE;
    if (step === "gesture" && guidance && guidance.state === "ready") return GESTURE_PROMPT;
    return messageFor(guidance);
  }

  function streamWarning(guidance) {
    if (!guidance || guidance.stream !== "degraded") return "";
    return "A captura está lenta. O enquadramento pode oscilar.";
  }

  function stableSecondsFrom(helloGuidance) {
    if (helloGuidance && typeof helloGuidance.stable_seconds === "number" && helloGuidance.stable_seconds > 0) {
      return helloGuidance.stable_seconds;
    }
    return DEFAULT_STABLE_SECONDS;
  }

  function readySecondsFrom(guidance) {
    if (guidance && typeof guidance.ready_seconds === "number" && Number.isFinite(guidance.ready_seconds)) {
      return Math.max(0, guidance.ready_seconds);
    }
    return 0;
  }

  // `clock.holdFloor` + `clock.timestamp` cap the bar after a reset so the
  // server's still-counting ready_seconds cannot skip the fresh hold.
  function holdProgress(guidance, helloGuidance, clock) {
    const stableSeconds = stableSecondsFrom(helloGuidance);
    const readySeconds = readySecondsFrom(guidance);
    if (clock && clock.awaitingFloor) return 0;
    if (
      clock &&
      typeof clock.holdFloor === "number" &&
      typeof clock.timestamp === "number" &&
      Number.isFinite(clock.holdFloor) &&
      Number.isFinite(clock.timestamp)
    ) {
      const elapsed = Math.max(0, clock.timestamp - clock.holdFloor);
      return Math.min(1, Math.min(readySeconds, elapsed) / stableSeconds);
    }
    return Math.min(1, readySeconds / stableSeconds);
  }

  function hasArmRaised(gestures) {
    if (!Array.isArray(gestures)) return false;
    return gestures.some((event) => event && event.name === "arm_raised");
  }

  function createSession() {
    let step = "framing";
    let notReadySince = null;
    let holdFloor = null;
    let awaitingFloor = false;
    let lastGuidance = null;
    let lastHello = null;
    let lastTimestamp = null;

    function reset() {
      step = "framing";
      notReadySince = null;
      holdFloor = null;
      awaitingFloor = true;
    }

    function snapshot(guidance, helloGuidance, timestamp) {
      const visible = Boolean(guidance && typeof guidance === "object");
      return {
        visible,
        step,
        stepLabel: STEP_LABELS[step],
        message: visible ? messageForStep(step, guidance) : "",
        streamWarning: visible ? streamWarning(guidance) : "",
        holdProgress: visible
          ? holdProgress(guidance, helloGuidance, {
              holdFloor,
              timestamp,
              awaitingFloor,
            })
          : 0,
        canRepeat: visible && step === "done",
      };
    }

    function update(frame, helloGuidance) {
      const guidance = frame && frame.guidance;
      lastHello = helloGuidance || null;
      if (!guidance || typeof guidance !== "object") {
        lastGuidance = null;
        return snapshot(null, helloGuidance, lastTimestamp);
      }
      lastGuidance = guidance;

      const timestamp =
        frame && typeof frame.timestamp === "number" && Number.isFinite(frame.timestamp)
          ? frame.timestamp
          : null;

      // Non-numeric timestamps are ignored for timers and transitions so a
      // bad clock cannot freeze or skip the hold.
      if (timestamp === null) {
        return snapshot(guidance, helloGuidance, lastTimestamp);
      }
      lastTimestamp = timestamp;

      if (awaitingFloor) {
        holdFloor = timestamp;
        awaitingFloor = false;
      }

      if (guidance.state !== "ready") {
        if (step === "framing") holdFloor = timestamp;
        if (notReadySince === null) notReadySince = timestamp;
        if (
          step === "gesture" &&
          notReadySince !== null &&
          timestamp - notReadySince > OFF_READY_SECONDS
        ) {
          step = "framing";
          holdFloor = timestamp;
          notReadySince = timestamp;
        }
      } else {
        notReadySince = null;
      }

      const heldLongEnough =
        holdFloor === null || timestamp - holdFloor >= stableSecondsFrom(helloGuidance);
      const enteredGesture = step === "framing" && guidance.stable === true && heldLongEnough;
      if (enteredGesture) step = "gesture";
      // Gesture events on the same frame that first becomes stable stay at
      // "gesture" so the person actually sees the raise-your-arm instruction.
      if (step === "gesture" && !enteredGesture && hasArmRaised(frame.gestures)) {
        step = "done";
      }

      return snapshot(guidance, helloGuidance, timestamp);
    }

    return {
      update,
      reset,
      snapshot: () => snapshot(lastGuidance, lastHello, lastTimestamp),
    };
  }

  const Calibration = {
    OFF_READY_SECONDS,
    DEFAULT_STABLE_SECONDS,
    STEPS,
    STEP_LABELS,
    GESTURE_PROMPT,
    DONE_MESSAGE,
    JOINT_LABELS,
    EDGE_INSTRUCTIONS,
    messageFor,
    messageForStep,
    displayEdge,
    streamWarning,
    holdProgress,
    hasArmRaised,
    createSession,
  };

  if (typeof module !== "undefined" && module.exports) {
    module.exports = Calibration;
  } else {
    global.Calibration = Calibration;
  }
})(typeof window !== "undefined" ? window : globalThis);
