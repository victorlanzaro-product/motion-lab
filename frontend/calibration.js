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

  // Raw camera-space edge → label on the mirrored preview.
  const DISPLAY_EDGES = Object.freeze({
    top: "superior",
    bottom: "inferior",
    left: "direita",
    right: "esquerda",
  });

  function displayEdge(raw) {
    return DISPLAY_EDGES[raw] || null;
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
    const labels = edges.map(displayEdge).filter(Boolean);
    if (!labels.length) return "";
    if (labels.length === 1) return `Afaste-se da borda ${labels[0]}.`;
    return `Afaste-se das bordas ${listPhrase(labels)}.`;
  }

  function partialMessage(guidance) {
    const joints = jointLabels(guidance.missing_joints);
    const edgeHint = edgePhrase(guidance.edges);
    const parts = [];
    if (joints.length) {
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
        return edgeHint ? `Afaste-se da câmera. ${edgeHint}` : "Afaste-se da câmera.";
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

  function holdProgress(guidance, helloGuidance) {
    const stableSeconds =
      helloGuidance && typeof helloGuidance.stable_seconds === "number" && helloGuidance.stable_seconds > 0
        ? helloGuidance.stable_seconds
        : DEFAULT_STABLE_SECONDS;
    const readySeconds =
      guidance && typeof guidance.ready_seconds === "number" && Number.isFinite(guidance.ready_seconds)
        ? Math.max(0, guidance.ready_seconds)
        : 0;
    return Math.min(1, readySeconds / stableSeconds);
  }

  function hasArmRaised(gestures) {
    if (!Array.isArray(gestures)) return false;
    return gestures.some((event) => event && event.name === "arm_raised");
  }

  function createSession() {
    let step = "framing";
    let notReadySince = null;

    function reset() {
      step = "framing";
      notReadySince = null;
    }

    function snapshot(guidance, helloGuidance) {
      const visible = Boolean(guidance && typeof guidance === "object");
      return {
        visible,
        step,
        stepLabel: STEP_LABELS[step],
        message: visible ? messageForStep(step, guidance) : "",
        streamWarning: visible ? streamWarning(guidance) : "",
        holdProgress: visible ? holdProgress(guidance, helloGuidance) : 0,
        canRepeat: visible && step === "done",
      };
    }

    function update(frame, helloGuidance) {
      const guidance = frame && frame.guidance;
      if (!guidance || typeof guidance !== "object") {
        return snapshot(null, helloGuidance);
      }

      const timestamp =
        frame && typeof frame.timestamp === "number" && Number.isFinite(frame.timestamp)
          ? frame.timestamp
          : null;

      if (guidance.state !== "ready") {
        if (notReadySince === null && timestamp !== null) notReadySince = timestamp;
        if (
          step !== "framing" &&
          timestamp !== null &&
          notReadySince !== null &&
          timestamp - notReadySince > OFF_READY_SECONDS
        ) {
          step = "framing";
        }
      } else {
        notReadySince = null;
      }

      const enteredGesture = step === "framing" && guidance.stable === true;
      if (enteredGesture) step = "gesture";
      // Gesture events on the same frame that first becomes stable stay at
      // "gesture" so the person actually sees the raise-your-arm instruction.
      if (step === "gesture" && !enteredGesture && hasArmRaised(frame.gestures)) {
        step = "done";
      }

      return snapshot(guidance, helloGuidance);
    }

    return { update, reset, snapshot: () => snapshot(null, null) };
  }

  const Calibration = {
    OFF_READY_SECONDS,
    DEFAULT_STABLE_SECONDS,
    STEPS,
    STEP_LABELS,
    GESTURE_PROMPT,
    DONE_MESSAGE,
    JOINT_LABELS,
    DISPLAY_EDGES,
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
