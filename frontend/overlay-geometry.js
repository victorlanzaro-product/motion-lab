/* Canvas-independent geometry for the mirrored, DPR-aware overlay. */
(function (global) {
  "use strict";

  function isInFrame(point) {
    return Boolean(point && Number.isFinite(point.x) && Number.isFinite(point.y) &&
      point.x >= 0 && point.x <= 1 && point.y >= 0 && point.y <= 1);
  }

  function isVisible(point, threshold) {
    return isInFrame(point) && Number.isFinite(point.v) && point.v >= threshold;
  }

  function layoutPoint(point, width, height, mirror = true) {
    if (!isInFrame(point) || !(width > 0) || !(height > 0)) return null;
    const x = mirror ? 1 - point.x : point.x;
    return [x * (width - 1), point.y * (height - 1)];
  }

  function backingSize(width, height, dpr = 1) {
    const scale = Number.isFinite(dpr) ? Math.max(1, dpr) : 1;
    return { width: Math.round(width * scale), height: Math.round(height * scale), scale };
  }

  const OverlayGeometry = { isInFrame, isVisible, layoutPoint, backingSize };
  if (typeof module !== "undefined" && module.exports) module.exports = OverlayGeometry;
  else global.OverlayGeometry = OverlayGeometry;
})(typeof window !== "undefined" ? window : globalThis);
