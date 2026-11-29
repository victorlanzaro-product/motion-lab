/* Latest-frame decoder and painter. Keeps at most one pending frame and only
 * publishes a decoded bitmap on an animation frame if it is still current. */
(function (global) {
  "use strict";

  function createRenderScheduler({ decode, scheduleFrame, draw, onError = () => {} }) {
    let pending = null;
    let busy = false;
    let paused = false;

    function close(bitmap) {
      if (bitmap && typeof bitmap.close === "function") bitmap.close();
    }

    function pump() {
      if (busy || paused || !pending) return;
      busy = true;
      const message = pending;
      pending = null;

      Promise.resolve()
        .then(() => decode(message))
        .then((bitmap) => {
          if (paused || pending) {
            close(bitmap);
            busy = false;
            pump();
            return;
          }
          scheduleFrame(() => {
            if (paused || pending) {
              close(bitmap);
              busy = false;
              pump();
              return;
            }
            try {
              draw(message, bitmap);
            } catch (error) {
              onError(error, message);
            } finally {
              close(bitmap);
              busy = false;
              pump();
            }
          });
        })
        .catch((error) => {
          onError(error, message);
          busy = false;
          pump();
        });
    }

    return {
      submit(message) {
        if (paused) return;
        pending = message;
        pump();
      },
      setPaused(value) {
        paused = Boolean(value);
        if (paused) pending = null;
        else pump();
      },
    };
  }

  const RenderScheduler = { createRenderScheduler };
  if (typeof module !== "undefined" && module.exports) module.exports = RenderScheduler;
  else global.RenderScheduler = RenderScheduler;
})(typeof window !== "undefined" ? window : globalThis);
