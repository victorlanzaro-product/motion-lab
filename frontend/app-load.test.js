"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const frontend = __dirname;
const html = fs.readFileSync(path.join(frontend, "index.html"), "utf8");
const appSource = fs.readFileSync(path.join(frontend, "app.js"), "utf8");
const scripts = Array.from(html.matchAll(/<script\s+src="([^"]+)"\s*><\/script>/g), (match) => match[1]);

function makeCanvasContext() {
  return {
    setTransform() {}, save() {}, restore() {}, translate() {}, scale() {}, drawImage() {},
    fillRect() {}, beginPath() {}, moveTo() {}, lineTo() {}, stroke() {}, fill() {}, arc() {},
    strokeText() {}, fillText() {}, setLineDash() {},
  };
}

function makeElement(tagName = "DIV") {
  const classes = new Set();
  const children = [];
  const element = {
    tagName,
    className: "",
    textContent: "",
    value: "",
    checked: false,
    disabled: false,
    hidden: false,
    width: 640,
    height: 360,
    dataset: {},
    style: {},
    children,
    classList: {
      add: (...names) => names.forEach((name) => classes.add(name)),
      remove: (...names) => names.forEach((name) => classes.delete(name)),
      toggle: (name, force) => {
        const enabled = force === undefined ? !classes.has(name) : Boolean(force);
        if (enabled) classes.add(name);
        else classes.delete(name);
        return enabled;
      },
      contains: (name) => classes.has(name),
    },
    addEventListener() {},
    dispatchEvent() {},
    setAttribute() {},
    getAttribute() { return null; },
    closest() { return null; },
    focus() {},
    appendChild(child) { children.push(child); return child; },
    append(...items) { children.push(...items); },
    prepend(child) { children.unshift(child); },
    replaceChildren(...items) { children.splice(0, children.length, ...items); },
    querySelector() { return null; },
    querySelectorAll() { return []; },
    getContext() { return makeCanvasContext(); },
    remove() {},
  };
  Object.defineProperty(element, "lastChild", { get: () => children.at(-1) || null });
  return element;
}

function loadFrontend(appSourceOverride = null) {
  const elements = new Map();
  const sockets = [];
  const document = {
    getElementById(id) {
      if (!elements.has(id)) elements.set(id, makeElement(id === "view" ? "CANVAS" : "DIV"));
      return elements.get(id);
    },
    createElement(tagName) { return makeElement(tagName.toUpperCase()); },
    querySelectorAll() { return []; },
    addEventListener() {},
  };
  class FakeWebSocket {
    static OPEN = 1;
    constructor(url) {
      this.url = url;
      this.readyState = 0;
      sockets.push(this);
    }
    close() {}
    send() {}
  }
  class FakeImage {}
  class FakeEvent {
    constructor(type) { this.type = type; }
  }
  const window = {
    devicePixelRatio: 2,
    location: { protocol: "http:", host: "localhost:8001" },
  };
  const sandbox = {
    document,
    window,
    location: window.location,
    WebSocket: FakeWebSocket,
    Image: FakeImage,
    Event: FakeEvent,
    fetch: async () => ({ ok: false, status: 404 }),
    requestAnimationFrame() { return 1; },
    setTimeout() { return 1; },
    clearTimeout() {},
    setInterval() { return 1; },
    clearInterval() {},
    console,
    atob: () => "",
    Blob: class FakeBlob {},
    createImageBitmap: async () => ({ width: 640, height: 360, close() {} }),
  };
  const context = vm.createContext(sandbox);
  context.window = context;
  context.window.location = window.location;

  for (const src of scripts) {
    assert.match(src, /^\/static\/.+\.js$/, `unexpected script path ${src}`);
    const localPath = path.join(frontend, path.basename(src));
    assert.ok(fs.existsSync(localPath), `index.html references missing ${src}`);
    const source = src.endsWith("/app.js") && appSourceOverride !== null
      ? appSourceOverride
      : fs.readFileSync(localPath, "utf8");
    vm.runInContext(source, context, { filename: src });
  }
  return { sockets };
}

test("index.html script bundle loads and app.js opens its WebSocket", () => {
  const { sockets } = loadFrontend();
  assert.equal(sockets.length, 1);
  assert.equal(sockets[0].url, "ws://localhost:8001/ws");
});

test("Escape typing guard ignores editable fields but not buttons", () => {
  const definition = appSource.match(/function typingTarget\(target\) \{[\s\S]*?\n\}/);
  assert.ok(definition, "typingTarget should remain a pure predicate in app.js");
  const typingTarget = vm.runInNewContext(`(${definition[0]})`);

  assert.equal(typingTarget({ tagName: "INPUT" }), true);
  assert.equal(typingTarget({ tagName: "TEXTAREA" }), true);
  assert.equal(typingTarget({ tagName: "SELECT" }), true);
  assert.equal(typingTarget({ tagName: "DIV", isContentEditable: true }), true);
  assert.equal(typingTarget({ tagName: "BUTTON" }), false);
  assert.equal(typingTarget({ tagName: "DIV", isContentEditable: false }), false);
});
