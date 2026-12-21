/* Run with JavaScriptCore: jsc --test262-async tests/test_visual_chat.js */
let options;
globalThis.Vue = {
  createApp(value) { options = value; return { mount() {} }; },
  nextTick(callback) { if (callback) callback(); return Promise.resolve(); },
  reactive: value => value,
};
globalThis.document = {
  visibilityState: "visible", getElementById() { return null; },
  documentElement: { dataset: {}, style: {} },
};
const zoomCommands = [];
globalThis.window = {
  SatSceneMaps: { zoom(delta) { zoomCommands.push(delta); return true; } },
  addEventListener() {},
  removeEventListener() {},
};
globalThis.requestAnimationFrame = callback => callback();
globalThis.URL = { createObjectURL: file => `blob:${file.name}`, revokeObjectURL() {} };
globalThis.AbortController = class { constructor() { this.signal = {}; } abort() {} };
globalThis.TextDecoder = class { decode(value) { return value || ""; } };
globalThis.FormData = class {
  constructor() { this.values = {}; }
  append(key, value) { this.values[key] = value; }
};

const requests = [];
let holdNext = false;
let releaseRead;
let tileError = false;
let holdTile = false;
let releaseTile;
let modelError = false;
globalThis.fetch = async (url, request) => {
  if (url.includes("/tile-image")) {
    requests.push({ tileUrl: url, tile: JSON.parse(request.body) });
    if (holdTile) {
      holdTile = false;
      await new Promise(resolve => { releaseTile = resolve; });
    }
    return tileError
      ? { ok: false, text: async () => JSON.stringify({ detail: "Raster unavailable" }) }
      : { ok: true, json: async () => ({ image_ref: "upload:tile.png" }) };
  }
  const form = request.body.values;
  requests.push(form);
  const ref = form.image ? "upload:stored.jpg" : form.image_ref;
  const events = [];
  if (url === "/api/eval_stream") {
    events.push({ type: "start", split: form.split, total: 1 });
    events.push({ type: "batch", items: [{ image: "example.jpg" }], done: 1 });
    events.push({ type: "done", summary: { accuracy: 1 }, csv_url: "" });
  } else {
    if (ref) events.push({ type: "image", image_ref: ref });
    const agent = { id: form.agent === "auto" ? "vision" : form.agent, auto: form.agent === "auto" };
    events.push({ type: "agent", agent });
    events.push(modelError ? { type: "error", error: "Model unavailable" }
      : { type: "done", answer: "Observation", trace: [], agent });
  }
  let delivered = false;
  let gate = Promise.resolve();
  if (holdNext) {
    holdNext = false;
    gate = new Promise(resolve => { releaseRead = resolve; });
  }
  return {
    ok: true,
    body: { getReader() { return { async read() {
      await gate;
      if (delivered) return { done: true };
      delivered = true;
      return { done: false, value: events.map(event => `data: ${JSON.stringify(event)}\n\n`).join("") };
    } }; } },
  };
};

load("src/webapp/static/app.js");
const app = options.data();
for (const [name, method] of Object.entries(options.methods)) app[name] = method.bind(app);
app.$refs = {};
app.loadAgentStatus = async () => {};

function assert(condition, message) {
  if (!condition) throw new Error(message);
}

async function run() {
  const file = { name: "forest.jpg", type: "image/jpeg" };
  app.setChatImage(file);
  await app.send("Describe this image");
  assert(requests[0].image === file, "first turn must upload the selected image");
  assert(requests[0].agent === "auto", "the main composer must send its agent choice");
  assert(app.messages[1].agent?.id === "vision", "the answer must record which agent replied");
  assert(app.activeChatImage?.ref === "upload:stored.jpg", "retain the returned reference");
  await app.send("What else is visible?", null, "", "fab");
  assert(requests[1].image_ref === "upload:stored.jpg" && !requests[1].image,
    "follow-up from either composer must reuse the image without uploading again");

  app.setChatImage({ name: "draft.jpg", type: "image/jpeg" });
  await app.send("Inspect another image", null, "dataset:test:other.jpg", "main", "other.jpg");
  assert(requests[2].image_ref === "dataset:test:other.jpg" && !requests[2].image,
    "an explicitly selected gallery image must take precedence over a draft");
  assert(app.activeChatImage?.ref === "dataset:test:other.jpg", "replace the active image");
  assert(app.imageUrlForRef("dataset:test:a:b.jpg").includes("a%3Ab.jpg"),
    "dataset image references must preserve colons in filenames");
  app.clearActiveChatImage();
  app.chatAgent = "assistant";
  await app.send("General question");
  assert(requests[3].agent === "assistant", "a pinned agent must be sent with the message");
  assert(app.messages.at(-1).agent?.id === "assistant", "the pinned agent must be shown");
  app.chatAgent = "auto";
  assert(!requests[3].image && !requests[3].image_ref, "removing context must stop sending it");
  app.clearChat();
  assert(!app.activeChatImage, "new chat must clear image context");
  holdNext = true;
  app.setChatImage(file);
  const pending = app.send("Describe this image");
  app.clearChat();
  releaseRead();
  await pending;
  assert(!app.activeChatImage, "a late response must not restore cleared image context");
  const chartRenders = [];
  app.renderLiveCharts = () => chartRenders.push("live");
  app.renderEvalCharts = () => chartRenders.push("eval");
  app.evalSplit = "valid";
  await app.runEval();
  assert(app.liveItems[0].image_ref === "dataset:valid:example.jpg",
    "evaluation results must reference their actual dataset split");
  // The live gallery chart is only mounted for live results, so evaluation
  // redraws just the evaluation charts, once, after their canvases mount.
  assert(chartRenders.join(",") === "eval",
    "evaluation completion must render the evaluation charts exactly once");
  app.aoiSessionId = 42;
  app.selectedAoiTile = { col: 3, row: 4, predicted_class: "Forest", confidence: 0.9 };
  app.activeChatImage = { ref: "upload:old.jpg" };
  app.setChatImage({ name: "other.jpg", type: "image/jpeg" });
  let start = requests.length;
  await app.askAboutTile(app.selectedAoiTile);
  assert(requests[start].tileUrl === "/api/sessions/42/tile-image"
    && requests[start].tile.col === 3 && requests[start].tile.row === 4,
    "tile preparation must use the selected session and coordinates");
  assert(requests[start + 1].image_ref === "upload:tile.png"
    && requests[start + 1].session_id === "42" && !requests[start + 1].image,
    "the selected tile must replace any unrelated image");
  await app.send("Look again");
  assert(requests[start + 2].image_ref === "upload:tile.png"
    && requests[start + 2].session_id === "42", "follow-up must retain tile and session");
  tileError = true;
  start = requests.length;
  await app.askAboutTile(app.selectedAoiTile);
  assert(requests.length === start + 1 && app.aoiReviewStatus.includes("Raster unavailable"),
    "a failed tile extraction must report the error without sending chat");
  tileError = false;
  modelError = true;
  await app.askAboutTile(app.selectedAoiTile);
  assert(app.chatStatus.includes("Model unavailable"), "model errors must be visible in chat");
  modelError = false;
  holdTile = true;
  start = requests.length;
  const pendingTile = app.askAboutTile(app.selectedAoiTile);
  await Promise.resolve();
  app.clearChat();
  releaseTile();
  await pendingTile;
  assert(requests.length === start + 1 && !app.activeChatImage,
    "a late tile result must not revive a cleared chat or send a question");
  chartRenders.length = 0;
  app.liveItems = [{ true_class: "Forest" }];
  app.evalSummary = {};
  options.watch.view.call(app, "analyze");
  assert(chartRenders.join(",") === "live,eval",
    "showing analysis must redraw existing charts after the panel becomes visible");
  const keyEvent = (key, overrides = {}) => ({
    key, metaKey: false, ctrlKey: true, target: {}, preventDefault() { this.prevented = true; },
    ...overrides,
  });
  app.preferencesOpen = false;
  app.onGlobalKeydown(keyEvent(","));
  assert(app.preferencesOpen, "Control+, must open preferences");
  app.onGlobalKeydown(keyEvent("=", { shiftKey: true }));
  assert(zoomCommands.at(-1) === 1, "Control+plus must zoom in");
  const priorZoomCount = zoomCommands.length;
  app.onGlobalKeydown(keyEvent("-", { target: { matches: selector => selector.includes("input") } }));
  assert(zoomCommands.length === priorZoomCount, "zoom shortcuts must not intercept text entry");
  app.onNativeMenuCommand({ detail: "zoom-out" });
  assert(zoomCommands.at(-1) === -1, "native menu zoom actions must reach the map controller");
  app.onGlobalKeydown(keyEvent("Escape"));
  assert(!app.preferencesOpen, "Escape must close preferences");
  print("visual chat frontend checks passed");
  print("Test262:AsyncTestComplete");
}

run().catch(error => print(String(error)));