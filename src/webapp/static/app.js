/* SatScene Studio Vue application. */
const { createApp, nextTick, reactive } = Vue;

// One distinct, semantically motivated hue per scene class (vegetation greens,
// water blues, built-up warm/red, transport neutrals), legible on both themes.
const CLASS_COLORS = [
  "#9cc43a", "#8c96a8", "#eec558", "#e5534b", "#dd9a52", "#2f9a5e",
  "#6fc46b", "#6b7686", "#3b82f6", "#8f7058", "#b77cf2", "#14b3a3",
  "#c26a2c", "#38b6f0",
];
const CLASS_NAMES = [
  "Agriculture", "Airport", "Beach", "City", "Desert", "Forest",
  "Grassland", "Highway", "Lake", "Mountain", "Parking", "Port",
  "Railway", "River",
];
const CHART_COLORS = ["#4d8ef7", "#3fbf86", "#e5a640", "#a48bfa", "#f06a6a"];

async function requestJson(path, options = {}) {
  const response = await fetch(path, options);
  if (!response.ok) {
    const body = await response.text();
    let detail = body;
    try {
      detail = JSON.parse(body).detail || body;
    } catch {
      // Keep the response body when it is not JSON.
    }
    throw new Error(String(detail).slice(0, 500));
  }
  return response.json();
}

function readSseData(raw) {
  const line = raw.split("\n").find(part => part.startsWith("data:"));
  if (!line) return null;
  return JSON.parse(line.slice(5).trim());
}

function waitForPaint() {
  return new Promise(resolve => {
    if (document.visibilityState === "hidden") {
      setTimeout(resolve, 16);
    } else {
      requestAnimationFrame(resolve);
    }
  });
}

let activeChatController = null;

// Presentation of the backend agent roles (ids match satscene/agents.py).
const AGENT_META = {
  auto: { name: "Auto-route", icon: "route", color: "var(--text-dim)", rgb: "var(--slate-rgb)" },
  assistant: { name: "General assistant", icon: "spark", color: "var(--violet)", rgb: "var(--violet-rgb)" },
  scene_analyst: { name: "Area & scene analyst", icon: "map", color: "var(--accent-text)", rgb: "var(--accent-rgb)" },
  change_analyst: { name: "Change detection analyst", icon: "split", color: "#e5534b", rgb: "229, 83, 75" },
  detection_analyst: { name: "Object detection analyst", icon: "detect", color: "#f5a623", rgb: "245, 166, 35" },
  raster_analyst: { name: "Raster data analyst", icon: "layers", color: "#14b3a3", rgb: "20, 179, 163" },
  vector_analyst: { name: "Vector data analyst", icon: "polygon", color: "#38b6f0", rgb: "56, 182, 240" },
  risk_analyst: { name: "Risk & flags officer", icon: "flag", color: "#dd9a52", rgb: "221, 154, 82" },
  model_analyst: { name: "Model & data analyst", icon: "chart", color: "var(--mint)", rgb: "var(--success-rgb)" },
  vision: { name: "Vision analyst", icon: "image", color: "var(--teal)", rgb: "47, 183, 196" },
  reporter: { name: "Report writer", icon: "doc", color: "var(--amber)", rgb: "var(--warning-rgb)" },
};

const RAIL_OPEN_KEY = "satscene-rail-open";

function loadRailOpen() {
  // Analysis and the agent list start expanded; the user's choice is remembered
  const fallback = { analyze: true, lab: true, chat: true };
  try {
    const saved = JSON.parse(localStorage.getItem(RAIL_OPEN_KEY) || "null");
    return saved && typeof saved === "object" ? { ...fallback, ...saved } : fallback;
  } catch {
    return fallback;
  }
}

function saveRailOpen(state) {
  try {
    localStorage.setItem(RAIL_OPEN_KEY, JSON.stringify(state));
  } catch {
    // the rail still works for this page when storage is unavailable
  }
}

const RUN_NAMES = {
  convnextv2_tiny: "ConvNeXt V2 · tiny",
  swinv2_tiny_window8: "Swin V2 · tiny",
  dinov2_vit_small: "DINOv2 · ViT-S",
  dinov2_vit_small_patch14: "DINOv2 · ViT-S",
};

function runDisplayName(name) {
  return RUN_NAMES[name] || String(name).replace(/_/g, " ");
}

function escapeHtml(text) {
  return String(text)
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
}

function renderInline(escaped) {
  const codes = [];
  let text = escaped.replace(/`([^`\n]+)`/g, (_match, code) => {
    codes.push(code);
    return `\u0000${codes.length - 1}\u0000`;
  });
  text = text
    .replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>")
    .replace(/(^|[^*\w])\*([^*\n]+)\*(?!\w)/g, "$1<em>$2</em>")
    .replace(/\[([^\]\n]+)\]\((https?:\/\/[^\s)]+)\)/g,
      '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
  return text.replace(/\u0000(\d+)\u0000/g, (_match, index) => `<code>${codes[Number(index)]}</code>`);
}

/**
 * Small, safe Markdown renderer for agent answers: the text is HTML-escaped
 * first, then headings, lists, tables, quotes, code fences and inline marks
 * are rebuilt. An unterminated fence (while streaming) still renders as code.
 */
function renderMarkdown(source) {
  const lines = String(source || "").replace(/\r\n/g, "\n").split("\n");
  const html = [];
  let paragraph = [];
  let list = null;
  const flushParagraph = () => {
    if (paragraph.length) html.push(`<p>${paragraph.map(line => renderInline(escapeHtml(line))).join("<br>")}</p>`);
    paragraph = [];
  };
  const flushList = () => {
    if (list) html.push(`<${list.type}>${list.items.map(item => `<li>${renderInline(escapeHtml(item))}</li>`).join("")}</${list.type}>`);
    list = null;
  };
  const flush = () => { flushParagraph(); flushList(); };
  const cells = line => line.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map(cell => cell.trim());
  for (let index = 0; index < lines.length; index += 1) {
    const line = lines[index];
    const fence = line.match(/^\s*```\s*([\w+-]*)/);
    if (fence) {
      flush();
      const code = [];
      index += 1;
      while (index < lines.length && !/^\s*```/.test(lines[index])) {
        code.push(lines[index]);
        index += 1;
      }
      const language = fence[1] ? ` data-lang="${escapeHtml(fence[1])}"` : "";
      html.push(`<pre${language}><code>${escapeHtml(code.join("\n"))}</code></pre>`);
      continue;
    }
    const heading = line.match(/^\s*(#{1,6})\s+(.*)$/);
    if (heading) {
      flush();
      const level = Math.min(6, heading[1].length + 2);
      html.push(`<h${level}>${renderInline(escapeHtml(heading[2]))}</h${level}>`);
      continue;
    }
    if (/^\s*\|.*\|\s*$/.test(line) && /^\s*\|?\s*:?-{2,}/.test(lines[index + 1] || "")) {
      flush();
      const head = cells(line);
      const rows = [];
      index += 2;
      while (index < lines.length && /^\s*\|.*\|\s*$/.test(lines[index])) {
        rows.push(cells(lines[index]));
        index += 1;
      }
      index -= 1;
      html.push(`<div class="md-table"><table><thead><tr>${head.map(cell => `<th>${renderInline(escapeHtml(cell))}</th>`).join("")}</tr></thead><tbody>${rows.map(row => `<tr>${row.map(cell => `<td>${renderInline(escapeHtml(cell))}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`);
      continue;
    }
    const bullet = line.match(/^\s*[-*+•]\s+(.*)$/);
    const ordered = line.match(/^\s*\d+[.)]\s+(.*)$/);
    if (bullet || ordered) {
      flushParagraph();
      const type = bullet ? "ul" : "ol";
      if (!list || list.type !== type) {
        flushList();
        list = { type, items: [] };
      }
      list.items.push((bullet || ordered)[1]);
      continue;
    }
    const quote = line.match(/^\s*>\s?(.*)$/);
    if (quote) {
      flush();
      html.push(`<blockquote>${renderInline(escapeHtml(quote[1]))}</blockquote>`);
      continue;
    }
    if (/^\s*(-{3,}|\*{3,})\s*$/.test(line)) {
      flush();
      html.push("<hr>");
      continue;
    }
    if (!line.trim()) {
      flush();
      continue;
    }
    if (list && /^\s{2,}\S/.test(line)) {
      list.items[list.items.length - 1] += ` ${line.trim()}`;
      continue;
    }
    flushList();
    paragraph.push(line);
  }
  flush();
  return html.join("");
}

createApp({
  mixins: globalThis.SatSceneGeo ? [globalThis.SatSceneGeo] : [],
  data() {
    return {
      views: [
        { id: "dashboard", icon: "dashboard", label: "Overview", short: "Overview", group: "Workspace" },
        { id: "projects", icon: "layers", label: "Projects", short: "Projects", group: "Workspace" },
        { id: "catalog", icon: "globe", label: "Imagery catalog", short: "Catalog", group: "Workspace" },
        { id: "analyze", icon: "analyze", label: "Analysis", short: "Analysis", group: "Workspace" },
        { id: "detect", icon: "detect", label: "Detection", short: "Detect", group: "Workspace" },
        { id: "lab", icon: "lab", label: "Model lab", short: "Lab", group: "Models" },
        { id: "chat", icon: "bot", label: "GeoStudio Agent", short: "Agent", group: "AI agents" },
        { id: "review", icon: "review", label: "Agents & context", short: "Agents", group: "AI agents" },
      ],
      agents: [],
      chatAgent: "auto",
      appearance: document.documentElement.dataset.theme === "light" ? "light" : "dark",
      view: "dashboard",
      analysisSubView: "live",
      analysisTabs: [
        { id: "live", icon: "analyze", label: "Live classify" },
        { id: "eval", icon: "lab", label: "Dataset eval" },
        { id: "area", icon: "map", label: "Map area" },
        { id: "compare", icon: "split", label: "Date compare" },
        { id: "geodata", icon: "polygon", label: "Geodata" },
        { id: "geospatial", icon: "globe", label: "GeoTIFF AOI" },
        { id: "temporal", icon: "layers", label: "GeoTIFF compare" },
      ],
      itemSource: "live",
      liveSort: "order",
      liveFilter: "all",
      navigationOpen: true,
      railOpen: loadRailOpen(),
      paletteOpen: false,
      paletteQuery: "",
      preferencesOpen: false,
      toasts: [],
      toastSeq: 0,
      dashboardRuns: [],
      autoRun: null,
      selectedRun: "auto",
      runs: [],
      modelDiagnostics: null,
      modelDiagnosticsBusy: false,
      modelDiagnosticsError: "",
      agent: {
        loaded: false, multimodal: false, model: "", context: null, unread: false,
        classifierLoaded: false, detectorsLoaded: [],
      },
      detector: { segment_available: false },
      db: { spatial: false },
      kpis: [],
      sessions: [],
      classCounts: {},
      liveItems: [],
      liveError: "",
      liveBusy: false,
      cacheClearBusy: false,
      cacheClearStatus: "",
      studioStorage: null,
      studioStorageStatus: "",
      evalSplit: "test",
      evalLimit: null,
      evalBusy: false,
      evalDone: 0,
      evalTotal: 0,
      evalAccuracy: null,
      evalSummary: null,
      evalCsvUrl: "",
      dragImage: false,
      bbox: { w: -0.15, s: 51.49, e: -0.05, n: 51.55 },
      aoiMode: "fetch",
      aoiDemoScenario: "moscow",
      aoiDemoOptions: [
        { id: "moscow", name: "Moscow imagery", detail: "Bundled satellite mosaic · real imagery" },
        { id: "urban", name: "Urban", detail: "Synthetic example · street blocks and parks" },
        { id: "coastal", name: "Coastal", detail: "Synthetic example · shoreline, water and fields" },
        { id: "farmland", name: "Farmland", detail: "Synthetic example · fields, stream and settlement" },
      ],
      aoiRaster: null,
      aoiRasterDemo: null,
      aoiDemoUploadBusy: false,
      aoiTileSize: 224,
      aoiStride: 224,
      aoiTiles: [],
      aoiClassFilter: "all",
      aoiMapMode: "class",
      aoiSessionId: null,
      selectedAoiTile: null,
      aoiCorrectionClass: "",
      aoiCorrectionNote: "",
      aoiReviewBusy: false,
      aoiTileBusy: false,
      aoiReviewStatus: "",
      aoiBusy: false,
      aoiStatus: "",
      aoiSummary: null,
      aoiResultKind: "",
      aoiBriefing: null,
      aoiRun: "",
      aoiPreview: "",
      aoiDownloads: null,
      aoiProvenance: null,
      aoiResultLocation: "",
      aoiLocationMode: "place",
      aoiPlaceQuery: "",
      aoiPlaceBusy: false,
      aoiPlaceStatus: "",
      aoiPlaces: [],
      aoiPlace: null,
      aoiPlaceSizeKm: 2,
      aoiAreaOptions: [1, 2, 5, 10],
      comparisonBefore: null,
      comparisonAfter: null,
      comparisonBeforeLabel: "",
      comparisonAfterLabel: "",
      comparisonBusy: false,
      comparisonDemoBusy: false,
      comparisonDemoOptions: [
        { id: "urban_growth", label: "Urban expansion", before: "Synthetic baseline", after: "Synthetic expansion" },
        { id: "coastal_development", label: "Coastal development", before: "Synthetic coast", after: "Synthetic development" },
      ],
      comparisonStatus: "",
      comparisonResult: null,
      detectKind: "scene",
      detectConf: 0.25,
      dragDetect: false,
      detectBusy: false,
      detectStatus: "",
      detectResult: null,
      messages: [],
      chatStarters: [
        { agent: "assistant", label: "Explain UTM vs Web Mercator for analysis work", q: "Explain the difference between UTM and Web Mercator, and when to use each for measuring areas." },
        { agent: "assistant", label: "Write Python to compute NDVI from two bands", q: "Write a Python function that computes NDVI from red and near-infrared NumPy arrays, handling division by zero." },
        { agent: "scene_analyst", label: "What is this selected area?", q: "What is this selected area? Describe its location, land cover, detected objects and anything that needs attention." },
        { agent: "change_analyst", label: "What changed between the two dates?", q: "What changed in this area between the two dates? Quantify the change, its types, hotspots and what may explain it." },
        { agent: "detection_analyst", label: "How many vehicles, ships or planes are here?", q: "How many objects were detected in this area, how dense are they, and what does that say about activity here?" },
        { agent: "risk_analyst", label: "Which flags need attention first?", q: "Which flags in this area need attention first, and how should I verify them?" },
        { agent: "vector_analyst", label: "Summarise the loaded layer", q: "Summarise this layer: features, geometry, extent, areas and the key attributes." },
        { agent: "scene_analyst", label: "Which tiles should I review first?", q: "Which tile predictions should I verify first? Include top alternatives and coordinates in their CRS." },
        { agent: "model_analyst", label: "Compare the three recorded runs", q: "Compare the three recorded runs on validation macro-F1 and accuracy, and say whether the differences are meaningful." },
        { agent: "reporter", label: "Write a full report of this session", q: "Give me a deep analysis of the current session." },
      ],
      chatChips: [
        { label: "What area, CRS, and tile grid are in this result?", q: "Give me a geospatial overview of this classification: location, CRS, extent, tile size, stride, class counts, and uncertainty." },
        { label: "Which tiles should I review first?", q: "Which tile predictions should I verify first? Include top alternatives and coordinates in their CRS." },
        { label: "What do these scene classes mean?", q: "What do the scene class labels in this result mean? Distinguish label definitions from verified observations." },
        { label: "Are class counts the same as land area?", q: "Are these class shares land-area percentages? Explain tile overlap and what the classified map represents." },
        { label: "How should I read confidence scores?", q: "Explain the confidence scores and identify the lowest-confidence examples." },
        { label: "What class does the model assign to this image?", requiresImage: true, q: "Classify the attached image with the selected scene checkpoint. Report its predicted scene class, confidence score, and strongest alternatives, then compare the result with visible evidence." },
        { label: "What changed between these dates?", q: "Explain what changed between the analyzed dates and what cannot be inferred from tile labels." },
      ],
      chatInput: "",
      chatBusy: false,
      chatStatus: "",
      chatImageFile: null,
      chatImagePreview: "",
      activeChatImage: null,
      chatImageRevision: 0,
      chatDragging: false,
      fabOpen: false,
      fabMessages: [],
      fabInput: "",
      fabFile: null,
      fabPreviewUrl: "",
      charts: {},
    };
  },
  computed: {
    visibleMessages() {
      return this.messages;
    },
    navGroups() {
      const children = {
        analyze: { label: "analysis tools", items: this.railAnalysisItems },
        lab: { label: "trained models", items: this.railLabItems },
        chat: { label: "agents", items: this.railAgentItems },
      };
      const groups = [];
      for (const entry of this.views) {
        let group = groups.find(item => item.label === entry.group);
        if (!group) {
          group = { label: entry.group, views: [] };
          groups.push(group);
        }
        const nested = children[entry.id];
        group.views.push(nested
          ? { ...entry, children: nested.items, childLabel: nested.label }
          : entry);
      }
      return groups;
    },
    railAnalysisItems() {
      // one entry per Analysis tab, with whether it is running or has results
      const busy = {
        live: this.liveBusy, eval: this.evalBusy, area: this.areaBusy,
        compare: this.compareBusy, geodata: this.geodataBusy || this.geodataIndexBusy,
        geospatial: this.aoiBusy && this.analysisSubView === "geospatial",
        temporal: this.aoiBusy && this.analysisSubView === "temporal",
      };
      const liveCount = this.itemSource === "live" ? this.liveItems.length : 0;
      const done = {
        live: liveCount > 0, eval: Boolean(this.evalSummary), area: Boolean(this.areaResult),
        compare: Boolean(this.compareResult), geodata: Boolean(this.geodataResult),
        geospatial: this.aoiResultKind === "aoi", temporal: this.aoiResultKind === "comparison",
      };
      const flagged = (this.areaResult?.area?.flags || [])
        .filter(flag => flag.level === "critical" || flag.level === "high").length;
      return this.analysisTabs.map(tab => {
        const item = {
          id: tab.id, icon: tab.icon, label: tab.label,
          active: this.view === "analyze" && this.analysisSubView === tab.id,
          state: busy[tab.id] ? "busy" : (done[tab.id] ? "done" : ""),
          badge: "", badgeTitle: "",
        };
        if (!busy[tab.id] && tab.id === "live" && liveCount) {
          item.badge = String(liveCount);
          item.badgeTitle = `${liveCount} images classified`;
        }
        if (!busy[tab.id] && tab.id === "area" && flagged) {
          item.badge = String(flagged);
          item.badgeTitle = `${flagged} high-priority flag${flagged === 1 ? "" : "s"}`;
        }
        return item;
      });
    },
    railActiveKey() {
      return `${this.view}:${this.analysisSubView}:${this.chatAgent}:${this.selectedRun}`;
    },
    railLabItems() {
      // one entry per trained checkpoint, ranked by validation macro-F1
      const runs = (this.dashboardRuns.length ? this.dashboardRuns : this.runs).map(run => ({
        name: run.name,
        f1: run.macro_f1 ?? run.validation?.macro_f1 ?? null,
        accuracy: run.accuracy ?? run.validation?.accuracy ?? null,
        model: run.model || run.model_name || "",
      })).sort((a, b) => (b.f1 ?? -1) - (a.f1 ?? -1));
      const best = runs[0]?.name;
      const items = [{
        id: "auto", icon: "spark", label: "Best recorded",
        title: `Use the checkpoint with the best validation macro-F1${best ? ` (${best})` : ""}`,
        active: this.view === "lab" && this.selectedRun === "auto",
        state: "", badge: "",
      }];
      for (const run of runs) {
        items.push({
          id: run.name, icon: "cpu", label: runDisplayName(run.name),
          title: `${run.name} · ${run.model}`
            + (run.f1 != null ? ` · validation macro-F1 ${run.f1.toFixed(3)}` : "")
            + (run.accuracy != null ? ` · accuracy ${run.accuracy.toFixed(3)}` : ""),
          active: this.view === "lab" && this.selectedRun === run.name,
          state: "", badge: run.f1 != null ? run.f1.toFixed(2) : "",
          badgeTitle: "validation macro-F1", metric: true, best: run.name === best,
        });
      }
      return items;
    },
    railAgentItems() {
      const ids = ["auto", ...this.agents.map(entry => entry.id)];
      return ids.map(id => {
        const info = this.agentInfo(id);
        const summary = this.agents.find(entry => entry.id === id)?.summary;
        return {
          // under the "GeoStudio Agent" heading the role suffix is redundant
          id, icon: info.icon, label: info.name.replace(/ (analyst|officer)$/, ""),
          title: summary ? `${info.name}: ${summary}` : info.name,
          style: this.agentStyle(id),
          active: this.view === "chat" && this.chatAgent === id,
          state: "", badge: "",
        };
      });
    },
    currentViewLabel() {
      const match = this.views.find(entry => entry.id === this.view);
      return match ? match.label : this.view;
    },
    flags() {
      return this.liveItems.filter(item => item.low_confidence).length;
    },
    meanConf() {
      if (!this.liveItems.length) return "—";
      const mean = this.liveItems.reduce((sum, item) => sum + item.confidence, 0)
        / this.liveItems.length;
      return `${(mean * 100).toFixed(1)}%`;
    },
    liveRows() {
      return this.liveItems.map((item, index) => {
        const top = item.top_k || [];
        const margin = top.length > 1 ? top[0][1] - top[1][1] : null;
        const uncertain = Boolean(item.low_confidence) || (margin !== null && margin < 0.15);
        return { ...item, index, margin, uncertain };
      });
    },
    liveView() {
      let rows = this.liveRows;
      if (this.liveFilter === "review") rows = rows.filter(row => row.uncertain);
      else if (this.liveFilter !== "all") rows = rows.filter(row => row.predicted_class === this.liveFilter);
      const sorted = [...rows];
      if (this.liveSort === "uncertain") {
        sorted.sort((a, b) => (a.margin ?? a.confidence) - (b.margin ?? b.confidence));
      } else if (this.liveSort === "confidence") {
        sorted.sort((a, b) => b.confidence - a.confidence);
      } else if (this.liveSort === "class") {
        sorted.sort((a, b) => a.predicted_class.localeCompare(b.predicted_class) || b.confidence - a.confidence);
      }
      return sorted;
    },
    liveReviewCount() {
      return this.liveRows.filter(row => row.uncertain).length;
    },
    liveClassOptions() {
      return [...new Set(this.liveItems.map(item => item.predicted_class))].sort();
    },
    liveMeanMargin() {
      const margins = this.liveRows.map(row => row.margin).filter(value => value !== null);
      if (!margins.length) return "—";
      return `${(margins.reduce((a, b) => a + b, 0) / margins.length * 100).toFixed(1)} pts`;
    },
    liveHistogram() {
      const bins = Array.from({ length: 10 }, () => ({ ok: 0, flagged: 0 }));
      for (const row of this.liveRows) {
        const bin = Math.min(9, Math.floor(row.confidence * 10));
        if (row.uncertain) bins[bin].flagged += 1; else bins[bin].ok += 1;
      }
      const max = Math.max(1, ...bins.map(bin => bin.ok + bin.flagged));
      return bins.map(bin => ({ ...bin, okHeight: bin.ok / max * 100, flaggedHeight: bin.flagged / max * 100 }));
    },
    evalStats() {
      const rows = this.liveItems.filter(item => item.true_class);
      if (!rows.length) return null;
      const names = [...new Set(rows.flatMap(row => [row.true_class, row.predicted_class]))].sort();
      const index = Object.fromEntries(names.map((name, i) => [name, i]));
      const matrix = names.map(() => names.map(() => 0));
      for (const row of rows) matrix[index[row.true_class]][index[row.predicted_class]] += 1;
      const n = rows.length;
      const perClass = names.map((name, i) => {
        const tp = matrix[i][i];
        const support = matrix[i].reduce((a, b) => a + b, 0);
        const predicted = matrix.reduce((sum, r) => sum + r[i], 0);
        const precision = predicted ? tp / predicted : 0;
        const recall = support ? tp / support : 0;
        const f1 = precision + recall ? 2 * precision * recall / (precision + recall) : 0;
        return { name, support, predicted, tp, precision, recall, f1 };
      });
      const present = perClass.filter(row => row.support > 0);
      const correct = rows.filter(row => row.true_class === row.predicted_class).length;
      const accuracy = correct / n;
      const macroF1 = present.reduce((a, r) => a + r.f1, 0) / (present.length || 1);
      const weightedF1 = present.reduce((a, r) => a + r.f1 * r.support, 0) / n;
      const balanced = present.reduce((a, r) => a + r.recall, 0) / (present.length || 1);
      const expected = perClass.reduce((a, r) => a + r.support * r.predicted, 0) / (n * n);
      const kappa = expected < 1 ? (accuracy - expected) / (1 - expected) : 1;
      const bins = Array.from({ length: 10 }, () => ({ n: 0, conf: 0, correct: 0, wrong: 0 }));
      for (const row of rows) {
        const bin = bins[Math.min(9, Math.floor(row.confidence * 10))];
        bin.n += 1;
        bin.conf += row.confidence;
        if (row.true_class === row.predicted_class) bin.correct += 1; else bin.wrong += 1;
      }
      let ece = 0;
      const reliability = bins.map((bin, i) => {
        const acc = bin.n ? bin.correct / bin.n : null;
        const conf = bin.n ? bin.conf / bin.n : null;
        if (bin.n) ece += (bin.n / n) * Math.abs(acc - conf);
        return { low: i / 10, n: bin.n, acc, conf };
      });
      const histMax = Math.max(1, ...bins.map(bin => bin.correct + bin.wrong));
      const histogram = bins.map(bin => ({
        correct: bin.correct, wrong: bin.wrong,
        correctHeight: bin.correct / histMax * 100, wrongHeight: bin.wrong / histMax * 100,
      }));
      const accepted = rows.filter(row => !row.low_confidence);
      const acceptedCorrect = accepted.filter(row => row.true_class === row.predicted_class).length;
      const meanConf = (list) => list.length ? list.reduce((a, r) => a + r.confidence, 0) / list.length : null;
      const maxCell = Math.max(1, ...matrix.flatMap((r, i) => r.filter((_, j) => j !== i)));
      return {
        n, names, matrix, maxCell, perClass, accuracy, macroF1, weightedF1, balanced, kappa, ece,
        reliability, histogram,
        selectiveAccuracy: accepted.length ? acceptedCorrect / accepted.length : null,
        coverage: accepted.length / n,
        meanConfCorrect: meanConf(rows.filter(r => r.true_class === r.predicted_class)),
        meanConfWrong: meanConf(rows.filter(r => r.true_class !== r.predicted_class)),
        weakest: [...present].sort((a, b) => a.f1 - b.f1).slice(0, 3),
      };
    },
    evalProgress() {
      if (!this.evalTotal) return 0;
      return Math.min(100, Math.round((this.evalDone / this.evalTotal) * 100));
    },
    evalMisses() {
      return this.liveItems
        .filter(item => item.true_class && item.correct === false)
        .slice(0, 12);
    },
    evalClassRows() {
      const classes = this.evalSummary?.per_class || {};
      return Object.entries(classes).map(([name, metrics]) => {
        const total = Number(metrics.total ?? metrics.count ?? 0);
        const correct = Number(metrics.correct ?? Math.round((metrics.accuracy || 0) * total));
        const accuracy = Number(metrics.accuracy ?? (total ? correct / total : 0));
        return { name, total, correct, accuracy };
      });
    },
    evalPieSlices() {
      const rows = this.evalClassRows.filter(row => row.total > 0);
      const total = rows.reduce((sum, row) => sum + row.total, 0) || 1;
      let offset = 0;
      return rows.map(row => {
        const share = row.total / total;
        const slice = {
          ...row,
          share,
          color: this.colorFor(row.name),
          dash: `${(share * 100).toFixed(4)} ${((1 - share) * 100).toFixed(4)}`,
          offset: -offset,
        };
        offset += share * 100;
        return slice;
      });
    },
    contextRows() {
      return this.agent.contextRows || [];
    },
    agentContext() {
      return this.agent.context || null;
    },
    chatFootnote() {
      return this.chatStatus || "Runs on this Mac · verify important answers";
    },
    aoiReviewHint() {
      if (this.aoiReviewStatus) return this.aoiReviewStatus;
      return this.aoiSessionId
        ? "Review actions are persisted in the local DuckDB database; they do not automatically retrain a model."
        : "";
    },
    modelLabMetrics() {
      const validation = this.modelDiagnostics?.run?.validation || {};
      const training = this.modelDiagnostics?.training || {};
      const size = this.modelDiagnostics?.run?.img_size;
      return [
        { label: "Validation macro-F1", value: this.formatMetric(validation.macro_f1) },
        { label: "Validation accuracy", value: this.formatMetric(validation.accuracy) },
        { label: "Balanced accuracy", value: this.formatMetric(validation.balanced_accuracy) },
        { label: "Weighted F1", value: this.formatMetric(validation.weighted_f1) },
        { label: "Top-3 accuracy", value: this.formatMetric(validation.top_3_accuracy) },
        { label: "ECE (top label)", value: this.formatMetric(validation.ece_top_label) },
        { label: "Image size", value: size ? `${size} px` : "—" },
        { label: "Best epoch", value: training.best_epoch ?? "—" },
      ];
    },
    modelLabHistoryCharts() {
      const history = this.modelDiagnostics?.training?.history || [];
      const width = 640;
      const height = 210;
      const plot = { left: 48, right: 628, top: 12, bottom: 178 };
      const plotWidth = plot.right - plot.left;
      const plotHeight = plot.bottom - plot.top;
      const finite = value => value !== null && value !== undefined && value !== ""
        && Number.isFinite(Number(value)) ? Number(value) : null;
      const x = index => history.length < 2
        ? plot.left + plotWidth / 2
        : plot.left + (index / (history.length - 1)) * plotWidth;
      const makeChart = ({ title, ariaLabel, series, min = 0, max = 1, tickFormat }) => {
        const range = max - min || 1;
        const y = value => plot.bottom - ((value - min) / range) * plotHeight;
        const yTicks = Array.from({ length: 5 }, (_, index) => {
          const value = min + (range * index) / 4;
          return { y: y(value), label: tickFormat(value) };
        });
        const xIndexes = [...new Set([
          0,
          ...Array.from({ length: 5 }, (_, index) =>
            Math.round((index * Math.max(0, history.length - 1)) / 5)),
          Math.max(0, history.length - 1),
        ])];
        return {
          title,
          ariaLabel,
          viewBox: `0 0 ${width} ${height}`,
          plot,
          yTicks,
          xTicks: xIndexes.map(index => ({
            x: x(index),
            label: `E${history[index]?.epoch ?? index + 1}`,
          })),
          lines: series.map(item => {
            const values = history.map((row, index) => {
              let value = finite(row[item.field]);
              if (value !== null && item.percent && value > 1) value /= 100;
              if (value !== null && item.ratio && value > 1) value /= 100;
              return value === null ? null : {
                x: x(index),
                y: y(value),
                value,
                epoch: row.epoch ?? index + 1,
              };
            }).filter(Boolean);
            return {
              ...item,
              values,
              points: values.map(point => `${point.x},${point.y}`).join(" "),
            };
          }),
        };
      };
      const lossValues = history.flatMap(row =>
        [finite(row.train_loss), finite(row.val_loss)].filter(value => value !== null));
      const lossMax = lossValues.length ? Math.max(...lossValues) * 1.08 : 1;
      const scoreFormat = value => `${Math.round(value * 100)}%`;
      return [
        makeChart({
          title: "Loss · train vs validation",
          ariaLabel: "Training and validation loss per epoch",
          max: lossMax || 1,
          tickFormat: value => value.toFixed(lossMax < 2 ? 2 : 1),
          series: [
            { label: "Train loss", field: "train_loss", color: "#4d8ef7" },
            { label: "Validation loss", field: "val_loss", color: "#e5a640" },
          ],
        }),
        makeChart({
          title: "Validation accuracy and macro-F1",
          ariaLabel: "Validation accuracy and macro-F1 per epoch",
          max: 1,
          tickFormat: scoreFormat,
          series: [
            { label: "Validation accuracy", field: "val_acc", percent: true, color: "#3fbf86" },
            { label: "Validation macro-F1", field: "val_macro_f1", ratio: true, color: "#a48bfa" },
          ],
        }),
      ];
    },
    detectionClassCounts() {
      return Object.entries(this.detectResult?.class_counts || {})
        .map(([name, count]) => ({ name, count }));
    },
    aoiGrid() {
      if (!this.aoiTiles.length) return null;
      const columns = [...new Set(this.aoiTiles.map(tile => Number(tile.col)))].sort((a, b) => a - b);
      const rows = [...new Set(this.aoiTiles.map(tile => Number(tile.row)))].sort((a, b) => a - b);
      return {
        width: columns.length,
        height: rows.length,
        columnIndex: Object.fromEntries(columns.map((value, index) => [value, index])),
        rowIndex: Object.fromEntries(rows.map((value, index) => [value, index])),
      };
    },
    aoiPlaceBounds() {
      if (!this.aoiPlace) return null;
      const longitude = Number(this.aoiPlace.longitude);
      const latitude = Number(this.aoiPlace.latitude);
      const widthKm = Number(this.aoiPlaceSizeKm);
      if (!Number.isFinite(longitude) || !Number.isFinite(latitude)
        || !Number.isFinite(widthKm) || Math.abs(latitude) > 85.0511) return null;
      const halfLatitude = widthKm / (2 * 111.32);
      const cosine = Math.cos(latitude * Math.PI / 180);
      if (cosine <= 0) return null;
      const halfLongitude = halfLatitude / cosine;
      const bounds = {
        w: longitude - halfLongitude,
        s: latitude - halfLatitude,
        e: longitude + halfLongitude,
        n: latitude + halfLatitude,
      };
      if (bounds.w < -180 || bounds.e > 180
        || bounds.s < -85.0511 || bounds.n > 85.0511) return null;
      return bounds;
    },
    aoiPlaceBoundsLabel() {
      const bounds = this.aoiPlaceBounds;
      if (!bounds) return "This center and width exceed imagery coverage limits.";
      return `W ${bounds.w.toFixed(5)} · S ${bounds.s.toFixed(5)} · E ${bounds.e.toFixed(5)} · N ${bounds.n.toFixed(5)}`;
    },
    filteredAoiTiles() {
      return this.aoiClassFilter === "all"
        ? this.aoiTiles
        : this.aoiTiles.filter(tile => tile.predicted_class === this.aoiClassFilter);
    },
    paletteActions() {
      const actions = this.views.map(entry => ({
        id: `view-${entry.id}`,
        group: "Workspace",
        label: `Open ${entry.label}`,
        hint: entry.id,
        icon: entry.icon,
        perform: () => this.goTo(entry.id),
      }));
      actions.push(
        {
          id: "new-analysis", group: "Action", label: "Start a new analysis",
          hint: "clears context", icon: "plus",
          perform: () => this.startNewAnalysis(),
        },
        {
          id: "open-chat", group: "Action", label: "Open agent chat",
          hint: "on-device analyst", icon: "spark",
          perform: () => this.goTo("chat"),
        },
        {
          id: "open-context", group: "Action", label: "Inspect agent context",
          hint: "what the agent sees", icon: "review",
          perform: () => this.goTo("review"),
        },
        {
          id: "clear-cache", group: "Action", label: "Clear Studio cache",
          hint: "temporary files", icon: "trash",
          perform: () => this.clearLiveCache(),
        },
        {
          id: "preferences", group: "Action", label: "Open preferences",
          hint: "appearance and shortcuts", icon: "settings",
          perform: () => this.openPreferences(),
        },
      );
      for (const run of this.runs) {
        actions.push({
          id: `run-${run.name}`,
          group: "Classifier",
          label: `Use ${run.name}`,
          hint: run.model_name || "",
          icon: "cpu",
          perform: () => {
            this.selectedRun = run.name;
            this.pushToast(`Classifier set to ${run.name}`, "info");
          },
        });
      }
      return actions;
    },
    filteredPaletteActions() {
      const query = this.paletteQuery.trim().toLowerCase();
      if (!query) return this.paletteActions;
      const terms = query.split(/\s+/).filter(Boolean);
      return this.paletteActions.filter(action => {
        const haystack = `${action.label} ${action.hint || ""} ${action.group}`.toLowerCase();
        return terms.every(term => haystack.includes(term));
      });
    },
    paletteGroups() {
      const groups = [];
      const index = new Map();
      for (const action of this.filteredPaletteActions) {
        if (!index.has(action.group)) {
          index.set(action.group, { name: action.group, actions: [] });
          groups.push(index.get(action.group));
        }
        index.get(action.group).actions.push(action);
      }
      return groups;
    },
  },
  watch: {
    railActiveKey() {
      this.revealActiveRailItem();
    },
    aoiClassFilter(value) {
      if (this.selectedAoiTile && value !== "all"
        && this.selectedAoiTile.predicted_class !== value) {
        this.selectedAoiTile = null;
      }
    },
    aoiPlaceSizeKm(value, previous) {
      if (this.aoiPlace && previous !== undefined && value !== previous
        && this.aoiResultKind) {
        this.clearAoiAnalysis();
        this.aoiStatus = "AOI width changed. Fetch imagery & classify again before asking the agent.";
      }
    },
    view(value) {
      if (value === "dashboard") this.loadDashboard();
      if (value === "projects") this.loadProjects();
      if (value === "catalog") this.initializeCatalog();
      if (value === "review") this.loadAgentContext();
      if (value === "lab") this.loadModelDiagnostics();
      if (value === "analyze") {
        // Each renderer skips charts whose canvas is not mounted, so redraw
        // every chart that has data instead of guessing the visible sub-view.
        nextTick(() => {
          if (this.liveItems.length) this.renderLiveCharts();
          if (this.evalSummary) this.renderEvalCharts();
        });
      }
    },
    analysisSubView(value) {
      if (value === "live") {
        nextTick(() => {
          if (this.itemSource === "live" && this.liveItems.length) this.renderLiveCharts();
        });
      }
      if (value === "eval") {
        nextTick(() => {
          if (this.evalSummary) this.renderEvalCharts();
        });
      }
    },
    selectedRun() {
      if (this.view === "lab") this.loadModelDiagnostics();
    },
    "liveItems.length"(value) {
      if (value) nextTick(() => {
        if (this.itemSource === "eval") this.renderEvalCharts();
        else this.renderLiveCharts();
      });
      else {
        this.charts.live?.destroy();
        this.charts.live = null;
        this.charts.eval?.destroy();
        this.charts.eval = null;
        this.charts.evalPie?.destroy();
        this.charts.evalPie = null;
      }
    },
    evalSummary(value) {
      if (value) nextTick(() => this.renderEvalCharts());
    },
    evalClassRows() {
      nextTick(() => this.renderEvalCharts());
    },
  },
  methods: {
    themeColor(name) {
      return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
    },
    setAppearance(value, persist = true) {
      this.appearance = value === "light" ? "light" : "dark";
      document.documentElement.dataset.theme = this.appearance;
      const colorScheme = document.querySelector('meta[name="color-scheme"]');
      if (colorScheme) colorScheme.content = this.appearance;
      const favicon = document.getElementById("app-favicon");
      if (favicon) {
        favicon.href = this.appearance === "light"
          ? "/static/favicon-light.svg?v=1.2.2"
          : "/static/favicon.svg?v=1.2.2";
      }
      if (persist) {
        try {
          localStorage.setItem("satscene-appearance", this.appearance);
        } catch {
          // Appearance still changes for this page when storage is unavailable.
        }
      }
      this.applyChartTheme();
      nextTick(() => {
        if (this.view === "dashboard") this.renderDashboardCharts(this.dashboardRuns);
        if (this.view === "analyze" && this.analysisSubView === "live" && this.liveItems.length) {
          this.renderLiveCharts();
        }
        if (this.view === "analyze" && this.analysisSubView === "eval" && this.evalSummary) {
          this.renderEvalCharts();
        }
      });
    },
    toggleAppearance() {
      this.setAppearance(this.appearance === "dark" ? "light" : "dark");
    },
    colorFor(label, alpha = 1) {
      const color = CLASS_COLORS[Math.max(0, CLASS_NAMES.indexOf(label))] || "#4d8ef7";
      if (alpha >= 1) return color;
      const hex = color.slice(1);
      const channels = [0, 2, 4].map(index => parseInt(hex.slice(index, index + 2), 16));
      return `rgba(${channels.join(",")},${alpha})`;
    },
    renderMarkdown(text) {
      return renderMarkdown(text);
    },
    agentInfo(id) {
      const known = this.agents.find(entry => entry.id === id);
      const meta = AGENT_META[id] || AGENT_META.assistant;
      return { ...meta, ...(known ? { name: known.name } : {}) };
    },
    agentStyle(id) {
      const meta = AGENT_META[id] || AGENT_META.assistant;
      return { "--agent-color": meta.color, "--agent-rgb": meta.rgb };
    },
    async loadAgents() {
      try {
        const data = await requestJson("/api/agents");
        this.agents = data.agents || [];
      } catch {
        this.agents = Object.entries(AGENT_META)
          .filter(([id]) => id !== "auto")
          .map(([id, meta]) => ({ id, name: meta.name, summary: "", tools: [], max_tokens: 0 }));
      }
    },
    goTo(viewId) {
      this.view = viewId;
      this.closePalette();
    },
    revealActiveRailItem() {
      nextTick(() => {
        const active = document.querySelector?.(".rail-subitem.is-active");
        active?.scrollIntoView?.({ block: "center" });
      });
    },
    toggleRail(viewId) {
      this.railOpen = { ...this.railOpen, [viewId]: !this.railOpen[viewId] };
      saveRailOpen(this.railOpen);
    },
    openRailChild(viewId, childId) {
      if (viewId === "analyze") {
        this.analysisSubView = childId;
        this.goTo("analyze");
      } else if (viewId === "chat") {
        this.chatAgent = childId;
        this.goTo("chat");
      } else if (viewId === "lab") {
        this.selectedRun = childId;
        this.goTo("lab");
      }
    },
    selectRunAndOpenLab(runName) {
      this.selectedRun = runName;
      this.view = "lab";
    },
    openPalette() {
      this.preferencesOpen = false;
      this.paletteOpen = true;
      this.paletteQuery = "";
      nextTick(() => this.$refs?.paletteInput?.focus());
    },
    closePalette() {
      this.paletteOpen = false;
      this.paletteQuery = "";
    },
    openPreferences() {
      this.closePalette();
      this.preferencesOpen = true;
    },
    closePreferences() {
      this.preferencesOpen = false;
    },
    zoomMap(delta) {
      if (!window.SatSceneMaps?.zoom(delta)) {
        this.pushToast("Open a map workspace before using map zoom.", "info");
      }
    },
    onNativeMenuCommand(event) {
      const commands = {
        settings: () => this.openPreferences(),
        appearance: () => this.toggleAppearance(),
        palette: () => this.openPalette(),
        "clear-cache": () => this.clearLiveCache(),
        "zoom-in": () => this.zoomMap(1),
        "zoom-out": () => this.zoomMap(-1),
        "zoom-reset": () => this.zoomMap(0),
      };
      commands[event.detail]?.();
    },
    runPaletteAction(action) {
      if (!action || typeof action.perform !== "function") return;
      this.closePalette();
      action.perform();
    },
    pushToast(text, tone = "info") {
      if (!text) return;
      const id = ++this.toastSeq;
      this.toasts.push({ id, text: String(text), tone });
      if (typeof setTimeout === "function") {
        setTimeout(() => this.dismissToast(id), 5200);
      }
    },
    dismissToast(id) {
      this.toasts = this.toasts.filter(toast => toast.id !== id);
    },
    toastIcon(tone) {
      if (tone === "ok") return "check";
      if (tone === "error") return "alert";
      return "spark";
    },
    toastToneColor(tone) {
      if (tone === "ok") return "var(--mint)";
      if (tone === "error") return "var(--red)";
      return "var(--cyan)";
    },
    onGlobalKeydown(event) {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k") {
        event.preventDefault();
        if (this.paletteOpen) this.closePalette();
        else this.openPalette();
        return;
      }
      if ((event.metaKey || event.ctrlKey) && event.key === ",") {
        event.preventDefault();
        this.openPreferences();
        return;
      }
      if (event.key === "Escape") {
        if (this.paletteOpen) this.closePalette();
        if (this.preferencesOpen) this.closePreferences();
        return;
      }
      const target = event.target;
      const isEditing = target && (
        target.matches?.("input, textarea, select") || target.isContentEditable
      );
      if (isEditing || !(event.metaKey || event.ctrlKey)) return;
      if (event.key === "+" || event.key === "=") {
        event.preventDefault();
        this.zoomMap(1);
      } else if (event.key === "-") {
        event.preventDefault();
        this.zoomMap(-1);
      } else if (event.key === "0") {
        event.preventDefault();
        this.zoomMap(0);
      }
    },
    barWidth(value) {
      const number = Number(value);
      if (!Number.isFinite(number)) return "0%";
      return `${Math.max(0, Math.min(1, number)) * 100}%`;
    },
    shortRaster(value) {
      if (!value) return "—";
      const parts = String(value).split(/[\\/]/).filter(Boolean);
      return parts[parts.length - 1] || String(value);
    },
    aoiRunLabel() {
      if (this.aoiBusy) return "Analyzing…";
      if (this.aoiMode === "demo") return "Run demo";
      if (this.aoiMode === "upload") return "Classify GeoTIFF";
      return "Fetch & classify";
    },
    traceSummary(trace) {
      if (!Array.isArray(trace) || !trace.length) return "";
      const labels = {
        spatial_context: "raster CRS and tile grid",
        class_guide: "scene-class definitions",
        tile_details: "tile predictions and alternatives",
        verify_candidates: "review candidates",
        class_mix: "tile class counts",
        evaluation_metrics: "labeled evaluation metrics",
        attached_image_classification: "selected scene checkpoint",
      };
      return trace
        .map(item => (labels[item.tool] || item.tool)
          + (item.tool === "attached_image_classification"
            ? " (local inference)"
            : item.prefetched ? " (local lookup)" : ""))
        .join(" · ");
    },
    applyChartTheme() {
      if (typeof Chart === "undefined") return;
      Chart.defaults.color = this.themeColor("--text-dim");
      Chart.defaults.font.family = "Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif";
      Chart.defaults.font.size = 11;
      Chart.defaults.borderColor = this.themeColor("--line-soft");
      Chart.defaults.plugins.legend.labels.color = this.themeColor("--text-dim");
      Chart.defaults.plugins.legend.labels.boxWidth = 9;
      Chart.defaults.plugins.legend.labels.boxHeight = 9;
      Chart.defaults.plugins.legend.labels.usePointStyle = true;
      Chart.defaults.plugins.tooltip.backgroundColor = this.themeColor("--surface-2");
      Chart.defaults.plugins.tooltip.borderColor = this.themeColor("--line-strong");
      Chart.defaults.plugins.tooltip.borderWidth = 1;
      Chart.defaults.plugins.tooltip.titleColor = this.themeColor("--text");
      Chart.defaults.plugins.tooltip.bodyColor = this.themeColor("--text-dim");
      Chart.defaults.plugins.tooltip.padding = 10;
    },
    formatMetric(value) {
      const number = Number(value);
      return Number.isFinite(number) ? `${(number * 100).toFixed(1)}%` : "—";
    },
    confusionCellStyle(value) {
      const intensity = Math.max(0, Math.min(1, Number(value) || 0));
      return { backgroundColor: `rgba(77,142,247,${0.05 + intensity * 0.75})` };
    },
    tileColor(tile) {
      if (this.aoiMapMode === "class") {
        if (this.aoiClassFilter !== "all" && tile.predicted_class !== this.aoiClassFilter) {
          return "rgba(255, 255, 255, 0.05)";
        }
        return this.colorFor(tile.predicted_class);
      }
      const confidence = Math.max(0, Math.min(1, Number(tile.confidence) || 0));
      return `hsl(${Math.round(confidence * 120)} 38% 48%)`;
    },
    formatFileSize(bytes) {
      if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} KB`;
      return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
    },
    aoiDownloadLabel(name) {
      return ({
        source_geotiff: "Source GeoTIFF",
        classes: "Thematic classes GeoTIFF",
        confidence: "Confidence GeoTIFF",
        tiles_csv: "Tile predictions CSV",
        briefing_html: "Full AOI briefing (HTML)",
      })[name] || name;
    },
    clearComparisonResult() {
      this.comparisonResult = null;
      this.comparisonStatus = "";
      if (this.aoiResultKind !== "comparison") return;
      this.aoiResultKind = "";
      this.aoiSummary = null;
      this.aoiBriefing = null;
      this.aoiTiles = [];
      this.aoiSessionId = null;
      this.selectedAoiTile = null;
      this.aoiPreview = "";
      this.aoiDownloads = null;
      this.aoiProvenance = null;
      this.aoiRun = "";
      this.aoiResultLocation = "";
      this.aoiStatus = "";
    },
    clearAoiAnalysis() {
      this.aoiSummary = null;
      this.aoiResultKind = "";
      this.aoiBriefing = null;
      this.aoiTiles = [];
      this.aoiSessionId = null;
      this.selectedAoiTile = null;
      this.aoiPreview = "";
      this.aoiDownloads = null;
      this.aoiProvenance = null;
      this.aoiRun = "";
      this.aoiResultLocation = "";
      this.comparisonResult = null;
      this.comparisonStatus = "";
    },
    setComparisonFile(side, file) {
      this[side] = file || null;
      this.clearComparisonResult();
    },
    async loadComparisonDemo(option) {
      this.comparisonDemoBusy = true;
      this.comparisonBefore = null;
      this.comparisonAfter = null;
      this.clearComparisonResult();
      this.comparisonStatus = `Loading aligned ${option.label.toLowerCase()} demo pair…`;
      try {
        const [beforeResponse, afterResponse] = await Promise.all([
          fetch(`/api/temporal_demo/${option.id}/before`),
          fetch(`/api/temporal_demo/${option.id}/after`),
        ]);
        if (!beforeResponse.ok) throw new Error(await this.responseError(beforeResponse));
        if (!afterResponse.ok) throw new Error(await this.responseError(afterResponse));
        const [beforeBlob, afterBlob] = await Promise.all([
          beforeResponse.blob(), afterResponse.blob(),
        ]);
        this.comparisonBefore = new File([beforeBlob], `${option.id}-before.tif`, { type: "image/tiff" });
        this.comparisonAfter = new File([afterBlob], `${option.id}-after.tif`, { type: "image/tiff" });
        this.comparisonBeforeLabel = option.before;
        this.comparisonAfterLabel = option.after;
        this.comparisonStatus = `${option.label} demos loaded. These rasters are synthetic examples.`;
        this.pushToast(`${option.label} demo pair loaded`, "info");
      } catch (error) {
        this.comparisonStatus = `Could not load temporal demo: ${error.message}`;
        this.pushToast(`Could not load temporal demo: ${error.message}`, "error");
      } finally {
        this.comparisonDemoBusy = false;
      }
    },
    aoiDownloadFilename(name) {
      return ({
        source_geotiff: "aoi-source.tif",
        classes: "aoi-classes.tif",
        confidence: "aoi-confidence.tif",
        tiles_csv: "aoi-tile-predictions.csv",
        briefing_html: "aoi-briefing.html",
      })[name] || name;
    },
    setChatImage(file) {
      if (!file) return;
      this.removeChatImage();
      this.chatImageFile = file;
      this.chatImagePreview = file.type.startsWith("image/")
        ? URL.createObjectURL(file) : "";
    },
    setFabImage(file) {
      if (!file) return;
      this.removeFabImage();
      this.fabFile = file;
      this.fabPreviewUrl = file.type.startsWith("image/")
        ? URL.createObjectURL(file) : "";
    },
    removeChatImage(revoke = true) {
      if (revoke && this.chatImagePreview) URL.revokeObjectURL(this.chatImagePreview);
      this.chatImageFile = null;
      this.chatImagePreview = "";
    },
    removeFabImage(revoke = true) {
      if (revoke && this.fabPreviewUrl) URL.revokeObjectURL(this.fabPreviewUrl);
      this.fabFile = null;
      this.fabPreviewUrl = "";
    },
    clearActiveChatImage() {
      this.activeChatImage = null;
      this.chatImageRevision += 1;
    },
    onChatDrop(files) {
      const file = [...files].find(item => item.type.startsWith("image/"));
      if (file) this.setChatImage(file);
    },
    imageUrlForRef(ref) {
      if (ref.startsWith("upload:")) {
        return `/api/upload_file?name=${encodeURIComponent(ref.slice(7))}`;
      }
      if (ref.startsWith("dataset:")) {
        const rest = ref.slice(8);
        const separator = rest.indexOf(":");
        const split = rest.slice(0, separator);
        const name = rest.slice(separator + 1);
        return `/api/dataset_image?split=${encodeURIComponent(split)}&name=${encodeURIComponent(name)}`;
      }
      return "";
    },
    scrollChatsToBottom() {
      nextTick(() => {
        const mainLog = document.getElementById("chat-log");
        // the welcome screen starts at the top; only conversations follow the end
        if (mainLog && this.messages.length) mainLog.scrollTop = mainLog.scrollHeight;
        if (this.$refs.fabLog) this.$refs.fabLog.scrollTop = this.$refs.fabLog.scrollHeight;
      });
    },
    async loadDashboard() {
      try {
        const data = await requestJson("/api/dashboard");
        this.kpis = [
          { label: "Recorded runs", value: data.kpis.runs, hint: "validated checkpoints" },
          { label: "Predictions", value: data.kpis.predictions, hint: "stored tile + image rows" },
          { label: "Sessions", value: data.kpis.sessions, hint: "geo DB records" },
          { label: "Corrections", value: data.kpis.corrections, hint: "analyst reviews" },
        ];
        this.sessions = data.sessions;
        this.classCounts = data.class_counts;
        this.dashboardRuns = data.runs || [];
        this.db.spatial = data.kpis.database_spatial;
        await nextTick();
        this.renderDashboardCharts(data.runs);
      } catch (error) {
        this.chatStatus = `Dashboard unavailable: ${error.message}`;
      }
    },
    async loadModelDiagnostics() {
      // "auto" inspects the checkpoint auto mode would use (best macro-F1)
      const selected = this.selectedRun;
      const run = selected === "auto" ? this.autoRun?.name : selected;
      if (!run || run === "auto") {
        this.modelDiagnostics = null;
        this.modelDiagnosticsError = "Pick a recorded run to inspect its validation artifacts.";
        return;
      }
      this.modelDiagnosticsBusy = true;
      this.modelDiagnosticsError = "";
      try {
        const diagnostics = await requestJson(
          `/api/runs/${encodeURIComponent(run)}/diagnostics`);
        if (selected !== this.selectedRun) return;
        this.modelDiagnostics = diagnostics;
      } catch (error) {
        if (selected === this.selectedRun) {
          this.modelDiagnostics = null;
          this.modelDiagnosticsError = `Model diagnostics unavailable: ${error.message}`;
        }
      } finally {
        if (selected === this.selectedRun) this.modelDiagnosticsBusy = false;
      }
    },
    renderModelLabCharts() {
      if (typeof Chart === "undefined" || this.view !== "lab") return;
      const history = this.modelDiagnostics?.training?.history || [];
      const labels = history.map(item => `Epoch ${item.epoch}`);
      const lossCanvas = document.getElementById("chart-lab-loss");
      const scoreCanvas = document.getElementById("chart-lab-score");
      const line = (label, data, color, fill) => ({
        label, data, borderColor: color, fill, tension: 0.3,
        pointRadius: 0, pointHoverRadius: 4, borderWidth: 2,
      });
      const lineOptions = {
        responsive: true, maintainAspectRatio: false,
        interaction: { intersect: false, mode: "index" },
        plugins: { legend: { position: "bottom" } },
        scales: {
          x: { grid: { display: false } },
          y: {
            min: 0, max: 1,
            grid: { color: this.themeColor("--line-soft") },
            ticks: { callback: value => `${Math.round(value * 100)}%` },
          },
        },
      };
      if (lossCanvas) {
        this.charts.labLoss?.destroy();
        this.charts.labLoss = new Chart(lossCanvas, {
          type: "line",
          data: {
            labels,
            datasets: [
              line("Train loss", history.map(item => item.train_loss), "#4d8ef7", true),
              line("Validation loss", history.map(item => item.val_loss), "#e5a640", false),
            ],
          },
          options: {
            responsive: true, maintainAspectRatio: false,
            interaction: { intersect: false, mode: "index" },
            plugins: { legend: { position: "bottom" } },
            scales: {
              x: { grid: { display: false } },
              y: { beginAtZero: true, grid: { color: this.themeColor("--line-soft") } },
            },
          },
        });
      }
      if (scoreCanvas) {
        this.charts.labScore?.destroy();
        this.charts.labScore = new Chart(scoreCanvas, {
          type: "line",
          data: {
            labels,
            datasets: [
              line("Validation accuracy", history.map(item => Number(item.val_acc) / 100), "#3fbf86", true),
              line("Validation macro-F1", history.map(item => item.val_macro_f1), "#a48bfa", false),
            ],
          },
          options: lineOptions,
        });
      }
    },
    async loadAgentStatus() {
      try {
        const status = await requestJson("/api/agent/status");
        this.agent.loaded = status.agent_loaded;
        this.agent.multimodal = status.multimodal;
        this.agent.model = status.model_name;
        this.agent.context = status.context;
        this.agent.contextRows = status.context?.tile_rows || [];
        this.agent.classifierLoaded = Boolean(status.classifier_loaded);
        this.agent.detectorsLoaded = status.detectors_loaded || [];
        this.agent.unread = false;
      } catch (error) {
        this.agent.loaded = false;
        this.chatStatus = `Agent status unavailable: ${error.message}`;
      }
    },
    async loadAgentContext() {
      try {
        const data = await requestJson("/api/agent/context");
        this.agent.contextRows = data.rows || [];
        this.agent.context = {
          tiles: data.tiles, run: data.run, source: data.source,
          location: data.location, crs: data.crs, bounds: data.bounds,
          width: data.width, height: data.height,
          tile_size: data.tile_size, stride: data.stride,
          labeled: data.labeled, change_available: !!data.change,
        };
      } catch (error) {
        this.chatStatus = `Agent context unavailable: ${error.message}`;
      }
    },
    renderDashboardCharts(runs = []) {
      if (typeof Chart === "undefined") return;
      const mixCanvas = document.getElementById("chart-mix");
      const runsCanvas = document.getElementById("chart-runs");
      if (mixCanvas) {
        this.charts.mix?.destroy();
        const labels = Object.keys(this.classCounts);
        this.charts.mix = new Chart(mixCanvas, {
          type: "bar",
          data: {
            labels,
            datasets: [{
              data: labels.map(label => this.classCounts[label]),
              backgroundColor: labels.map(label => this.colorFor(label, 0.55)),
              borderColor: labels.map(label => this.colorFor(label)),
              borderWidth: 1,
              borderRadius: 2,
              barPercentage: 0.78,
              categoryPercentage: 0.9,
            }],
          },
          options: {
            indexAxis: "y",
            responsive: true,
            maintainAspectRatio: false,
            plugins: { legend: { display: false } },
            scales: {
              x: { beginAtZero: true, grid: { color: this.themeColor("--line-soft") }, ticks: { precision: 0 } },
              y: { grid: { display: false }, ticks: { color: this.themeColor("--text-dim") } },
            },
          },
        });
      }
      if (runsCanvas) {
        this.charts.runs?.destroy();
        this.charts.runs = new Chart(runsCanvas, {
          type: "bar",
          data: {
            labels: runs.map(run => run.name),
            datasets: [
              {
                label: "macro-F1", data: runs.map(run => run.macro_f1),
                backgroundColor: "rgba(77,142,247,.78)", borderColor: "#4d8ef7", borderWidth: 0, borderRadius: 4,
              },
              {
                label: "accuracy", data: runs.map(run => run.accuracy),
                backgroundColor: "rgba(63,191,134,.72)", borderColor: "#3fbf86", borderWidth: 0, borderRadius: 4,
              },
            ],
          },
          options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: { legend: { position: "bottom" } },
            scales: {
              x: { grid: { display: false } },
              y: {
                min: 0, max: 1,
                grid: { color: this.themeColor("--line-soft") },
                ticks: { callback: value => `${Math.round(value * 100)}%` },
              },
            },
          },
        });
      }
    },
    renderLiveCharts() {
      if (typeof Chart === "undefined") return;
      const canvas = document.getElementById("chart-live");
      if (!canvas) return;
      const counts = {};
      for (const item of this.liveItems) {
        counts[item.predicted_class] = (counts[item.predicted_class] || 0) + 1;
      }
      const labels = Object.keys(counts);
      if (!labels.length) {
        this.charts.live?.destroy();
        this.charts.live = null;
        return;
      }
      if (this.itemSource === "eval") {
        this.charts.live?.destroy();
        this.charts.live = null;
        return;
      }
      this.charts.live?.destroy();
      this.charts.live = new Chart(canvas, {
        type: "doughnut",
        data: {
          labels,
          datasets: [{
            data: labels.map(label => counts[label]),
            backgroundColor: labels.map(label => this.colorFor(label, 0.85)),
            hoverBackgroundColor: labels.map(label => this.colorFor(label, 1)),
            borderColor: this.themeColor("--surface"),
            borderWidth: 2,
            hoverOffset: 6,
          }],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          animation: { duration: 380, easing: "easeOutQuart" },
          cutout: "62%",
          plugins: {
            legend: {
              position: "right",
              labels: { color: this.themeColor("--text-dim"), boxWidth: 9, boxHeight: 9, padding: 10 },
            },
            tooltip: {
              callbacks: {
                label: context => {
                  const label = context.label || "";
                  const value = context.raw || 0;
                  const total = context.chart.data.datasets[0].data.reduce((a, b) => a + b, 0);
                  return `${label}: ${value} (${((value / total) * 100).toFixed(1)}%)`;
                },
              },
            },
          },
        },
      });
    },
    renderEvalChart() {
      if (this.analysisSubView !== "eval" || this.view !== "analyze") return;
      if (!this.evalSummary) return;
      this.charts.eval?.destroy();
      this.charts.evalPie?.destroy();
      this.charts.eval = null;
      this.charts.evalPie = null;
    },
    renderEvalCharts() {
      this.renderEvalChart();
    },
    matrixCellStyle(value, isDiagonal, rowTotal) {
      if (!value) return {};
      if (isDiagonal) {
        const share = rowTotal ? value / rowTotal : 0;
        return { background: `rgba(63,191,134,${0.15 + share * 0.6})`, fontWeight: 600 };
      }
      const max = this.evalStats?.maxCell || 1;
      return { background: `rgba(229,83,75,${0.12 + (value / max) * 0.7})` };
    },
    exportLiveCsv() {
      const header = ["image", "predicted_class", "confidence", "margin", "needs_review",
        "second_class", "second_score", "true_class", "correct"];
      const lines = [header.join(",")];
      for (const row of this.liveRows) {
        const second = (row.top_k || [])[1] || ["", ""];
        const values = [row.image || row.image_ref || `item_${row.index + 1}`, row.predicted_class,
          row.confidence.toFixed(4), row.margin === null ? "" : row.margin.toFixed(4),
          row.uncertain ? "yes" : "no", second[0], second[1] === "" ? "" : Number(second[1]).toFixed(4),
          row.true_class || "", row.true_class ? String(row.correct) : ""];
        lines.push(values.map(value => `"${String(value).replace(/"/g, '""')}"`).join(","));
      }
      const blob = new Blob([lines.join("\n")], { type: "text/csv" });
      const link = document.createElement("a");
      link.href = URL.createObjectURL(blob);
      link.download = `satscene_${this.itemSource}_predictions.csv`;
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 2000);
    },
    askAboutBatch() {
      this.view = "chat";
      this.send("Summarise this batch of classified images: the class mix, how confident the model is, "
        + "which images need review first and why.");
    },
    askAboutEvaluation() {
      const stats = this.evalStats;
      if (!stats) return;
      const weakest = stats.weakest.map(row => `${row.name} (F1 ${(row.f1 * 100).toFixed(0)}%)`).join(", ");
      this.view = "chat";
      this.send(`Explain this ${this.evalSplit} evaluation of the selected model: accuracy `
        + `${(stats.accuracy * 100).toFixed(1)}%, macro-F1 ${(stats.macroF1 * 100).toFixed(1)}%, `
        + `calibration error ${(stats.ece * 100).toFixed(1)} points. The weakest classes are ${weakest}. `
        + "Which classes does the model confuse and what should I do next?");
    },
    async startNewAnalysis() {
      try {
        await requestJson("/api/agent/context", { method: "DELETE" });
        this.liveItems = [];
        this.evalSummary = null;
        this.evalAccuracy = null;
        this.aoiSummary = null;
        this.aoiResultKind = "";
        this.aoiBriefing = null;
        this.aoiTiles = [];
        this.aoiSessionId = null;
        this.selectedAoiTile = null;
        this.aoiReviewStatus = "";
        this.comparisonResult = null;
        this.comparisonStatus = "";
        this.aoiRaster = null;
        this.agent.context = null;
        this.agent.contextRows = [];
        this.itemSource = "live";
        this.clearChat();
        this.analysisSubView = "live";
        this.view = "analyze";
      } catch (error) {
        this.chatStatus = `Could not clear the previous analysis: ${error.message}`;
      }
    },
    async onDropImages(fileList) {
      const files = [...fileList].filter(file =>
        file.type.startsWith("image/") ||
        /\.(?:avif|bmp|dib|gif|heic|heif|jpe?g|png|tiff?|webp)$/i.test(file.name));
      if (!files.length || this.liveBusy || this.cacheClearBusy || this.evalBusy) return;
      const batchId = crypto.randomUUID();
      this.itemSource = "live";
      this.liveItems = [];
      this.liveError = "";
      this.evalSummary = null;
      this.liveBusy = true;
      try {
        for (const file of files) {
          const form = new FormData();
          form.append("files", file);
          form.append("run", this.selectedRun);
          form.append("persist", "false");
          form.append("batch_id", batchId);
          try {
            const result = await requestJson("/api/classify", { method: "POST", body: form });
            const report = result.reports[0];
            this.liveItems.push({
              ...report,
              url: `/api/upload_file?name=${encodeURIComponent(result.image_names[0])}`,
              image_ref: result.image_refs[0],
            });
            await this.loadAgentStatus();
          } catch (error) {
            this.liveError = `Classification failed for ${file.name}: ${error.message}`;
          }
        }
      } finally {
        this.liveBusy = false;
        if (this.$refs.fileImage) this.$refs.fileImage.value = "";
        await this.loadStudioStorage();
      }
    },
    async runEval() {
      if (this.liveBusy || this.cacheClearBusy) return;
      this.evalBusy = true;
      this.evalDone = 0;
      this.evalTotal = 0;
      this.evalAccuracy = null;
      this.evalSummary = null;
      this.itemSource = "eval";
      this.liveItems = [];
      const form = new FormData();
      const split = this.evalSplit;
      form.append("split", split);
      form.append("run", this.selectedRun);
      if (this.evalLimit) form.append("limit", String(this.evalLimit));
      try {
        const response = await fetch("/api/eval_stream", { method: "POST", body: form });
        if (!response.ok) throw new Error(await this.responseError(response));
        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";
        let completed = false;
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });
          const events = buffer.split("\n\n");
          buffer = events.pop();
          const consumeEvent = async raw => {
            const event = readSseData(raw);
            if (!event) return;
            if (event.type === "error") throw new Error(event.error);
            if (event.type === "start") {
              this.evalTotal = event.total;
            } else if (event.type === "batch") {
              for (const item of event.items) {
                this.liveItems.push({
                  ...item,
                  url: `/api/dataset_image?split=${encodeURIComponent(split)}&name=${encodeURIComponent(item.image)}`,
                  image_ref: `dataset:${split}:${item.image}`,
                });
              }
              this.evalDone = event.done;
            } else if (event.type === "done") {
              this.evalSummary = event.summary;
              this.evalAccuracy = Number.isFinite(event.summary.accuracy)
                ? `${(event.summary.accuracy * 100).toFixed(1)}%` : "—";
              this.evalCsvUrl = event.csv_url;
              completed = true;
            }
          };
          for (const raw of events) await consumeEvent(raw);
        }
        buffer += decoder.decode();
        if (buffer.trim()) {
          for (const raw of buffer.split("\n\n")) await consumeEvent(raw);
        }
        if (!completed) throw new Error("Evaluation stream ended before completion");
        await nextTick();
        this.renderEvalCharts();
        this.pushToast(`Evaluation complete · accuracy ${this.evalAccuracy}`, "ok");
        await this.loadAgentStatus();
      } catch (error) {
        this.chatStatus = `Evaluation failed: ${error.message}`;
        this.pushToast(`Evaluation failed: ${error.message}`, "error");
      } finally {
        this.evalBusy = false;
        await this.loadStudioStorage();
      }
    },
    async responseError(response) {
      const body = await response.text();
      try {
        return JSON.parse(body).detail || body;
      } catch {
        return body;
      }
    },
    setAoiRaster(file) {
      this.aoiRaster = file || null;
      this.aoiRasterDemo = null;
    },
    async selectAoiDemoUpload(scenario) {
      this.aoiDemoUploadBusy = true;
      this.aoiStatus = `Loading ${scenario} demo GeoTIFF…`;
      try {
        const response = await fetch(`/api/aoi_demo/${encodeURIComponent(scenario)}`);
        if (!response.ok) throw new Error(await this.responseError(response));
        const blob = await response.blob();
        const synthetic = response.headers.get("X-Aoi-Demo-Synthetic") === "true";
        const file = new File([blob], `${scenario}.tif`, { type: "image/tiff" });
        this.aoiRaster = file;
        this.aoiRasterDemo = { scenario, synthetic };
        this.aoiStatus = `${scenario} demo GeoTIFF ready to classify${synthetic ? " (synthetic example)" : ""}.`;
      } catch (error) {
        this.aoiStatus = `Could not load demo GeoTIFF: ${error.message}`;
      } finally {
        this.aoiDemoUploadBusy = false;
      }
    },
    clearAoiPlaceSelection() {
      const hadPlace = Boolean(this.aoiPlace);
      this.aoiPlaces = [];
      this.aoiPlace = null;
      this.aoiPlaceStatus = "";
      if (hadPlace) this.clearAoiAnalysis();
    },
    setAoiMode(mode) {
      this.aoiMode = mode;
      this.aoiStatus = "";
      if (mode === "fetch") this.aoiLocationMode = "place";
    },
    async searchAoiPlace() {
      if (!this.aoiPlaceQuery.trim()) {
        this.aoiPlaceStatus = "Enter a city, place, or a request such as “Analyze Paris”.";
        return;
      }
      this.aoiPlaceBusy = true;
      this.aoiPlaceStatus = "Searching OpenStreetMap for matching places…";
      this.aoiPlaces = [];
      this.aoiPlace = null;
      try {
        const result = await requestJson("/api/geocode_place", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ query: this.aoiPlaceQuery }),
        });
        this.aoiPlaces = result.results || [];
        this.aoiPlaceStatus = this.aoiPlaces.length
          ? `Found ${this.aoiPlaces.length} matches. Select the intended place.`
          : "No matching places found. Try adding a region or country.";
      } catch (error) {
        this.aoiPlaceStatus = `Place search failed: ${error.message}`;
      } finally {
        this.aoiPlaceBusy = false;
      }
    },
    selectAoiPlace(place) {
      const changed = !this.aoiPlace
        || this.aoiPlace.place_id !== place.place_id
        || this.aoiPlace.latitude !== place.latitude
        || this.aoiPlace.longitude !== place.longitude;
      this.aoiPlace = place;
      if (changed) this.clearAoiAnalysis();
      this.aoiStatus = "Selected place. Fetch imagery & classify it before asking the agent to interpret the results.";
    },
    async fetchAoi() {
      if (this.aoiMode === "upload" && !this.aoiRaster) {
        this.aoiStatus = "Choose a georeferenced GeoTIFF to analyze.";
        return;
      }
      if (this.aoiMode === "fetch" && this.aoiLocationMode === "place"
        && !this.aoiPlace) {
        this.aoiStatus = "Search for a place and select the correct result first.";
        return;
      }
      if (this.aoiMode === "fetch" && this.aoiLocationMode === "place"
        && !this.aoiPlaceBounds) {
        this.aoiStatus = "This place or area width exceeds the supported map coverage. Choose a smaller area or different center.";
        return;
      }
      if (this.aoiStride > this.aoiTileSize) {
        this.aoiStatus = "Stride must be no larger than tile size to avoid gaps.";
        return;
      }
      const placeBounds = this.aoiPlaceBounds;
      const bounds = this.aoiLocationMode === "place" ? placeBounds : this.bbox;
      if (this.aoiMode === "fetch"
        && (!bounds || !Number.isFinite(bounds.w) || !Number.isFinite(bounds.s)
          || !Number.isFinite(bounds.e) || !Number.isFinite(bounds.n)
          || bounds.w < -180 || bounds.e > 180
          || bounds.s < -85.2 || bounds.n > 85.2
          || bounds.w >= bounds.e || bounds.s >= bounds.n)) {
        this.aoiStatus = "Enter a valid bounding box: west < east and south < north.";
        return;
      }
      this.aoiBusy = true;
      this.aoiStatus = this.aoiMode === "fetch"
        ? "Fetching imagery, writing a georeferenced GeoTIFF, then classifying…"
        : this.aoiMode === "demo"
          ? "Preparing the local demo GeoTIFF and classifying…"
          : "Validating and classifying the uploaded GeoTIFF…";
      const form = new FormData();
      form.append("run", this.selectedRun);
      form.append("tile_size", String(this.aoiTileSize));
      form.append("stride", String(this.aoiStride));
      if (this.aoiMode === "upload") {
        form.append("raster", this.aoiRaster);
        if (this.aoiRasterDemo) {
          form.append("demo_scenario", this.aoiRasterDemo.scenario);
          form.append("demo_synthetic", String(this.aoiRasterDemo.synthetic));
        }
      } else if (this.aoiMode === "demo") {
        form.append("demo", "true");
        form.append("demo_scenario", this.aoiDemoScenario);
      } else if (this.aoiLocationMode === "place") {
        form.append("location", this.aoiPlace.display_name);
        form.append("place_lat", String(this.aoiPlace.latitude));
        form.append("place_lon", String(this.aoiPlace.longitude));
        form.append("area_km", String(this.aoiPlaceSizeKm));
        form.append("fetch", "true");
      } else {
        form.append("west", String(bounds.w));
        form.append("south", String(bounds.s));
        form.append("east", String(bounds.e));
        form.append("north", String(bounds.n));
        form.append("fetch", "true");
      }
      try {
        const result = await requestJson("/api/analyze_aoi", { method: "POST", body: form });
        this.aoiSummary = result.summary;
        this.aoiResultKind = "aoi";
        this.aoiBriefing = result.briefing || null;
        this.aoiTiles = result.tile_rows || [];
        this.comparisonResult = null;
        this.comparisonStatus = "";
        this.aoiSessionId = result.session_id;
        this.selectedAoiTile = null;
        this.aoiMapMode = "class";
        this.aoiReviewStatus = "";
        this.aoiClassFilter = "all";
        this.aoiRun = result.run;
        this.aoiPreview = result.preview_url;
        this.aoiDownloads = result.downloads;
        this.aoiProvenance = result.provenance;
        this.aoiResultLocation = result.summary.location || "Uploaded GeoTIFF";
        this.aoiStatus = `Analysis complete: ${result.summary.tiles} tiles classified with ${result.run}.`;
        if (result.provenance?.tiles_failed) {
          this.aoiStatus += ` ${result.provenance.tiles_failed} imagery tiles could not be fetched.`;
        }
        this.pushToast(`AOI classified · ${result.summary.tiles} tiles · ${result.run}`, "ok");
        await this.loadAgentStatus();
      } catch (error) {
        this.aoiStatus = `AOI analysis failed: ${error.message}`;
        this.pushToast(`AOI analysis failed: ${error.message}`, "error");
      } finally {
        this.aoiBusy = false;
        await this.loadStudioStorage();
      }
    },
    async compareDates() {
      if (!this.comparisonBefore || !this.comparisonAfter) {
        this.comparisonStatus = "Choose both date rasters before comparing.";
        return;
      }
      if (this.aoiStride > this.aoiTileSize) {
        this.comparisonStatus = "Stride must be no larger than tile size to avoid gaps.";
        return;
      }
      this.comparisonBusy = true;
      this.clearComparisonResult();
      this.comparisonStatus = "Checking raster alignment and classifying both dates…";
      const form = new FormData();
      form.append("before", this.comparisonBefore);
      form.append("after", this.comparisonAfter);
      form.append("before_label", this.comparisonBeforeLabel || this.comparisonBefore.name);
      form.append("after_label", this.comparisonAfterLabel || this.comparisonAfter.name);
      form.append("run", this.selectedRun);
      form.append("tile_size", String(this.aoiTileSize));
      form.append("stride", String(this.aoiStride));
      try {
        this.comparisonResult = await requestJson("/api/compare_aoi", {
          method: "POST", body: form,
        });
        this.aoiSessionId = this.comparisonResult.session_id;
        this.aoiSummary = { ...this.comparisonResult.after, ...this.comparisonResult.grid };
        this.aoiResultKind = "comparison";
        this.aoiBriefing = null;
        this.aoiTiles = this.comparisonResult.tile_rows || [];
        this.selectedAoiTile = null;
        this.aoiMapMode = "class";
        this.aoiReviewStatus = "";
        this.aoiClassFilter = "all";
        this.aoiRun = this.comparisonResult.run;
        this.aoiResultLocation = `${this.comparisonResult.before.label} → ${this.comparisonResult.after.label}`;
        this.aoiPreview = "";
        this.aoiDownloads = null;
        this.aoiProvenance = null;
        this.aoiStatus = `After-date tile grid loaded: ${this.aoiSummary.tiles} tiles`;
        this.comparisonStatus = "Date comparison complete.";
        this.pushToast("Date comparison complete", "ok");
        await this.loadAgentStatus();
      } catch (error) {
        this.comparisonResult = null;
        this.comparisonStatus = `Date comparison failed: ${error.message}`;
        this.pushToast(`Date comparison failed: ${error.message}`, "error");
      } finally {
        this.comparisonBusy = false;
      }
    },
    async askAboutTile(tile) {
      if (this.aoiTileBusy || this.chatBusy) return;
      if (!this.aoiSessionId) {
        this.aoiReviewStatus = "Cannot inspect this tile: the analysis session is unavailable.";
        return;
      }
      const sessionId = this.aoiSessionId;
      const revision = this.chatImageRevision;
      this.aoiTileBusy = true;
      this.aoiReviewStatus = "Preparing tile image for visual analysis…";
      let result;
      try {
        result = await requestJson(`/api/sessions/${sessionId}/tile-image`, {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ col: tile.col, row: tile.row }),
        });
        if (!result.image_ref) throw new Error("The tile image reference is missing");
        if (revision !== this.chatImageRevision || sessionId !== this.aoiSessionId
          || this.selectedAoiTile !== tile) {
          this.aoiReviewStatus = "Tile selection or chat changed; please try again.";
          return;
        }
      } catch (error) {
        this.aoiReviewStatus = `Cannot inspect this tile: ${error.message}`;
        return;
      } finally {
        this.aoiTileBusy = false;
      }
      this.aoiReviewStatus = "";
      const question = `Explain the ${tile.predicted_class} prediction at the tile `
        + `starting at pixel column ${tile.col}, row ${tile.row} (raster CRS: ${tile.crs || this.aoiSummary?.crs || "unknown"}). `
        + `Confidence is ${(tile.confidence * 100).toFixed(1)}%. Describe visible evidence and whether it is worth verifying.`;
      this.view = "chat";
      await this.send(question, null, result.image_ref, "main",
        `Tile (${tile.col}, ${tile.row})`, "", sessionId);
    },
    selectAoiTile(tile) {
      this.selectedAoiTile = tile;
      this.aoiCorrectionClass = tile.predicted_class;
      this.aoiCorrectionNote = "";
      this.aoiReviewStatus = tile.review_action
        ? `Saved review action: ${tile.review_action}`
        : "";
    },
    async saveAoiCorrection(action) {
      const tile = this.selectedAoiTile;
      if (!tile || !this.aoiSessionId || this.aoiReviewBusy) return;
      const payload = {
        tile_col: tile.col,
        tile_row: tile.row,
        action,
        note: this.aoiCorrectionNote.trim() || null,
      };
      if (action === "correct") payload.true_class = this.aoiCorrectionClass;
      this.aoiReviewBusy = true;
      this.aoiReviewStatus = "Saving tile review…";
      try {
        const saved = await requestJson(
          `/api/sessions/${this.aoiSessionId}/corrections`,
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
          });
        this.selectedAoiTile = {
          ...tile,
          review_action: saved.action,
          true_class: saved.true_class,
        };
        this.aoiReviewStatus = `Saved ${saved.action} review for ${saved.predicted_class}`
          + (saved.true_class ? ` → ${saved.true_class}` : "") + ".";
        this.pushToast(`Tile review saved · ${saved.action}`, "ok");
        await this.loadDashboard();
      } catch (error) {
        this.aoiReviewStatus = `Could not save tile review: ${error.message}`;
      } finally {
        this.aoiReviewBusy = false;
      }
    },
    askAboutChange() {
      this.view = "chat";
      this.send("Explain the land-cover change between the two analyzed dates. "
        + "Summarize the largest class-share shifts in percentage points and "
        + "caveats about this classifier-based comparison.");
    },
    askAboutAoi() {
      if (!this.aoiBriefing || !this.aoiSessionId) return;
      const briefing = this.aoiBriefing;
      const dominant = briefing.dominant_class?.name || "none";
      const share = briefing.dominant_class
        ? `${(briefing.dominant_class.share * 100).toFixed(1)}%` : "unavailable";
      const bounds = this.aoiSummary?.bounds_wsen;
      const boundsText = Array.isArray(bounds) && bounds.length === 4
        ? `W ${Number(bounds[0]).toFixed(5)}, S ${Number(bounds[1]).toFixed(5)}, `
        + `E ${Number(bounds[2]).toFixed(5)}, N ${Number(bounds[3]).toFixed(5)} `
        + `(EPSG:4326)`
        : "AOI bounds unavailable";
      const classMix = briefing.class_mix
        .map(row => `${row.name}: ${row.tiles} tiles (${(row.share * 100).toFixed(1)}%)`)
        .join("; ") || "no class counts available";
      // AOI interpretation uses the saved classified session, not a leftover
      // image attached to the chat from a previous tile inspection.
      this.clearActiveChatImage();
      this.removeChatImage();
      this.view = "chat";
      this.send(
        `Interpret the classified AOI results for ${this.aoiResultLocation}. `
        + `The selected area is bounded by ${boundsText}. Interpret the predictions within `
        + `that extent and explain what the W, S, E, and N values describe. `
        + `The model classified ${briefing.tile_count} tiles. The most frequent label is `
        + `${dominant} (${share} of tile predictions); mean confidence is `
        + `${briefing.confidence.mean === null ? "unavailable" : `${(briefing.confidence.mean * 100).toFixed(1)}%`}; `
        + `${briefing.low_confidence.tiles} tiles were flagged for review. Class mix: ${classMix}. `
        + `Explain how the class mix describes this area, which tiles need review, and what `
        + `the classification can and cannot tell me. `
        + `Treat these as scene-classifier predictions: tile shares are not land-area percentages, `
        + `confidence is not accuracy, and do not claim ground truth or pixel-level segmentation.`,
        null, "", "main", "", "", null, this.aoiSessionId,
      );
    },
    async onDropDetect(fileList) {
      const file = [...fileList].find(item => item.type.startsWith("image/"));
      if (!file) return;
      this.detectBusy = true;
      this.detectResult = null;
      this.detectStatus = "Running object detection…";
      const form = new FormData();
      form.append("image", file);
      form.append("kind", this.detectKind);
      form.append("confidence", String(this.detectConf));
      try {
        this.detectResult = await requestJson("/api/detect", { method: "POST", body: form });
        const regions = this.detectResult.count;
        this.detectStatus = `Detection complete: ${regions} detected region`
          + (regions === 1 ? "" : "s");
        this.pushToast(`Detection complete · ${regions} region${regions === 1 ? "" : "s"}`, "ok");
        await nextTick();
        this.renderDetectionOverlay();
      } catch (error) {
        this.detectStatus = `Detection failed: ${error.message}`;
        this.pushToast(`Detection failed: ${error.message}`, "error");
      } finally {
        this.detectBusy = false;
      }
    },
    renderDetectionOverlay() {
      const image = this.$refs.detectImage;
      const canvas = this.$refs.detectCanvas;
      if (!image?.complete || !image.naturalWidth || !canvas || !this.detectResult) return;
      const sourceWidth = this.detectResult.image_size?.width || image.naturalWidth;
      const sourceHeight = this.detectResult.image_size?.height || image.naturalHeight;
      const scale = Math.min(1, 2048 / Math.max(sourceWidth, sourceHeight));
      canvas.width = Math.max(1, Math.round(sourceWidth * scale));
      canvas.height = Math.max(1, Math.round(sourceHeight * scale));
      const context = canvas.getContext("2d");
      context.clearRect(0, 0, canvas.width, canvas.height);
      context.drawImage(image, 0, 0, canvas.width, canvas.height);
      context.lineWidth = Math.max(2, canvas.width / 350);
      context.font = `600 ${Math.max(12, canvas.width / 55)}px system-ui, sans-serif`;
      for (const detection of this.detectResult.detections) {
        const color = this.colorFor(detection.class);
        const segment = detection.segment;
        if (Array.isArray(segment) && segment.length >= 3) {
          context.beginPath();
          segment.forEach(([x, y], index) => {
            const pointX = x * scale;
            const pointY = y * scale;
            if (index === 0) context.moveTo(pointX, pointY);
            else context.lineTo(pointX, pointY);
          });
          context.closePath();
          context.globalAlpha = 0.28;
          context.fillStyle = color;
          context.fill();
          context.globalAlpha = 1;
          context.strokeStyle = color;
          context.stroke();
        } else {
          const x = detection.box.x * scale;
          const y = detection.box.y * scale;
          const width = detection.box.w * scale;
          const height = detection.box.h * scale;
          context.strokeStyle = color;
          context.strokeRect(x, y, width, height);
        }
        const x = detection.box.x * scale;
        const y = detection.box.y * scale;
        const label = `${detection.class} ${(detection.confidence * 100).toFixed(0)}%`;
        const labelHeight = Math.max(18, canvas.width / 35);
        const labelWidth = context.measureText(label).width + 10;
        context.fillStyle = color;
        context.fillRect(x, Math.max(0, y - labelHeight), labelWidth, labelHeight);
        context.fillStyle = "#18222e";
        context.fillText(label, x + 5, Math.max(labelHeight - 5, y - 5));
      }
    },
    askAboutDetection() {
      if (!this.detectResult) return;
      const counts = this.detectionClassCounts
        .map(entry => `${entry.name}: ${entry.count}`).join(", ") || "no regions detected";
      const prompt = `Review this satellite image visually. The scene detector recorded `
        + `${this.detectResult.count} candidate regions (${counts}). Describe what is visible `
        + `and whether the broad scene labels seem plausible. Treat detector counts as model `
        + `predictions, not a verified inventory of physical objects. Do not invent segmentation masks.`;
      this.view = "chat";
      this.send(
        prompt, null, this.detectResult.image_ref, "main",
        "Detection result", this.detectResult.image_url,
      );
    },
    askAboutItem(item) {
      this.view = "chat";
      const name = item.image || item.predicted_class || "this image";
      const alternatives = (item.top_k || [])
        .slice(0, 3)
        .map(([label, score]) => `${label} ${(Number(score) * 100).toFixed(1)}%`)
        .join(", ");
      const coordinate = Number.isFinite(Number(item.center_x))
        && Number.isFinite(Number(item.center_y))
        ? ` Tile center: x ${Number(item.center_x).toFixed(5)}, y ${Number(item.center_y).toFixed(5)} in ${item.crs || "the source CRS"}.`
        : "";
      const reference = item.true_class
        ? ` The dataset reference label for this evaluation image is ${item.true_class}; compare it with the prediction as evaluation evidence, not proof about all imagery.`
        : "";
      const question = `Review this image-level scene-classification result against the attached satellite image. `
        + `The selected model predicted ${item.predicted_class || "an unavailable class"} `
        + `with confidence ${(Number(item.confidence || 0) * 100).toFixed(1)}%`
        + `${item.low_confidence ? " and marked it for review" : ""}. `
        + `${alternatives ? `Its top alternatives were ${alternatives}.` : ""}`
        + `${coordinate}${reference} Describe visible evidence that supports or conflicts with the predicted scene label, mention the strongest alternative when relevant, and explain what remains uncertain. Treat confidence as a model score, not correctness; one tile label is not pixel segmentation.`;
      this.send(question, null, item.image_ref || "", "main", name, item.url || "");
    },
    async send(text, imageFile = null, imageRef = "", target = "main",
      imageLabel = "", imageUrl = "", imageSessionId = null,
      contextSessionId = null) {
      const message = String(text || "").trim();
      const selectedFile = imageRef ? null : (imageFile
        || (target === "main" ? this.chatImageFile : this.fabFile));
      const selectedPreview = imageFile
        ? (target === "main" ? this.chatImagePreview : this.fabPreviewUrl)
        : (target === "main" ? this.chatImagePreview : this.fabPreviewUrl);
      if ((!message && !selectedFile && !imageRef) || this.chatBusy || this.aoiTileBusy) return;
      const previousImage = this.activeChatImage;
      const requestedRef = selectedFile ? "" : (imageRef || previousImage?.ref || "");
      const requestedSessionId = selectedFile ? null : (imageRef
        ? imageSessionId : previousImage?.sessionId || null);
      if (selectedFile || imageRef) this.clearActiveChatImage();
      const imageRevision = this.chatImageRevision;
      const history = this.messages
        .filter(item => item.role === "user" || item.role === "assistant")
        .slice(-8)
        .map(item => ({ role: item.role, content: item.text }));
      const userText = message || "Describe this image.";
      const userMessage = {
        role: "user", text: userText,
        image: selectedFile
          ? (selectedPreview || URL.createObjectURL(selectedFile))
          : (imageUrl || this.imageUrlForRef(requestedRef)),
        imageLabel: imageLabel || selectedFile?.name || previousImage?.label || "",
      };
      const answer = reactive({
        role: "assistant", text: "", trace: [], agent: null,
        pending: true,
        streaming: false,
        elapsed: null,
        status: "",
      });
      this.messages.push(userMessage, answer);
      this.fabMessages.push(userMessage, answer);
      this.scrollChatsToBottom();
      this.chatBusy = true;
      this.chatStatus = "";
      this.agent.unread = target !== "fab" && this.fabOpen;
      const form = new FormData();
      form.append("message", userText);
      form.append("history", JSON.stringify(history));
      form.append("run", this.selectedRun);
      form.append("agent", target === "main" ? this.chatAgent : "auto");
      if (selectedFile) form.append("image", selectedFile);
      if (requestedRef) form.append("image_ref", requestedRef);
      const sessionId = contextSessionId ?? requestedSessionId;
      if (sessionId != null) form.append("session_id", String(sessionId));
      if (target === "main") this.removeChatImage(!selectedFile);
      else this.removeFabImage(!selectedFile);
      const controller = new AbortController();
      activeChatController = controller;
      try {
        const response = await fetch("/api/chat/stream", {
          method: "POST", body: form, signal: controller.signal,
        });
        if (!response.ok) throw new Error(await this.responseError(response));
        if (!response.body) throw new Error("The agent response stream was empty");
        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";
        let finished = false;
        const consumeEvent = async raw => {
          const event = readSseData(raw);
          if (!event) return;
          if (event.type === "image" && imageRevision === this.chatImageRevision) {
            this.activeChatImage = {
              ref: event.image_ref,
              sessionId: requestedSessionId,
              label: imageLabel || selectedFile?.name
                || (previousImage?.ref === event.image_ref ? previousImage.label : "Image"),
              url: imageUrl || this.imageUrlForRef(event.image_ref),
            };
          } else if (event.type === "agent") {
            answer.agent = event.agent || null;
          } else if (event.type === "status") {
            answer.pending = true;
            answer.status = event.message || "";
          } else if (event.type === "trace") {
            answer.trace = event.trace || [];
          } else if (event.type === "token") {
            answer.pending = false;
            answer.streaming = true;
            answer.status = "";
            answer.text += event.text || "";
            await nextTick();
            this.scrollChatsToBottom();
            await waitForPaint();
          } else if (event.type === "done") {
            answer.text = event.answer || answer.text;
            answer.trace = event.trace || answer.trace;
            answer.agent = event.agent || answer.agent;
            answer.elapsed = event.elapsed_s ?? null;
            answer.pending = false;
            answer.streaming = false;
            answer.status = "";
            finished = true;
          } else if (event.type === "error") {
            throw new Error(event.error || "The agent failed to generate a response");
          }
        };
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });
          const events = buffer.replace(/\r\n/g, "\n").split("\n\n");
          buffer = events.pop();
          for (const raw of events) await consumeEvent(raw);
        }
        buffer += decoder.decode();
        if (buffer.trim()) await consumeEvent(buffer);
        if (!finished) throw new Error("The agent stream ended without a final response");
        if (target === "fab") this.agent.unread = true;
        await this.loadAgentStatus();
      } catch (error) {
        answer.pending = false;
        answer.streaming = false;
        if (error.name === "AbortError") {
          if (answer.text) answer.text += "\n\nGeneration stopped.";
          else answer.text = "Generation stopped.";
          this.chatStatus = "Generation stopped";
        } else {
          answer.text = answer.text
            ? `${answer.text}\n\n⚠️ ${error.message}`
            : `⚠️ ${error.message}`;
          this.chatStatus = `Agent request failed: ${error.message}`;
        }
      } finally {
        if (activeChatController === controller) activeChatController = null;
        this.chatBusy = false;
        if (!this.chatStatus.startsWith("Agent request failed:")
          && this.chatStatus !== "Generation stopped") this.chatStatus = "";
      }
    },
    stopChat() {
      activeChatController?.abort();
    },
    sendFab(text) {
      this.send(text, this.fabFile, "", "fab");
    },
    clearChat() {
      const imageUrls = new Set(
        [...this.messages, ...this.fabMessages]
          .map(message => message.image)
          .filter(image => image?.startsWith("blob:")),
      );
      for (const imageUrl of imageUrls) {
        URL.revokeObjectURL(imageUrl);
      }
      this.messages = [];
      this.fabMessages = [];
      this.chatStatus = "";
      this.clearActiveChatImage();
      this.removeChatImage();
      this.removeFabImage();
    },
    async clearContext() {
      try {
        await requestJson("/api/agent/context", { method: "DELETE" });
        this.agent.context = null;
        this.agent.contextRows = [];
        this.liveItems = [];
        this.clearChat();
      } catch (error) {
        this.chatStatus = `Could not clear agent context: ${error.message}`;
      }
    },
    async loadStudioStorage() {
      try {
        this.studioStorage = await requestJson("/api/storage");
        this.studioStorageStatus = "";
      } catch (error) {
        this.studioStorageStatus = `Storage usage unavailable: ${error.message}`;
      }
    },
    async clearLiveCache() {
      if (this.cacheClearBusy || this.liveBusy || this.evalBusy || this.aoiBusy ||
        this.comparisonBusy || this.aoiReviewBusy || this.aoiTileBusy || this.chatBusy) return;
      const confirmed = window.confirm(
        "Delete Studio's temporary files: AOI GeoTIFFs, previews, reports, CSV exports, " +
        "cached demo imagery, GeoData files, and uploaded files? Saved sessions, the " +
        "database, and model runs remain; demo imagery can be regenerated. Downloads " +
        "and image links to deleted files will stop working.",
      );
      if (!confirmed) return;
      this.cacheClearBusy = true;
      this.cacheClearStatus = "";
      try {
        const result = await requestJson("/api/cache", { method: "DELETE" });
        this.itemSource = "live";
        this.liveItems = [];
        this.evalSummary = null;
        this.evalAccuracy = null;
        this.evalCsvUrl = "";
        this.evalDone = 0;
        this.evalTotal = 0;
        this.agent.context = null;
        this.agent.contextRows = [];
        this.aoiSummary = null;
        this.aoiResultKind = "";
        this.aoiBriefing = null;
        this.aoiTiles = [];
        this.aoiSessionId = null;
        this.aoiPreview = "";
        this.aoiDownloads = null;
        this.aoiProvenance = null;
        this.aoiRun = "";
        this.aoiResultLocation = "";
        this.comparisonResult = null;
        this.comparisonStatus = "";
        this.aoiStatus = "Studio cache cleared. Run a new AOI analysis to recreate its outputs.";
        this.studioStorageStatus = "";
        this.clearChat();
        this.studioStorage = result.storage;
        this.cacheClearStatus = `Cleared ${result.deleted_files} Studio file(s) ` +
          `(${result.freed_mb} MB freed; ${result.deleted_uploads} upload(s)). ` +
          "Saved sessions, the database, and model runs were kept.";
        this.pushToast(`Studio cache cleared · ${result.freed_mb} MB freed`, "ok");
        await this.loadAgentStatus();
      } catch (error) {
        this.cacheClearStatus = `Could not clear cache: ${error.message}`;
      } finally {
        this.cacheClearBusy = false;
      }
    },
  },
  async mounted() {
    this.setAppearance(this.appearance, false);
    window.addEventListener("keydown", this.onGlobalKeydown);
    window.addEventListener("satscene:menu-command", this.onNativeMenuCommand);
    await Promise.all([
      this.loadDashboard(), this.loadAgentStatus(), this.loadStudioStorage(),
      this.loadAgents(),
    ]);
    try {
      const data = await requestJson("/api/runs");
      this.runs = data.runs.filter(run => !run.error);
      this.detector = data.detector || { segment_available: false };
      this.autoRun = data.auto || null;
      this.selectedRun = data.auto?.name || "auto";
    } catch (error) {
      this.chatStatus = `Could not load trained models: ${error.message}`;
    }
  },
  beforeUnmount() {
    window.removeEventListener("keydown", this.onGlobalKeydown);
    window.removeEventListener("satscene:menu-command", this.onNativeMenuCommand);
  },
  updated() {
    this.scrollChatsToBottom();
  },
}).mount("#app");
