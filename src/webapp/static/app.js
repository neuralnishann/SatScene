/* SatScene Studio Vue application. */
const { createApp, nextTick } = Vue;

const CLASS_COLORS = [
  "#84bf46", "#9898a3", "#ffe28a", "#e74c3c", "#f0c46a", "#1b7a3e",
  "#aae268", "#42424a", "#3490eb", "#a88c66", "#c4c4eb", "#7a60b4",
  "#885846", "#58bef5",
];
const CLASS_NAMES = [
  "Agriculture", "Airport", "Beach", "City", "Desert", "Forest",
  "Grassland", "Highway", "Lake", "Mountain", "Parking", "Port",
  "Railway", "River",
];
const CHART_COLORS = ["#58bef5", "#7ee2b8", "#f0c46a", "#c4c4eb", "#e74c3c"];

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

createApp({
  data() {
    return {
      views: [
        { id: "dashboard", icon: "dashboard", label: "Mission control", short: "Overview" },
        { id: "lab", icon: "lab", label: "Model lab", short: "Lab" },
        { id: "analyze", icon: "analyze", label: "Analysis", short: "Analysis" },
        { id: "detect", icon: "detect", label: "Detection", short: "Detect" },
        { id: "chat", icon: "chat", label: "Agent chat", short: "Chat" },
        { id: "review", icon: "review", label: "Agent context", short: "Context" },
      ],
      view: "dashboard",
      analysisSubView: "live",
      analysisTabs: [
        { id: "live", icon: "analyze", label: "Live classify" },
        { id: "eval", icon: "lab", label: "Dataset eval" },
        { id: "geospatial", icon: "globe", label: "AOI map" },
        { id: "temporal", icon: "layers", label: "Date compare" },
      ],
      itemSource: "live",
      navigationOpen: true,
      paletteOpen: false,
      paletteQuery: "",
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
      chatChips: [
        { label: "AOI and CRS", q: "Give me a geospatial overview of this classification: location, CRS, extent, tile size, stride, class counts, and uncertainty." },
        { label: "Review uncertain tiles", q: "Which tile predictions should I verify first? Include top alternatives and coordinates in their CRS." },
        { label: "Explain class labels", q: "What do the scene class labels in this result mean? Distinguish label definitions from verified observations." },
        { label: "Counts vs land area", q: "Are these class shares land-area percentages? Explain tile overlap and what the classified map represents." },
        { label: "Confidence meaning", q: "Explain the confidence scores and identify the lowest-confidence examples." },
        { label: "Classify attached image", requiresImage: true, q: "Classify the attached image with the selected scene checkpoint. Report its predicted scene class, confidence score, and strongest alternatives, then compare the result with visible evidence." },
        { label: "Compare dates", q: "Explain what changed between the analyzed dates and what cannot be inferred from tile labels." },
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
      return this.chatStatus
        || "Local inference · follow-up visual observations can be inconsistent; verify them independently";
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
      if (value === "review") this.loadAgentContext();
      if (value === "lab") this.loadModelDiagnostics();
      if (value === "analyze") {
        nextTick(() => {
          if (this.itemSource === "eval" && this.evalSummary) this.renderEvalCharts();
          else if (this.liveItems.length) this.renderLiveCharts();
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
    colorFor(label, alpha = 1) {
      const color = CLASS_COLORS[Math.max(0, CLASS_NAMES.indexOf(label))] || "#4fd2ff";
      if (alpha >= 1) return color;
      const hex = color.slice(1);
      const channels = [0, 2, 4].map(index => parseInt(hex.slice(index, index + 2), 16));
      return `rgba(${channels.join(",")},${alpha})`;
    },
    goTo(viewId) {
      this.view = viewId;
      this.closePalette();
    },
    selectRunAndOpenLab(runName) {
      this.selectedRun = runName;
      this.view = "lab";
    },
    openPalette() {
      this.paletteOpen = true;
      this.paletteQuery = "";
      nextTick(() => this.$refs?.paletteInput?.focus());
    },
    closePalette() {
      this.paletteOpen = false;
      this.paletteQuery = "";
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
      if (event.key === "Escape" && this.paletteOpen) this.closePalette();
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
      Chart.defaults.color = "#93a7bb";
      Chart.defaults.font.family = "ui-monospace, SFMono-Regular, Menlo, monospace";
      Chart.defaults.font.size = 10;
      Chart.defaults.borderColor = "rgba(122,176,224,.09)";
      Chart.defaults.plugins.legend.labels.color = "#93a7bb";
      Chart.defaults.plugins.legend.labels.boxWidth = 9;
      Chart.defaults.plugins.legend.labels.boxHeight = 9;
      Chart.defaults.plugins.legend.labels.usePointStyle = true;
      Chart.defaults.plugins.tooltip.backgroundColor = "rgba(6,12,20,.95)";
      Chart.defaults.plugins.tooltip.borderColor = "rgba(79,210,255,.32)";
      Chart.defaults.plugins.tooltip.borderWidth = 1;
      Chart.defaults.plugins.tooltip.titleColor = "#e7eff8";
      Chart.defaults.plugins.tooltip.bodyColor = "#93a7bb";
      Chart.defaults.plugins.tooltip.padding = 10;
    },
    formatMetric(value) {
      const number = Number(value);
      return Number.isFinite(number) ? `${(number * 100).toFixed(1)}%` : "—";
    },
    confusionCellStyle(value) {
      const intensity = Math.max(0, Math.min(1, Number(value) || 0));
      return { backgroundColor: `rgba(79,210,255,${0.06 + intensity * 0.72})` };
    },
    tileColor(tile) {
      if (this.aoiMapMode === "class") {
        if (this.aoiClassFilter !== "all" && tile.predicted_class !== this.aoiClassFilter) {
          return "rgba(255, 255, 255, 0.05)";
        }
        return this.colorFor(tile.predicted_class);
      }
      const confidence = Math.max(0, Math.min(1, Number(tile.confidence) || 0));
      return `hsl(${Math.round(confidence * 120)} 72% 45%)`;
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
        if (mainLog) mainLog.scrollTop = mainLog.scrollHeight;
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
      const run = this.selectedRun;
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
        if (run !== this.selectedRun) return;
        this.modelDiagnostics = diagnostics;
        await nextTick();
        this.renderModelLabCharts();
      } catch (error) {
        if (run === this.selectedRun) {
          this.modelDiagnostics = null;
          this.modelDiagnosticsError = `Model diagnostics unavailable: ${error.message}`;
        }
      } finally {
        if (run === this.selectedRun) this.modelDiagnosticsBusy = false;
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
            grid: { color: "rgba(122,176,224,.08)" },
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
              line("Train loss", history.map(item => item.train_loss), "#4fd2ff", true),
              line("Validation loss", history.map(item => item.val_loss), "#ffb547", false),
            ],
          },
          options: {
            responsive: true, maintainAspectRatio: false,
            interaction: { intersect: false, mode: "index" },
            plugins: { legend: { position: "bottom" } },
            scales: {
              x: { grid: { display: false } },
              y: { beginAtZero: true, grid: { color: "rgba(122,176,224,.08)" } },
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
              line("Validation accuracy", history.map(item => Number(item.val_acc) / 100), "#6ff2c0", true),
              line("Validation macro-F1", history.map(item => item.val_macro_f1), "#b79cff", false),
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
              x: { beginAtZero: true, grid: { color: "rgba(122,176,224,.08)" }, ticks: { precision: 0 } },
              y: { grid: { display: false }, ticks: { color: "#cfe0f0" } },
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
                backgroundColor: "rgba(79,210,255,.55)", borderColor: "#4fd2ff", borderWidth: 1, borderRadius: 2,
              },
              {
                label: "accuracy", data: runs.map(run => run.accuracy),
                backgroundColor: "rgba(111,242,192,.5)", borderColor: "#6ff2c0", borderWidth: 1, borderRadius: 2,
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
                grid: { color: "rgba(122,176,224,.08)" },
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
            borderColor: "#070c14",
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
              labels: { color: "#93a7bb", boxWidth: 9, boxHeight: 9, padding: 10 },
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
            this.chatStatus = `Classification failed for ${file.name}: ${error.message}`;
          }
        }
      } finally {
        this.liveBusy = false;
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
              await nextTick();
              this.renderEvalCharts();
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
        context.fillStyle = "#07111b";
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
      const answer = {
        role: "assistant", text: "", trace: [],
        pending: true,
        streaming: false,
        elapsed: null,
        status: "",
      };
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
        "and uploaded files? Saved sessions, the database, and model runs remain, but " +
        "downloads and image links to deleted files will stop working.",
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
    window.addEventListener("keydown", this.onGlobalKeydown);
    this.applyChartTheme();
    await Promise.all([
      this.loadDashboard(), this.loadAgentStatus(), this.loadStudioStorage(),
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
  },
  updated() {
    this.scrollChatsToBottom();
  },
}).mount("#app");
