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
        { id: "dashboard", icon: "◈", label: "Dashboard" },
        { id: "lab", icon: "▥", label: "Model lab" },
        { id: "analyze", icon: "◉", label: "Analysis" },
        { id: "detect", icon: "◎", label: "Detection" },
        { id: "chat", icon: "✦", label: "Agent chat" },
        { id: "review", icon: "▤", label: "Agent context" },
      ],
      view: "dashboard",
      navigationOpen: true,
      selectedRun: "auto",
      runs: [],
      modelDiagnostics: null,
      modelDiagnosticsBusy: false,
      modelDiagnosticsError: "",
      agent: {
        loaded: false, multimodal: false, model: "", context: null, unread: false,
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
      aoiRaster: null,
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
<<<<<<< HEAD
        { label: "Describe image", q: "Describe the main scene and visible land-cover features in the attached image." },
        { label: "Explain prediction", q: "Explain the scene-classifier prediction for this image using visible evidence and the supplied model scores." },
        { label: "Review YOLO", q: "Compare the YOLO candidate regions and predicted labels with what is visibly present. Explain mismatches and uncertainty." },
        { label: "Land-use mix", q: "Describe the primary and secondary land-use or land-cover features visible in this image." },
        { label: "AOI overview", q: "Summarize the current AOI results, class mix, confidence and tiles that need review." },
        { label: "Model performance", q: "Explain the selected model's recorded per-class performance and its limitations." },
=======
        { label: "What area, CRS, and tile grid are in this result?", q: "Give me a geospatial overview of this classification: location, CRS, extent, tile size, stride, class counts, and uncertainty." },
        { label: "Which tiles should I review first?", q: "Which tile predictions should I verify first? Include top alternatives and coordinates in their CRS." },
        { label: "What do these scene classes mean?", q: "What do the scene class labels in this result mean? Distinguish label definitions from verified observations." },
        { label: "Are class counts the same as land area?", q: "Are these class shares land-area percentages? Explain tile overlap and what the classified map represents." },
        { label: "How should I read confidence scores?", q: "Explain the confidence scores and identify the lowest-confidence examples." },
        { label: "What class does the model assign to this image?", requiresImage: true, q: "Classify the attached image with the selected scene checkpoint. Report its predicted scene class, confidence score, and strongest alternatives, then compare the result with visible evidence." },
        { label: "What changed between these dates?", q: "Explain what changed between the analyzed dates and what cannot be inferred from tile labels." },
>>>>>>> 564c1c8 (PresentationUp)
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
    flags() {
      return this.liveItems.filter(item => item.low_confidence).length;
    },
    meanConf() {
      if (!this.liveItems.length) return "—";
      const mean = this.liveItems.reduce((sum, item) => sum + item.confidence, 0)
        / this.liveItems.length;
      return `${(mean * 100).toFixed(1)}%`;
    },
    contextRows() {
      return this.agent.contextRows || [];
    },
    agentContext() {
      return this.agent.context || null;
    },
    modelLabMetrics() {
      const validation = this.modelDiagnostics?.run?.validation || {};
      return [
        { label: "Validation macro-F1", value: this.formatMetric(validation.macro_f1) },
        { label: "Validation accuracy", value: this.formatMetric(validation.accuracy) },
        { label: "Balanced accuracy", value: this.formatMetric(validation.balanced_accuracy) },
        { label: "Weighted F1", value: this.formatMetric(validation.weighted_f1) },
      ];
    },
    detectionClassCounts() {
      return Object.entries(this.detectResult?.class_counts || {})
        .map(([name, count]) => ({ name, count }));
    },
    aoiGrid() {
      if (!this.aoiTiles.length) return null;
      return {
        width: Math.max(...this.aoiTiles.map(tile => tile.col + tile.width)),
        height: Math.max(...this.aoiTiles.map(tile => tile.row + tile.height)),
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
      if (this.aoiClassFilter === "all") return this.aoiTiles;
      return this.aoiTiles.filter(tile => tile.predicted_class === this.aoiClassFilter);
    },
  },
  watch: {
    view(value) {
      if (value === "dashboard") this.loadDashboard();
      if (value === "review") this.loadAgentContext();
      if (value === "lab") this.loadModelDiagnostics();
      if (value === "analyze") {
        nextTick(() => {
          if (this.liveItems.length) this.renderLiveCharts();
          if (this.evalSummary) this.renderEvalChart();
        });
      }
    },
    selectedRun() {
      if (this.view === "lab") this.loadModelDiagnostics();
    },
    "liveItems.length"(value) {
      if (value) nextTick(() => this.renderLiveCharts());
      else {
        this.charts.live?.destroy();
        this.charts.live = null;
        this.charts.eval?.destroy();
        this.charts.eval = null;
      }
    },
    evalSummary(value) {
      if (value) nextTick(() => this.renderEvalChart());
    },
  },
  methods: {
    colorFor(label, alpha = 1) {
      const color = CLASS_COLORS[Math.max(0, CLASS_NAMES.indexOf(label))] || "#58bef5";
      if (alpha >= 1) return color;
      const hex = color.slice(1);
      const channels = [0, 2, 4].map(index => parseInt(hex.slice(index, index + 2), 16));
      return `rgba(${channels.join(",")},${alpha})`;
    },
    formatMetric(value) {
      const number = Number(value);
      return Number.isFinite(number) ? `${(number * 100).toFixed(1)}%` : "—";
    },
    confusionCellStyle(value) {
      const intensity = Math.max(0, Math.min(1, Number(value) || 0));
      return { backgroundColor: `rgba(88,190,245,${0.06 + intensity * 0.72})` };
    },
    tileColor(tile) {
      if (this.aoiMapMode === "class") return this.colorFor(tile.predicted_class);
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
          { label: "Recorded runs", value: data.kpis.runs },
          { label: "Predictions", value: data.kpis.predictions },
          { label: "Agent sessions", value: data.kpis.sessions },
          { label: "Corrections", value: data.kpis.corrections },
        ];
        this.sessions = data.sessions;
        this.classCounts = data.class_counts;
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
        this.modelDiagnosticsError = "Select a specific recorded model run in the toolbar.";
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
      if (lossCanvas) {
        this.charts.labLoss?.destroy();
        this.charts.labLoss = new Chart(lossCanvas, {
          type: "line",
          data: {
            labels,
            datasets: [
              { label: "Train loss", data: history.map(item => item.train_loss), borderColor: CHART_COLORS[0], tension: .25 },
              { label: "Validation loss", data: history.map(item => item.val_loss), borderColor: CHART_COLORS[2], tension: .25 },
            ],
          },
          options: { responsive: true, interaction: { intersect: false, mode: "index" } },
        });
      }
      if (scoreCanvas) {
        this.charts.labScore?.destroy();
        this.charts.labScore = new Chart(scoreCanvas, {
          type: "line",
          data: {
            labels,
            datasets: [
              { label: "Validation accuracy", data: history.map(item => Number(item.val_acc) / 100), borderColor: CHART_COLORS[1], tension: .25 },
              { label: "Validation macro-F1", data: history.map(item => item.val_macro_f1), borderColor: CHART_COLORS[3], tension: .25 },
            ],
          },
          options: {
            responsive: true,
            interaction: { intersect: false, mode: "index" },
            scales: { y: { min: 0, max: 1 } },
          },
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
              backgroundColor: labels.map(label => this.colorFor(label)),
            }],
          },
          options: { plugins: { legend: { display: false } }, responsive: true },
        });
      }
      if (runsCanvas) {
        this.charts.runs?.destroy();
        this.charts.runs = new Chart(runsCanvas, {
          type: "bar",
          data: {
            labels: runs.map(run => run.name),
            datasets: [
              { label: "macro-F1", data: runs.map(run => run.macro_f1), backgroundColor: CHART_COLORS[0] },
              { label: "accuracy", data: runs.map(run => run.accuracy), backgroundColor: CHART_COLORS[1] },
            ],
          },
          options: { scales: { y: { min: 0, max: 1 } }, responsive: true },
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
      this.charts.live?.destroy();
      this.charts.live = new Chart(canvas, {
        type: "doughnut",
        data: {
          labels,
          datasets: [{
            data: labels.map(label => counts[label]),
            backgroundColor: labels.map(label => this.colorFor(label, 0.85)),
            borderWidth: 0,
          }],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          animation: false,
          resizeDelay: 100,
          cutout: "58%",
          plugins: { legend: { position: "right", labels: { color: "#8fa1b3", boxWidth: 10, font: { size: 10 } } } },
        },
      });
    },
    renderEvalChart() {
      if (typeof Chart === "undefined") return;
      const canvas = document.getElementById("chart-eval");
      if (!canvas) return;
      const perClass = this.evalSummary?.per_class || {};
      const entries = Object.entries(perClass)
        .filter(([, metrics]) => Number.isFinite(metrics.accuracy));
      const labels = entries.map(([label]) => label);
      if (!labels.length) return;
      this.charts.eval?.destroy();
      this.charts.eval = new Chart(canvas, {
        type: "bar",
        data: {
          labels,
          datasets: [{
            label: "Per-class accuracy",
            data: entries.map(([, metrics]) => metrics.accuracy),
            backgroundColor: labels.map(label => this.colorFor(label, 0.85)),
            borderWidth: 0,
          }],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          animation: false,
          resizeDelay: 100,
          plugins: { legend: { display: false } },
          scales: {
            x: {
              grid: { display: false },
              ticks: { color: "#8fa1b3", minRotation: 45, maxRotation: 60, autoSkip: false },
            },
            y: {
              min: 0,
              max: 1,
              ticks: { color: "#8fa1b3", callback: value => `${Math.round(value * 100)}%` },
            },
          },
        },
      });
    },
    async startNewAnalysis() {
      try {
        await requestJson("/api/agent/context", { method: "DELETE" });
        this.liveItems = [];
        this.evalSummary = null;
        this.evalAccuracy = null;
        this.aoiSummary = null;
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
        this.clearChat();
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
          for (const raw of events) {
            const event = readSseData(raw);
            if (!event) continue;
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
              this.evalAccuracy = `${(event.summary.accuracy * 100).toFixed(1)}%`;
              this.evalCsvUrl = event.csv_url;
              completed = true;
            }
          }
        }
        if (!completed) throw new Error("Evaluation stream ended before completion");
        await nextTick();
        this.renderLiveCharts();
        this.renderEvalChart();
        await this.loadAgentStatus();
      } catch (error) {
        this.chatStatus = `Evaluation failed: ${error.message}`;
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
    },
    clearAoiPlaceSelection() {
      this.aoiPlaces = [];
      this.aoiPlace = null;
      this.aoiPlaceStatus = "";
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
      this.aoiPlace = place;
      this.aoiStatus = "";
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
      } else if (this.aoiMode === "demo") {
        form.append("demo", "true");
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
        this.aoiBriefing = result.briefing || null;
        this.aoiTiles = result.tile_rows || [];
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
        await this.loadAgentStatus();
      } catch (error) {
        this.aoiStatus = `AOI analysis failed: ${error.message}`;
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
        this.aoiBriefing = null;
        this.aoiTiles = this.comparisonResult.tile_rows || [];
        this.selectedAoiTile = null;
        this.aoiMapMode = "class";
        this.aoiReviewStatus = "";
        this.aoiClassFilter = "all";
        this.aoiRun = this.comparisonResult.run;
        this.aoiPreview = "";
        this.aoiDownloads = null;
        this.aoiProvenance = null;
        this.aoiStatus = `After-date tile grid loaded: ${this.aoiSummary.tiles} tiles`;
        this.comparisonStatus = "Date comparison complete.";
        await this.loadAgentStatus();
      } catch (error) {
        this.comparisonResult = null;
        this.comparisonStatus = `Date comparison failed: ${error.message}`;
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
        await nextTick();
        this.renderDetectionOverlay();
      } catch (error) {
        this.detectStatus = `Detection failed: ${error.message}`;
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
      const regions = (this.detectResult.detections || []).slice(0, 10).map((detection, index) => {
        const score = Number.isFinite(Number(detection.confidence))
          ? `${(Number(detection.confidence) * 100).toFixed(1)}%` : "not supplied";
        const box = detection.box
          ? `; pixel box x=${detection.box.x}, y=${detection.box.y}, w=${detection.box.w}, h=${detection.box.h}`
          : "";
        return `${index + 1}. ${detection.class} (${score})${box}`;
      }).join("\n");
      const prompt = [
        "Analyze the attached satellite image and review the detector output.",
        `Detector model: ${this.detectResult.model || "not supplied"}.`,
        `Candidate regions: ${this.detectResult.count}; class counts: ${counts}.`,
        regions ? `Highest-confidence candidate regions:\n${regions}` : "No candidate regions were returned.",
        "The detector outputs are model-proposed regions and predicted dataset labels, not a verified inventory of physical objects.",
        "Compare the candidate regions with visible image evidence. Do not invent objects, segmentation masks, or measurements. Explain uncertainty and any mismatch.",
      ].join("\n");
      this.view = "chat";
      this.send(
        prompt, null, this.detectResult.image_ref, "main",
        "Detection result", this.detectResult.image_url,
      );
    },
    askAboutItem(item) {
      this.view = "chat";
      const name = item.image || item.predicted_class || "this image";
      const confidence = Number.isFinite(Number(item.confidence))
        ? `${(Number(item.confidence) * 100).toFixed(1)}%` : "not supplied";
      const topK = Array.isArray(item.top_k) ? item.top_k.slice(0, 3).map(([label, score]) =>
        `${label}: ${(Number(score) * 100).toFixed(1)}%`).join(", ") : "not supplied";
      const question = [
        "Inspect the attached satellite image and assess the scene-classification result.",
        `Predicted class: ${item.predicted_class || "not supplied"}.`,
        `Classifier: ${item.model_name || item.model || "not supplied"}.`,
        `Top calibrated class scores: ${topK}.`,
        `Predicted-class confidence: ${confidence}; low-confidence review flag: ${item.low_confidence ? "yes" : "no"}.`,
        "Explain which visible features support or contradict the prediction. Treat all scores as model outputs, not ground truth.",
      ].join("\n");
      this.send(question, null, item.image_ref || "", "main", name, item.url || "");
    },
    async send(text, imageFile = null, imageRef = "", target = "main",
                imageLabel = "", imageUrl = "", imageSessionId = null) {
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
      if (requestedSessionId != null) form.append("session_id", String(requestedSessionId));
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
        this.liveItems = [];
        this.evalSummary = null;
        this.evalAccuracy = null;
        this.evalCsvUrl = "";
        this.evalDone = 0;
        this.evalTotal = 0;
        this.agent.context = null;
        this.agent.contextRows = [];
        this.aoiSummary = null;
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
        await this.loadAgentStatus();
      } catch (error) {
        this.cacheClearStatus = `Could not clear cache: ${error.message}`;
      } finally {
        this.cacheClearBusy = false;
      }
    },
  },
  async mounted() {
    await Promise.all([
      this.loadDashboard(), this.loadAgentStatus(), this.loadStudioStorage(),
    ]);
    try {
      const data = await requestJson("/api/runs");
      this.runs = data.runs.filter(run => !run.error);
      this.detector = data.detector || { segment_available: false };
      this.selectedRun = data.auto?.name || "auto";
    } catch (error) {
      this.chatStatus = `Could not load trained models: ${error.message}`;
    }
  },
  updated() {
    this.scrollChatsToBottom();
  },
}).mount("#app");
