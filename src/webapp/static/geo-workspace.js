/* SatScene Studio · map workspace (Map area, Date compare, Geodata).
 *
 * A Vue options mixin merged into the Studio app. One Leaflet map is shared
 * by the three map tabs; the Leaflet objects live in GEO (outside Vue's
 * reactivity) so the map is never proxied.
 */
(function () {
  const GEO = {
    map: null, layers: {}, base: {}, draw: null, wayback: null,
    projectMap: null, projectBase: {}, projectLayers: {},
    catalogMap: null, catalogBase: {}, catalogFootprints: null, catalogPreview: null,
    initialZoom: new WeakMap(),
  };
  window.SatSceneMaps = {
    zoom(delta) {
      const maps = [
        [GEO.map, "geo-map"],
        [GEO.projectMap, "project-map"],
        [GEO.catalogMap, "catalog-map"],
      ];
      const active = maps.find(([map, id]) => {
        const element = document.getElementById(id);
        return map && element && element.getClientRects().length > 0;
      })?.[0];
      if (!active) return false;
      if (delta === 0) {
        active.setZoom(GEO.initialZoom.get(active) ?? active.getMinZoom());
      } else {
        active.setZoom(Math.max(
          active.getMinZoom(),
          Math.min(active.getMaxZoom(), active.getZoom() + Math.sign(delta)),
        ));
      }
      return true;
    },
  };
  const MAP_TABS = ["area", "compare", "geodata"];
  const LEVEL_ORDER = ["critical", "high", "medium", "info"];
  const OBJECT_GROUP_COLORS = {
    Vehicles: "#f5a623", Aircraft: "#38b6f0", Maritime: "#4d8ef7",
    Infrastructure: "#e5534b", "Sports & leisure": "#3fbf86",
  };
  const OBJECT_GROUP_OF = {
    "small vehicle": "Vehicles", "large vehicle": "Vehicles", plane: "Aircraft",
    helicopter: "Aircraft", ship: "Maritime", harbor: "Maritime",
    "storage tank": "Infrastructure", bridge: "Infrastructure", roundabout: "Infrastructure",
  };
  const CHANGE_TYPE_COLORS = {
    vegetation_loss: "#e5534b", vegetation_gain: "#3fbf86",
    "brightening (construction / bare soil)": "#f5a623",
    "darkening (water / shadow / new roofs)": "#4d8ef7", other: "#c069ff",
  };
  const REGION_TYPES = [
    { id: "vegetation_loss", label: "Vegetation loss", color: "#e5534b" },
    { id: "vegetation_gain", label: "Vegetation gain", color: "#3fbf86" },
    { id: "brightening", label: "New bright surface", color: "#f5a623" },
    { id: "darkening", label: "Darkening", color: "#4d8ef7" },
    { id: "other", label: "Other change", color: "#c069ff" },
    { id: "water_gain", label: "Now water", color: "#1f8fd6" },
    { id: "water_loss", label: "No longer water", color: "#b07a3f" },
    { id: "shadow", label: "Shadow shift", color: "#7d8796" },
    { id: "water_surface", label: "Water surface", color: "#38b6f0" },
  ];
  const GROUP_COLORS = {
    "Built-up": "#e5534b", Vegetation: "#3fbf86", "Water & coast": "#38b6f0",
    "Bare & relief": "#dd9a52",
  };

  async function fetchJson(path, options = {}) {
    const response = await fetch(path, options);
    if (!response.ok) {
      const body = await response.text();
      let detail = body;
      try { detail = JSON.parse(body).detail || body; } catch { /* keep text */ }
      if (response.status === 404 && detail === "Not Found") {
        // FastAPI's reply for an unknown route: the page is newer than the
        // running server process, which was started before this feature existed
        detail = "this Studio server was started before this feature was added. "
          + "Restart the Studio server, then reload the page.";
      }
      throw new Error(String(detail).slice(0, 400));
    }
    return response.json();
  }

  function geodesicKm(lat1, lon1, lat2, lon2) {
    const rad = Math.PI / 180;
    const dLat = (lat2 - lat1) * rad;
    const dLon = (lon2 - lon1) * rad;
    const a = Math.sin(dLat / 2) ** 2
      + Math.cos(lat1 * rad) * Math.cos(lat2 * rad) * Math.sin(dLon / 2) ** 2;
    return 6371.0088 * 2 * Math.atan2(Math.sqrt(a), Math.sqrt(1 - a));
  }

  function bboxMeasures(b) {
    const mid = (b.s + b.n) / 2;
    const width = geodesicKm(mid, b.w, mid, b.e);
    const height = geodesicKm(b.s, b.w, b.n, b.w);
    return { width_km: width, height_km: height, area_km2: width * height };
  }

  function latLngBounds(bbox) {
    return [[bbox[1], bbox[0]], [bbox[3], bbox[2]]];
  }

  function escape(value) {
    return String(value ?? "").replace(/[&<>"']/g, ch => ({
      "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
    }[ch]));
  }

  window.SatSceneGeo = {
    data() {
      return {
        mapReady: false,
        mapError: "",
        mapDrawing: false,
        mapBbox: null,
        mapBasemap: "imagery",
        mapLabels: true,
        mapSearchQuery: "",
        mapSearchResults: [],
        mapSearchBusy: false,
        mapSearchStatus: "",
        areaBusy: false,
        areaStatus: "",
        areaResult: null,
        areaAnalysisProfile: "general",
        areaReviewTile: null,
        areaReviewClass: "",
        areaReviewNote: "",
        areaReviewStatus: "",
        areaReviewBusy: false,
        areaCountObjects: false,
        areaTileSize: 224,
        areaShowTiles: true,
        areaShowObjects: true,
        areaTileOpacity: 0.4,
        waybackReleases: [],
        waybackStatus: "",
        waybackBusy: false,
        compareBefore: "",
        compareAfter: "latest",
        compareBusy: false,
        compareStatus: "",
        compareResult: null,
        compareView: "change",
        compareCountObjects: false,
        compareMinChangePercent: 5,
        changeOpacity: 0.85,
        compareShowRegions: true,
        compareShowPixels: true,
        compareShowTiles: false,
        compareCityTilesOnly: false,
        compareRegionType: "all",
        compareSelectedRegion: null,
        compareSwipe: 50,
        projects: [],
        activeProject: null,
        selectedProjectId: "",
        projectName: "",
        projectDescription: "",
        projectNameDraft: "",
        projectDescriptionDraft: "",
        projectBusy: false,
        projectLoading: false,
        projectLayerDrag: false,
        projectStatus: "",
        projectMapBasemap: "imagery",
        projectLayerData: {},
        catalogCollection: "sentinel-2-c1-l2a",
        catalogStartDate: new Date(Date.now() - 30 * 24 * 60 * 60 * 1000).toISOString().slice(0, 10),
        catalogEndDate: new Date().toISOString().slice(0, 10),
        catalogMaxCloud: 30,
        catalogLimit: 15,
        catalogBusy: false,
        catalogStatus: "",
        catalogResults: [],
        catalogMatched: 0,
        catalogSelectedId: "",
        catalogCompareIds: [],
        catalogBasemap: "imagery",
        geodataBusy: false,
        geodataStatus: "",
        geodataResult: null,
        geodataDrag: false,
        geodataSearch: "",
        geodataGeometryFilter: "",
        geodataFeaturePage: 0,
        geodataFeaturePageSize: 25,
        geodataFeatures: [],
        geodataFeatureTotal: 0,
        geodataFeaturesBusy: false,
        geodataFeaturesStatus: "",
        geodataIndexBusy: false,
        geodataIndex: null,
        geodataIndexPreset: "ndvi",
        geodataBandA: null,
        geodataBandB: null,
        geodataShowIndex: true,
        geodataClassified: null,
        geodataClassifyBusy: false,
      };
    },
    computed: {
      mapTabActive() {
        return this.view === "analyze" && MAP_TABS.includes(this.analysisSubView);
      },
      mapBboxMeasures() {
        return this.mapBbox ? bboxMeasures(this.mapBbox) : null;
      },
      mapBboxLabel() {
        const b = this.mapBbox;
        if (!b) return "";
        return `W ${b.w.toFixed(5)} · S ${b.s.toFixed(5)} · E ${b.e.toFixed(5)} · N ${b.n.toFixed(5)}`;
      },
      mapBboxTooLarge() {
        return Boolean(this.mapBboxMeasures && this.mapBboxMeasures.area_km2 > 2500);
      },
      mapObjectHint() {
        const m = this.mapBboxMeasures;
        if (!m) return "";
        if (m.area_km2 <= 4) return "Small area: objects are counted at full resolution.";
        if (m.area_km2 <= 25) return "Objects are counted at reduced resolution; vehicles may be missed.";
        return "Large area: object counts are unreliable — draw under ~4 km² to count vehicles.";
      },
      areaFlags() {
        return this.areaResult?.area?.flags || [];
      },
      areaGroupRows() {
        const groups = this.areaResult?.area?.profile?.group_shares || {};
        return Object.entries(groups).map(([name, share]) => ({
          name, share, color: GROUP_COLORS[name] || "#8c96a8",
        }));
      },
      areaClassRows() {
        const shares = this.areaResult?.area?.profile?.class_shares || {};
        return Object.entries(shares).slice(0, 8).map(([name, share]) => ({ name, share }));
      },
      areaInsightMetricRows() {
        const metrics = this.areaResult?.area?.profile_analysis?.metrics || {};
        return Object.entries(metrics)
          .filter(([name, value]) => name.endsWith("_share") && value > 0)
          .slice(-8)
          .map(([name, value]) => ({ name: name.replace(/_/g, " "), value }));
      },
      areaObjectRows() {
        const objects = this.areaResult?.area?.objects;
        if (!objects || !objects.class_counts) return [];
        const density = objects.density_per_km2 || {};
        return Object.entries(objects.class_counts).map(([name, count]) => ({
          name, count, density: density[name],
          color: OBJECT_GROUP_COLORS[OBJECT_GROUP_OF[name]] || "#3fbf86",
        }));
      },
      areaReviewClassOptions() {
        return this.areaResult?.summary?.class_names || [];
      },
      compareTypeRows() {
        const pixel = this.compareResult?.pixel_change;
        if (!pixel) return [];
        const km2 = pixel.types_km2 || {};
        return Object.entries(pixel.types || {}).map(([name, share]) => ({
          name, share, km2: km2[name], color: CHANGE_TYPE_COLORS[name] || "#8c96a8",
          label: name.replace("_", " "),
        }));
      },
      compareUrbanCandidateRegions() {
        return (this.compareResult?.pixel_change?.regions || [])
          .filter(region => region.likely_real !== false
            && ["brightening", "vegetation_loss"].includes(region.type))
          .slice(0, 6);
      },
      compareObjectChange() {
        return (this.compareResult?.object_changes || []).reduce((sum, row) => sum + row.change, 0);
      },
      compareFlags() {
        return this.compareResult?.flags || [];
      },
      compareAllRegions() {
        return this.compareResult?.pixel_change?.regions || [];
      },
      compareRegions() {
        const type = this.compareRegionType;
        return this.compareAllRegions.filter(region => type === "all" || region.type === type);
      },
      compareRegionTypes() {
        // filter chips: only the change types that actually occur
        const regions = this.compareAllRegions;
        return REGION_TYPES.map(type => ({
          ...type,
          count: regions.filter(region => region.type === type.id).length,
          area: regions.filter(region => region.type === type.id)
            .reduce((sum, region) => sum + region.area_m2, 0),
        })).filter(type => type.count);
      },
      compareRealRegionCount() {
        return this.compareAllRegions.filter(region => region.likely_real !== false).length;
      },
      compareRegionStats() {
        return this.compareResult?.pixel_change?.region_stats || {};
      },
      geodataFieldRows() {
        const fields = this.geodataResult?.summary?.fields || {};
        return Object.entries(fields).slice(0, 30).map(([name, profile]) => ({ name, ...profile }));
      },
      geodataTableFields() {
        return this.geodataFieldRows.slice(0, 4).map(field => field.name);
      },
      geodataGeometryTypes() {
        return Object.keys(this.geodataResult?.summary?.geometry_types || {});
      },
      geodataFeaturePageCount() {
        return Math.max(1, Math.ceil(this.geodataFeatureTotal / this.geodataFeaturePageSize));
      },
      geodataFirstFeature() {
        return this.geodataFeatureTotal
          ? this.geodataFeaturePage * this.geodataFeaturePageSize + 1 : 0;
      },
      geodataLastFeature() {
        return Math.min(
          (this.geodataFeaturePage + 1) * this.geodataFeaturePageSize,
          this.geodataFeatureTotal,
        );
      },
      geodataBandOptions() {
        const count = this.geodataResult?.summary?.band_count || 0;
        return Array.from({ length: count }, (_, i) => i + 1);
      },
      catalogComparisonItems() {
        return this.catalogCompareIds
          .map(id => this.catalogResults.find(item => item.id === id))
          .filter(Boolean);
      },
    },
    watch: {
      mapTabActive(active) {
        if (active) this.$nextTick(() => this.ensureMap());
      },
      analysisSubView(value) {
        if (!MAP_TABS.includes(value)) return;
        this.$nextTick(() => {
          this.ensureMap();
          this.refreshMapOverlays();
          if (value === "compare" && !this.waybackReleases.length) this.loadWaybackReleases();
        });
      },
      mapBasemap() { this.applyBasemap(); },
      projectMapBasemap() { this.applyProjectBasemap(); },
      catalogBasemap() { this.applyCatalogBasemap(); },
      mapLabels() { this.applyBasemap(); },
      areaShowTiles() { this.refreshMapOverlays(); },
      areaShowObjects() { this.refreshMapOverlays(); },
      areaTileOpacity() { this.refreshMapOverlays(); },
      compareView() { this.refreshMapOverlays(); },
      compareShowRegions() { this.refreshMapOverlays(); },
      compareShowPixels() { this.refreshMapOverlays(); },
      compareShowTiles() { this.refreshMapOverlays(); },
      compareCityTilesOnly() { this.refreshMapOverlays(); },
      compareRegionType() { this.refreshMapOverlays(); },
      compareSwipe() { this.updateSwipeClip(); },
      changeOpacity(value) {
        if (GEO.layers.change) GEO.layers.change.setOpacity(value);
      },
      compareBefore() { if (!this.compareResult) this.refreshMapOverlays(); },
      compareAfter() { if (!this.compareResult) this.refreshMapOverlays(); },
      geodataShowIndex() { this.refreshMapOverlays(); },
      appearance() { this.refreshMapOverlays(); },
    },
    methods: {
      // ------------------------------------------------------------ map setup
      ensureMap() {
        if (typeof L === "undefined") {
          this.mapError = "The map library did not load.";
          return;
        }
        const element = document.getElementById("geo-map");
        if (!element) return;
        if (GEO.map && GEO.map.getContainer() !== element) {
          GEO.map.remove();
          GEO.map = null;
          GEO.layers = {};
        }
        if (GEO.map) {
          GEO.map.invalidateSize();
          return;
        }
        const map = L.map(element, {
          preferCanvas: true, zoomControl: true, worldCopyJump: true,
          minZoom: 2, maxZoom: 19,
        }).setView([55.7558, 37.6173], 11);
        GEO.initialZoom.set(map, map.getZoom());
        GEO.base = {
          imagery: L.tileLayer(
            "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
            { maxZoom: 19, attribution: "Imagery © Esri, Maxar, Earthstar Geographics" }),
          streets: L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png",
            { maxZoom: 19, attribution: "© OpenStreetMap contributors" }),
          labels: L.tileLayer(
            "https://server.arcgisonline.com/ArcGIS/rest/services/Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}",
            { maxZoom: 19, pane: "overlayPane", opacity: 0.9 }),
        };
        L.control.scale({ imperial: false }).addTo(map);
        map.on("mousedown", event => this.onMapPointerDown(event));
        map.on("mousemove", event => this.onMapPointerMove(event));
        map.on("mouseup", event => this.onMapPointerUp(event));
        GEO.map = map;
        this.mapReady = true;
        this.applyBasemap();
        this.refreshMapOverlays();
        setTimeout(() => map.invalidateSize(), 120);
      },
      ensureProjectMap() {
        if (typeof L === "undefined") {
          this.projectStatus = "The map library did not load.";
          return;
        }
        const element = document.getElementById("project-map");
        if (!element) return;
        if (GEO.projectMap && GEO.projectMap.getContainer() !== element) {
          GEO.projectMap.remove();
          GEO.projectMap = null;
          GEO.projectLayers = {};
        }
        if (GEO.projectMap) {
          GEO.projectMap.invalidateSize();
          return;
        }
        const saved = this.activeProject?.map_state || {};
        const center = saved.center || [55.7558, 37.6173];
        const zoom = Number(saved.zoom) || 11;
        const map = L.map(element, {
          preferCanvas: true, zoomControl: true, worldCopyJump: true,
          minZoom: 2, maxZoom: 19,
        }).setView(center, zoom);
        GEO.initialZoom.set(map, map.getZoom());
        GEO.projectBase = {
          imagery: L.tileLayer(
            "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
            { maxZoom: 19, attribution: "Imagery © Esri, Maxar, Earthstar Geographics" }),
          streets: L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png",
            { maxZoom: 19, attribution: "© OpenStreetMap contributors" }),
        };
        L.control.scale({ imperial: false }).addTo(map);
        GEO.projectMap = map;
        this.applyProjectBasemap();
        this.drawProjectLayers();
        setTimeout(() => map.invalidateSize(), 120);
      },
      ensureCatalogMap() {
        if (typeof L === "undefined") {
          this.catalogStatus = "The map library did not load.";
          return;
        }
        const element = document.getElementById("catalog-map");
        if (!element) return;
        if (GEO.catalogMap && GEO.catalogMap.getContainer() !== element) {
          GEO.catalogMap.remove();
          GEO.catalogMap = null;
          GEO.catalogFootprints = null;
          GEO.catalogPreview = null;
        }
        if (GEO.catalogMap) {
          GEO.catalogMap.invalidateSize();
          return;
        }
        let center = this.activeProject?.map_state?.center;
        let zoom = Number(this.activeProject?.map_state?.zoom) || 5;
        if (!center && GEO.projectMap) {
          const point = GEO.projectMap.getCenter();
          center = [point.lat, point.lng];
          zoom = GEO.projectMap.getZoom();
        } else if (!center && GEO.map) {
          const point = GEO.map.getCenter();
          center = [point.lat, point.lng];
          zoom = GEO.map.getZoom();
        }
        const map = L.map(element, {
          preferCanvas: true, zoomControl: true, worldCopyJump: true,
          minZoom: 2, maxZoom: 19,
        }).setView(center || [55.7558, 37.6173], Math.min(zoom, 10));
        GEO.initialZoom.set(map, map.getZoom());
        GEO.catalogBase = {
          imagery: L.tileLayer(
            "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
            { maxZoom: 19, attribution: "Imagery © Esri, Maxar, Earthstar Geographics" }),
          streets: L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png",
            { maxZoom: 19, attribution: "© OpenStreetMap contributors" }),
        };
        L.control.scale({ imperial: false }).addTo(map);
        GEO.catalogMap = map;
        this.applyCatalogBasemap();
        this.drawCatalogFootprints();
        setTimeout(() => map.invalidateSize(), 120);
      },
      applyCatalogBasemap() {
        if (!GEO.catalogMap) return;
        for (const layer of Object.values(GEO.catalogBase)) GEO.catalogMap.removeLayer(layer);
        GEO.catalogBase[this.catalogBasemap === "streets" ? "streets" : "imagery"].addTo(GEO.catalogMap);
      },
      drawCatalogFootprints() {
        if (!GEO.catalogMap) return;
        if (GEO.catalogFootprints) GEO.catalogMap.removeLayer(GEO.catalogFootprints);
        if (GEO.catalogPreview) GEO.catalogMap.removeLayer(GEO.catalogPreview);
        GEO.catalogFootprints = L.layerGroup();
        const colors = ["#4d8ef7", "#3fbf86", "#e5a640", "#a48bfa", "#f06a6a"];
        for (const [index, item] of this.catalogResults.entries()) {
          const selected = item.id === this.catalogSelectedId;
          L.rectangle(latLngBounds(item.bbox), {
            color: selected ? "#ffffff" : colors[index % colors.length],
            weight: selected ? 3 : 1.5,
            fillOpacity: selected ? 0.08 : 0.025,
          }).on("click", () => this.previewCatalogScene(item))
            .bindTooltip(item.id, { sticky: true })
            .addTo(GEO.catalogFootprints);
        }
        GEO.catalogFootprints.addTo(GEO.catalogMap);
        const selected = this.catalogResults.find(item => item.id === this.catalogSelectedId);
        if (selected?.thumbnail_url) {
          GEO.catalogPreview = L.imageOverlay(
            selected.thumbnail_url, latLngBounds(selected.bbox), { opacity: 0.72, zIndex: 450 });
          GEO.catalogPreview.addTo(GEO.catalogMap);
        }
      },
      initializeCatalog() {
        this.catalogStatus = "";
        this.$nextTick(() => this.ensureCatalogMap());
      },
      async searchSatelliteCatalog() {
        if (this.catalogBusy) return;
        this.ensureCatalogMap();
        if (!GEO.catalogMap) return;
        const bounds = GEO.catalogMap.getBounds();
        const bbox = [
          Math.max(-180, bounds.getWest()), Math.max(-90, bounds.getSouth()),
          Math.min(180, bounds.getEast()), Math.min(90, bounds.getNorth()),
        ];
        this.catalogBusy = true;
        this.catalogStatus = "Searching Earth Search…";
        this.catalogResults = [];
        this.catalogCompareIds = [];
        this.catalogSelectedId = "";
        this.drawCatalogFootprints();
        try {
          const result = await fetchJson("/api/catalog/search", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              bbox, collection: this.catalogCollection,
              start_date: this.catalogStartDate, end_date: this.catalogEndDate,
              max_cloud: Number(this.catalogMaxCloud), limit: Number(this.catalogLimit),
            }),
          });
          this.catalogResults = result.items || [];
          this.catalogMatched = result.matched ?? this.catalogResults.length;
          await this.$nextTick();
          this.drawCatalogFootprints();
          this.catalogStatus = this.catalogResults.length
            ? `Showing ${this.catalogResults.length} of ${this.catalogMatched ?? this.catalogResults.length} matching scenes.`
            : "No scenes matched this extent and date range. Try a wider map view or different filters.";
        } catch (error) {
          this.catalogStatus = `Catalog search failed: ${error.message}`;
        } finally {
          this.catalogBusy = false;
        }
      },
      previewCatalogScene(item) {
        this.catalogSelectedId = item.id;
        this.drawCatalogFootprints();
        if (GEO.catalogMap && item.bbox) {
          GEO.catalogMap.fitBounds(latLngBounds(item.bbox), { maxZoom: 11, padding: [20, 20] });
        }
      },
      toggleCatalogCompare(item) {
        if (this.catalogCompareIds.includes(item.id)) {
          this.catalogCompareIds = this.catalogCompareIds.filter(id => id !== item.id);
        } else if (this.catalogCompareIds.length < 2) {
          this.catalogCompareIds = [...this.catalogCompareIds, item.id];
        } else {
          this.catalogStatus = "Choose at most two scenes for a side-by-side preview.";
        }
      },
      formatCatalogDate(value, includeTime = true) {
        if (!value) return "Date unknown";
        const parsed = new Date(value);
        if (Number.isNaN(parsed.getTime())) return "Date unknown";
        return parsed.toLocaleString(undefined, includeTime
          ? { dateStyle: "medium", timeStyle: "short" }
          : { dateStyle: "medium" });
      },
      applyProjectBasemap() {
        if (!GEO.projectMap) return;
        for (const layer of Object.values(GEO.projectBase)) GEO.projectMap.removeLayer(layer);
        GEO.projectBase[this.projectMapBasemap === "streets" ? "streets" : "imagery"].addTo(GEO.projectMap);
      },
      drawProjectLayers() {
        if (!GEO.projectMap) return;
        for (const overlay of Object.values(GEO.projectLayers)) GEO.projectMap.removeLayer(overlay);
        GEO.projectLayers = {};
        const colors = ["#4d8ef7", "#3fbf86", "#e5a640", "#a48bfa", "#f06a6a"];
        for (const layer of [...(this.activeProject?.layers || [])]
          .sort((a, b) => b.position - a.position)) {
          if (!layer.visible) continue;
          const data = this.projectLayerData[layer.id];
          if (!data) continue;
          const color = colors[layer.position % colors.length];
          if (data.kind === "vector" && data.geojson) {
            GEO.projectLayers[layer.id] = L.geoJSON(data.geojson, {
              style: () => ({
                color, weight: 2, opacity: layer.opacity,
                fillColor: color, fillOpacity: 0.18 * layer.opacity,
              }),
              pointToLayer: (_feature, latlng) => L.circleMarker(latlng, {
                radius: 5, color: "#fff", weight: 1.2,
                fillColor: color, fillOpacity: layer.opacity,
              }),
            }).addTo(GEO.projectMap);
          } else if (data.kind === "raster" && data.overlay) {
            GEO.projectLayers[layer.id] = L.imageOverlay(
              data.overlay.url, latLngBounds(data.overlay.bounds),
              { opacity: layer.opacity },
            ).addTo(GEO.projectMap);
          }
        }
      },
      applyBasemap() {
        const map = GEO.map;
        if (!map) return;
        for (const layer of Object.values(GEO.base)) map.removeLayer(layer);
        if (GEO.wayback) {
          GEO.wayback.addTo(map);
        } else {
          GEO.base[this.mapBasemap === "streets" ? "streets" : "imagery"].addTo(map);
        }
        if (this.mapLabels && this.mapBasemap !== "streets") GEO.base.labels.addTo(map);
      },
      setWaybackBasemap(release) {
        const map = GEO.map;
        if (!map) return;
        if (GEO.wayback) map.removeLayer(GEO.wayback);
        GEO.wayback = release && release.tile_url
          ? L.tileLayer(release.tile_url, {
            maxZoom: 19, attribution: `Esri World Imagery Wayback ${release.date}`,
          })
          : null;
        this.applyBasemap();
      },
      clearLayer(name) {
        if (GEO.layers[name] && GEO.map) GEO.map.removeLayer(GEO.layers[name]);
        delete GEO.layers[name];
      },
      // ------------------------------------------------------------ drawing
      startDrawArea() {
        if (!GEO.map) return;
        this.mapDrawing = true;
        GEO.map.dragging.disable();
        GEO.map.getContainer().classList.add("is-drawing");
      },
      cancelDrawArea() {
        this.mapDrawing = false;
        GEO.draw = null;
        if (GEO.map) {
          GEO.map.dragging.enable();
          GEO.map.getContainer().classList.remove("is-drawing");
        }
      },
      onMapPointerDown(event) {
        if (!this.mapDrawing) return;
        GEO.draw = event.latlng;
        this.clearLayer("selection");
        GEO.layers.selection = L.rectangle([event.latlng, event.latlng], this.selectionStyle())
          .addTo(GEO.map);
      },
      onMapPointerMove(event) {
        if (!this.mapDrawing || !GEO.draw || !GEO.layers.selection) return;
        GEO.layers.selection.setBounds([GEO.draw, event.latlng]);
      },
      onMapPointerUp(event) {
        if (!this.mapDrawing || !GEO.draw) return;
        const start = GEO.draw;
        this.cancelDrawArea();
        const bounds = L.latLngBounds(start, event.latlng);
        if (Math.abs(bounds.getEast() - bounds.getWest()) < 1e-5) return;
        this.setMapBbox({
          w: bounds.getWest(), s: bounds.getSouth(), e: bounds.getEast(), n: bounds.getNorth(),
        }, false);
      },
      selectionStyle() {
        return { color: "#4d8ef7", weight: 2, dashArray: "6 4", fillOpacity: 0.06, interactive: false };
      },
      setMapBbox(bbox, fit = true) {
        const clean = {
          w: Math.max(-180, Math.min(bbox.w, bbox.e)), e: Math.min(180, Math.max(bbox.w, bbox.e)),
          s: Math.max(-85, Math.min(bbox.s, bbox.n)), n: Math.min(85, Math.max(bbox.s, bbox.n)),
        };
        this.mapBbox = clean;
        if (!GEO.map) return;
        this.clearLayer("selection");
        GEO.layers.selection = L.rectangle(
          [[clean.s, clean.w], [clean.n, clean.e]], this.selectionStyle()).addTo(GEO.map);
        if (fit) GEO.map.fitBounds(GEO.layers.selection.getBounds(), { padding: [30, 30] });
      },
      useMapView() {
        if (!GEO.map) return;
        const b = GEO.map.getBounds().pad(-0.08);
        this.setMapBbox({ w: b.getWest(), s: b.getSouth(), e: b.getEast(), n: b.getNorth() }, false);
      },
      clearMapSelection() {
        this.mapBbox = null;
        this.clearLayer("selection");
      },
      async searchMapPlace() {
        const query = this.mapSearchQuery.trim();
        if (!query) return;
        this.mapSearchBusy = true;
        this.mapSearchStatus = "";
        this.mapSearchResults = [];
        try {
          const result = await fetchJson("/api/geocode_place", {
            method: "POST", headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ query }),
          });
          this.mapSearchResults = result.results || [];
          if (!this.mapSearchResults.length) this.mapSearchStatus = "No matching places.";
          else if (this.mapSearchResults.length === 1) this.flyToPlace(this.mapSearchResults[0]);
        } catch (error) {
          this.mapSearchStatus = error.message;
        } finally {
          this.mapSearchBusy = false;
        }
      },
      flyToPlace(place) {
        this.mapSearchResults = [];
        if (!GEO.map) return;
        GEO.map.flyTo([place.latitude, place.longitude], 15, { duration: 0.8 });
      },
      fitResultBounds(bbox) {
        if (GEO.map && bbox) GEO.map.fitBounds(latLngBounds(bbox), { padding: [24, 24] });
      },
      focusMapPoint(lat, lon) {
        if (!GEO.map || lat == null || lon == null) return;
        GEO.map.flyTo([lat, lon], Math.max(GEO.map.getZoom(), 16), { duration: 0.6 });
        this.clearLayer("focus");
        GEO.layers.focus = L.circleMarker([lat, lon], {
          radius: 14, color: "#f5a623", weight: 3, fillOpacity: 0.1, className: "map-pulse",
        }).addTo(GEO.map);
      },
      showFlagOnMap(flag) {
        const spot = (flag.tiles || [])[0];
        if (spot) this.focusMapPoint(spot.lat, spot.lon);
      },
      // ------------------------------------------------------------ overlays
      refreshMapOverlays() {
        if (!GEO.map) return;
        for (const name of ["tiles", "objects", "before", "after", "change", "changedTiles",
          "regions", "vector", "raster", "index", "result"]) this.clearLayer(name);
        this.detachSwipe();
        const tab = this.analysisSubView;
        if (tab !== "compare" && GEO.wayback) this.setWaybackBasemap(null);
        if (tab === "area") this.drawAreaOverlays();
        if (tab === "compare") this.drawCompareOverlays();
        if (tab === "geodata") this.drawGeodataOverlays();
      },
      tilePopup(tile, reviewable = false) {
        const alternatives = (tile.top_k || []).slice(1, 3)
          .map(([name, score]) => `${escape(name)} ${(score * 100).toFixed(0)}%`).join(" · ");
        const review = tile.review_action
          ? `<div class="map-pop-dim">Analyst review: ${escape(tile.review_action)}`
            + `${tile.true_class ? ` → ${escape(tile.true_class)}` : ""}</div>` : "";
        const before = tile.before_class && tile.before_class !== tile.predicted_class
          ? `<div>Before: <b>${escape(tile.before_class)}</b></div>` : "";
        const change = tile.pixel_change_share != null
          ? `<div>Pixel change: ${(tile.pixel_change_share * 100).toFixed(0)}%</div>` : "";
        return `<div class="map-pop"><b>${escape(tile.predicted_class)}</b> · ${(tile.confidence * 100).toFixed(0)}%`
          + `${tile.low_confidence ? ' <span class="map-pop-flag">review</span>' : ""}`
          + `${before}${change}${review}${alternatives ? `<div class="map-pop-dim">Alternatives: ${alternatives}</div>` : ""}`
          + `<div class="map-pop-dim">${tile.center_y.toFixed(5)}, ${tile.center_x.toFixed(5)}</div>`
          + (reviewable ? '<button type="button" class="map-pop-action" data-review-tile>Review this tile</button>' : "")
          + "</div>";
      },
      tileLayer(tiles, opacity, highlightChanged = false, onReviewTile = null) {
        const group = L.layerGroup();
        for (const tile of tiles) {
          if (!tile.bbox) continue;
          const changed = highlightChanged && tile.change_confirmed;
          const rectangle = L.rectangle(latLngBounds(tile.bbox), {
            color: changed ? "#e5534b" : (highlightChanged ? "rgba(255,255,255,0.35)"
              : (tile.low_confidence ? "#f5a623" : this.colorFor(tile.predicted_class))),
            weight: changed ? 2.5 : (highlightChanged ? 0.5 : (tile.low_confidence ? 1.5 : 0.6)),
            dashArray: tile.low_confidence && !changed && !highlightChanged ? "4 3" : null,
            fillColor: this.colorFor(tile.predicted_class),
            fillOpacity: highlightChanged ? (changed ? 0.12 : 0) : opacity,
          }).bindPopup(this.tilePopup(tile, Boolean(onReviewTile)));
          if (onReviewTile) {
            rectangle.on("popupopen", event => {
              event.popup.getElement()?.querySelector("[data-review-tile]")
                ?.addEventListener("click", () => onReviewTile(tile), { once: true });
            });
          }
          rectangle.addTo(group);
        }
        return group;
      },
      objectLayer(objects) {
        const group = L.layerGroup();
        for (const det of objects?.detections || []) {
          const color = OBJECT_GROUP_COLORS[OBJECT_GROUP_OF[det.class]] || "#3fbf86";
          L.polygon(det.polygon.map(([x, y]) => [y, x]), {
            color, weight: 1.5, fillOpacity: 0.25,
          }).bindTooltip(`${escape(det.class)} · ${(det.confidence * 100).toFixed(0)}%`).addTo(group);
        }
        return group;
      },
      drawAreaOverlays() {
        const result = this.areaResult;
        if (!result) return;
        if (this.areaShowTiles) {
          GEO.layers.tiles = this.tileLayer(result.tile_rows || [], this.areaTileOpacity, false,
            tile => this.selectAreaReviewTile(tile)).addTo(GEO.map);
        }
        if (this.areaShowObjects && result.area?.objects?.detections?.length) {
          GEO.layers.objects = this.objectLayer(result.area.objects).addTo(GEO.map);
        }
      },
      drawCompareOverlays() {
        const result = this.compareResult;
        if (!result) {
          const release = this.compareView === "before"
            ? this.waybackReleases.find(r => String(r.id) === String(this.compareBefore))
            : this.waybackReleases.find(r => String(r.id) === String(this.compareAfter));
          this.setWaybackBasemap(this.compareView === "change" ? null : release || null);
          return;
        }
        this.setWaybackBasemap(null);
        const bounds = latLngBounds(result.bbox);
        const view = this.compareView;
        if (view === "swipe") {
          // before underneath, after on top and clipped at the swipe line
          GEO.layers.result = L.imageOverlay(result.images.before, bounds, { opacity: 1 }).addTo(GEO.map);
          GEO.layers.after = L.imageOverlay(result.images.after, bounds,
            { opacity: 1, className: "swipe-after" }).addTo(GEO.map);
          this.attachSwipe();
        } else {
          GEO.layers.result = L.imageOverlay(view === "before" ? result.images.before : result.images.after,
            bounds, { opacity: 1 }).addTo(GEO.map);
        }
        if (view === "change") {
          if (this.compareShowPixels) {
            GEO.layers.change = L.imageOverlay(result.images.change, bounds,
              { opacity: this.changeOpacity }).addTo(GEO.map);
          }
          if (this.compareShowTiles) {
            const tiles = this.compareCityTilesOnly
              ? (result.tile_rows || []).filter(tile => tile.change_confirmed && tile.predicted_class === "City")
              : (result.tile_rows || []);
            GEO.layers.changedTiles = this.tileLayer(tiles, 0, true).addTo(GEO.map);
          }
        }
        if (this.compareShowRegions && this.compareRegions.length) {
          GEO.layers.regions = this.regionLayer(this.compareRegions, view !== "change").addTo(GEO.map);
        }
      },
      regionPopup(region) {
        const area = region.area_m2 >= 100000 ? `${(region.area_m2 / 1e6).toFixed(3)} km²`
          : `${Math.round(region.area_m2).toLocaleString()} m²`;
        const dates = this.compareResult?.dates || {};
        const when = key => escape(dates[key]?.capture?.capture_date || dates[key]?.release_date || "current");
        let classifier = "";
        if (region.before_class) {
          const pct = value => `${Math.round(value * 100)}%`;
          classifier = `<div class="region-pop-row"><span>Classifier</span><b>${escape(region.before_class)}`
            + ` <i>${pct(region.before_confidence)}</i> → ${escape(region.after_class)}`
            + ` <i>${pct(region.after_confidence)}</i></b></div>`
            + (region.class_changed && !region.class_change_confident
              ? '<div class="map-pop-dim">Low confidence on one date — treat the label change with care.</div>' : "");
        }
        const objects = (region.objects || []).map(row =>
          `<div class="region-pop-row"><span>${escape(row.class)}</span><b>${row.before} → ${row.after}</b></div>`).join("");
        const thumb = region.thumbnail_url
          ? `<div class="region-pop-thumb"><img src="${region.thumbnail_url}" alt="Region ${region.id} before and after">`
            + `<div><span>${when("before")}</span><span>${when("after")}</span></div></div>` : "";
        return `<div class="map-pop region-pop">${thumb}`
          + `<div class="region-pop-title"><span class="change-pin" style="--pin:${region.color}">${region.id}</span>`
          + `<b>${escape(region.label)}</b><span class="map-pop-dim">${area}</span></div>`
          + (region.likely_real === false
            ? `<p class="region-pop-note">Probably not a change on the ground: ${escape(region.meaning)}.</p>`
            : `<p class="map-pop-dim">Usually ${escape(region.meaning)}.</p>`)
          + `${classifier}${objects}`
          + `<div class="map-pop-dim">${region.lat.toFixed(5)}, ${region.lon.toFixed(5)}</div>`
          + `<button type="button" class="region-pop-ask" data-ask-region="${region.id}">Ask the change agent</button></div>`;
      },
      regionLayer(regions, outlineOnly = false) {
        const group = L.layerGroup();
        GEO.regionLayers = {};
        for (const region of regions) {
          const selected = this.compareSelectedRegion === region.id;
          const shape = L.polygon(region.polygon.map(([x, y]) => [y, x]), {
            color: region.color, weight: selected ? 3.5 : 2,
            dashArray: region.likely_real === false ? "5 4" : null,
            fillColor: region.color, fillOpacity: outlineOnly ? 0.04 : (selected ? 0.3 : 0.16),
          }).bindPopup(this.regionPopup(region), { maxWidth: 400, minWidth: 300, className: "region-popup" });
          const pin = L.marker([region.lat, region.lon], {
            icon: L.divIcon({
              className: "change-pin-icon",
              html: `<span class="change-pin${selected ? " is-selected" : ""}" style="--pin:${region.color}">${region.id}</span>`,
              iconSize: [22, 22], iconAnchor: [11, 11],
            }),
            keyboard: false, title: `${region.id}. ${region.label}`,
          }).on("click", () => shape.openPopup());
          shape.on("popupopen", event => {
            this.compareSelectedRegion = region.id;
            for (const [id, layer] of Object.entries(GEO.regionLayers || {})) {
              const on = Number(id) === region.id;
              layer.setStyle({ weight: on ? 3.5 : 2, fillOpacity: outlineOnly ? 0.04 : (on ? 0.3 : 0.16) });
            }
            event.popup.getElement()?.querySelector("[data-ask-region]")
              ?.addEventListener("click", () => this.askAboutRegion(region), { once: true });
          });
          shape.addTo(group);
          pin.addTo(group);
          GEO.regionLayers[region.id] = shape;
        }
        return group;
      },
      focusRegion(region) {
        if (!GEO.map) return;
        this.compareSelectedRegion = region.id;
        if (!this.compareShowRegions) this.compareShowRegions = true;
        if (this.compareRegionType !== "all" && this.compareRegionType !== region.type) {
          this.compareRegionType = "all";
        }
        const [w, s, e, n] = region.bbox;
        const padX = Math.max((e - w) * 0.8, 0.0008);
        const padY = Math.max((n - s) * 0.8, 0.0008);
        GEO.map.fitBounds([[s - padY, w - padX], [n + padY, e + padX]], { maxZoom: 18, duration: 0.6 });
        this.$nextTick(() => GEO.regionLayers?.[region.id]?.openPopup());
      },
      focusCompareTile(tile) {
        if (!GEO.map || !tile?.bbox) return;
        this.compareView = "change";
        this.compareShowTiles = true;
        this.compareCityTilesOnly = true;
        const [west, south, east, north] = tile.bbox;
        GEO.map.fitBounds([[south, west], [north, east]], { maxZoom: 17, duration: 0.6 });
      },
      showCityTransitionsOnMap() {
        this.compareView = "change";
        this.compareShowTiles = true;
        this.compareCityTilesOnly = true;
      },
      askAboutRegion(region) {
        GEO.map?.closePopup();
        this.askAreaAgent(`What changed in change region #${region.id} (${region.label}) between the two `
          + "dates? Compare the before and after imagery with the classifier labels.");
      },
      regionArea(value) {
        if (value == null) return "—";
        return value >= 100000 ? `${(value / 1e6).toFixed(3)} km²` : `${Math.round(value).toLocaleString()} m²`;
      },
      // ------------------------------------------------------------ before/after swipe
      attachSwipe() {
        if (!GEO.map) return;
        GEO.swipeHandler = () => this.updateSwipeClip();
        GEO.map.on("move zoom zoomend moveend resize viewreset", GEO.swipeHandler);
        this.$nextTick(() => this.updateSwipeClip());
      },
      detachSwipe() {
        if (GEO.map && GEO.swipeHandler) GEO.map.off("move zoom zoomend moveend resize viewreset", GEO.swipeHandler);
        GEO.swipeHandler = null;
      },
      updateSwipeClip() {
        const image = GEO.layers.after?.getElement?.();
        if (!GEO.map || !image) return;
        const mapBox = GEO.map.getContainer().getBoundingClientRect();
        const box = image.getBoundingClientRect();
        if (!box.width) return;
        const split = mapBox.left + mapBox.width * (this.compareSwipe / 100);
        // the overlay may be CSS-scaled during zoom: clip in its own pixels
        const scale = box.width / (image.offsetWidth || box.width);
        const left = Math.min(Math.max((split - box.left) / scale, 0), image.offsetWidth || box.width);
        image.style.clipPath = `inset(0 0 0 ${left}px)`;
      },
      drawGeodataOverlays() {
        const result = this.geodataResult;
        if (!result) return;
        if (result.kind === "vector" && result.geojson) {
          const accent = "#4d8ef7";
          GEO.layers.vector = L.geoJSON(result.geojson, {
            style: () => ({ color: accent, weight: 2, fillColor: accent, fillOpacity: 0.18 }),
            pointToLayer: (_feature, latlng) => L.circleMarker(latlng, {
              radius: 5, color: "#fff", weight: 1.2, fillColor: accent, fillOpacity: 0.95,
            }),
            onEachFeature: (feature, layer) => {
              const rows = Object.entries(feature.properties || {}).slice(0, 14)
                .map(([key, value]) => `<tr><th>${escape(key)}</th><td>${escape(value)}</td></tr>`).join("");
              layer.bindPopup(`<table class="map-pop-table">${rows}</table>`);
            },
          }).addTo(GEO.map);
        }
        if (result.kind === "raster" && result.overlay) {
          GEO.layers.raster = L.imageOverlay(result.overlay.url, latLngBounds(result.overlay.bounds),
            { opacity: 1 }).addTo(GEO.map);
          if (this.geodataClassified) {
            GEO.layers.tiles = this.tileLayer(this.geodataClassified.tile_rows, 0.45).addTo(GEO.map);
          }
          if (this.geodataIndex?.overlay && this.geodataShowIndex) {
            GEO.layers.index = L.imageOverlay(this.geodataIndex.overlay.url,
              latLngBounds(this.geodataIndex.overlay.bounds), { opacity: 0.9 }).addTo(GEO.map);
          }
        }
      },
      // ------------------------------------------------------------ area analysis
      async analyzeMapArea() {
        if (!this.mapBbox || this.areaBusy || this.mapBboxTooLarge) return;
        this.areaBusy = true;
        this.areaStatus = "Fetching imagery, classifying tiles"
          + (this.areaCountObjects ? ", counting objects" : "") + "…";
        const form = new FormData();
        const b = this.mapBbox;
        form.append("west", String(b.w));
        form.append("south", String(b.s));
        form.append("east", String(b.e));
        form.append("north", String(b.n));
        form.append("run", this.selectedRun);
        form.append("tile_size", String(this.areaTileSize));
        form.append("stride", String(this.areaTileSize));
        form.append("count_objects", this.areaCountObjects ? "true" : "false");
        form.append("analysis_profile", this.areaAnalysisProfile);
        try {
          const result = await fetchJson("/api/area/analyze", { method: "POST", body: form });
          this.areaResult = result;
          this.areaReviewTile = null;
          this.areaReviewStatus = "";
          this.areaStatus = "";
          this.refreshMapOverlays();
          this.fitResultBounds(result.area.bbox);
          const flags = result.area.flags.length;
          this.pushToast(`Area analysed · ${result.summary.tiles} tiles · ${flags} flag${flags === 1 ? "" : "s"}`, "ok");
          await this.loadAgentStatus();
        } catch (error) {
          this.areaStatus = `Analysis failed: ${error.message}`;
          this.pushToast(`Area analysis failed: ${error.message}`, "error");
        } finally {
          this.areaBusy = false;
        }
      },
      async openSavedArea(sessionId) {
        try {
          const result = await fetchJson(`/api/sessions/${sessionId}`);
          this.view = "analyze";
          this.analysisSubView = "area";
          this.areaResult = result;
          this.areaReviewTile = null;
          this.areaReviewStatus = "";
          this.areaShowTiles = true;
          this.areaShowObjects = true;
          const [west, south, east, north] = result.area.bbox;
          this.mapBbox = { w: west, s: south, e: east, n: north };
          await this.$nextTick();
          this.ensureMap();
          this.refreshMapOverlays();
          this.fitResultBounds(result.area.bbox);
          this.pushToast(`Opened saved Map Area session #${sessionId}`, "ok");
        } catch (error) {
          this.pushToast(`Could not open saved Map Area session: ${error.message}`, "error");
        }
      },
      selectAreaReviewTile(tile) {
        this.areaReviewTile = { ...tile };
        this.areaReviewClass = tile.predicted_class;
        this.areaReviewNote = "";
        this.areaReviewStatus = tile.review_action
          ? `Saved review action: ${tile.review_action}` : "";
      },
      async saveAreaTileReview(action) {
        const tile = this.areaReviewTile;
        const sessionId = this.areaResult?.session_id;
        if (!tile || !sessionId || this.areaReviewBusy) return;
        const payload = {
          tile_col: tile.col,
          tile_row: tile.row,
          action,
          note: this.areaReviewNote.trim() || null,
        };
        if (action === "correct") payload.true_class = this.areaReviewClass;
        this.areaReviewBusy = true;
        this.areaReviewStatus = "Saving tile review…";
        try {
          const saved = await fetchJson(`/api/sessions/${sessionId}/corrections`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
          });
          const reviewHistory = [...(tile.review_history || []), {
            action: saved.action, true_class: saved.true_class, note: payload.note,
          }];
          this.areaReviewTile = { ...tile, review_action: saved.action,
            true_class: saved.true_class, review_history: reviewHistory };
          const tileRows = this.areaResult.tile_rows.map(row =>
            row.col === tile.col && row.row === tile.row
              ? { ...row, review_action: saved.action, true_class: saved.true_class,
                review_history: reviewHistory }
              : row);
          this.areaResult = { ...this.areaResult, tile_rows: tileRows };
          this.areaReviewStatus = `Saved ${saved.action} review for ${saved.predicted_class}`
            + (saved.true_class ? ` → ${saved.true_class}` : "") + ".";
          this.pushToast(`Tile review saved · ${saved.action}`, "ok");
        } catch (error) {
          this.areaReviewStatus = `Could not save tile review: ${error.message}`;
        } finally {
          this.areaReviewBusy = false;
        }
      },
      askAreaAgent(question) {
        this.view = "chat";
        this.send(question || "What is this selected area? Describe its location, land cover, "
          + "detected objects and anything that needs attention.");
      },
      flagLevelClass(level) {
        return `flag-level flag-level--${level}`;
      },
      sortedFlags(flags) {
        return [...(flags || [])].sort((a, b) => LEVEL_ORDER.indexOf(a.level) - LEVEL_ORDER.indexOf(b.level));
      },
      percent(value, digits = 0) {
        return value == null ? "—" : `${(value * 100).toFixed(digits)}%`;
      },
      km2(value) {
        if (value == null) return "—";
        return value >= 10 ? `${value.toFixed(1)} km²` : `${value.toFixed(value >= 1 ? 2 : 3)} km²`;
      },
      // ------------------------------------------------------------ date compare
      async loadWaybackReleases() {
        if (this.waybackBusy) return;
        this.waybackBusy = true;
        this.waybackStatus = "Loading imagery dates…";
        try {
          const data = await fetchJson("/api/wayback/releases");
          this.waybackReleases = Array.isArray(data.releases) ? data.releases : [];
          if (!this.waybackReleases.length) {
            this.waybackStatus = "The Esri Wayback catalogue returned no imagery dates. Try again.";
            return;
          }
          this.waybackStatus = "";
          if (!this.compareBefore && data.releases.length) {
            const latestYear = Number(data.releases[0].date.slice(0, 4));
            const older = data.releases.find(r => Number(r.date.slice(0, 4)) <= latestYear - 5);
            this.compareBefore = String((older || data.releases[data.releases.length - 1]).id);
          }
        } catch (error) {
          this.waybackStatus = `Could not load imagery dates: ${error.message}`;
        } finally {
          this.waybackBusy = false;
        }
      },
      waybackLabel(id) {
        if (id === "latest") return "Current imagery";
        const release = this.waybackReleases.find(r => String(r.id) === String(id));
        return release ? release.date : id;
      },
      async compareMapDates() {
        if (!this.mapBbox || this.compareBusy || this.mapBboxTooLarge || !this.compareBefore) return;
        this.compareBusy = true;
        this.compareStatus = "Fetching both dates, classifying and measuring change…";
        const form = new FormData();
        const b = this.mapBbox;
        form.append("west", String(b.w));
        form.append("south", String(b.s));
        form.append("east", String(b.e));
        form.append("north", String(b.n));
        form.append("before_release", String(this.compareBefore));
        form.append("after_release", String(this.compareAfter));
        form.append("run", this.selectedRun);
        form.append("tile_size", String(this.areaTileSize));
        form.append("stride", String(this.areaTileSize));
        form.append("count_objects", this.compareCountObjects ? "true" : "false");
        form.append("minimum_pixel_change", String(this.compareMinChangePercent / 100));
        try {
          const result = await fetchJson("/api/area/compare", { method: "POST", body: form });
          this.compareResult = result;
          this.compareSelectedRegion = null;
          this.compareRegionType = "all";
          this.compareCityTilesOnly = false;
          this.compareView = "change";
          this.compareStatus = "";
          this.refreshMapOverlays();
          this.fitResultBounds(result.bbox);
          const found = result.pixel_change.region_stats?.regions_found || 0;
          this.pushToast(`Change measured · ${this.percent(result.pixel_change.changed_share, 1)} of the area`
            + ` · ${found} change region${found === 1 ? "" : "s"}`, "ok");
          await this.loadAgentStatus();
        } catch (error) {
          this.compareStatus = `Comparison failed: ${error.message}`;
          this.pushToast(`Date compare failed: ${error.message}`, "error");
        } finally {
          this.compareBusy = false;
        }
      },
      clearCompareResult() {
        this.compareResult = null;
        this.compareSelectedRegion = null;
        this.compareRegionType = "all";
        this.compareCityTilesOnly = false;
        this.refreshMapOverlays();
      },
      // ------------------------------------------------------------- projects
      async loadProjects() {
        this.projectStatus = "";
        try {
          const result = await fetchJson("/api/projects");
          this.projects = result.projects || [];
          const selected = this.projects.find(project => project.id === this.selectedProjectId)
            || this.projects[0];
          if (selected) {
            await this.openProject(selected.id);
          } else {
            this.activeProject = null;
            this.projectLayerData = {};
            await this.$nextTick();
            this.ensureProjectMap();
            this.drawProjectLayers();
          }
        } catch (error) {
          this.projectStatus = `Could not load projects: ${error.message}`;
        }
      },
      async createProject() {
        if (this.projectBusy) return;
        const name = this.projectNameDraft.trim();
        if (!name) {
          this.projectStatus = "Enter a project name first.";
          return;
        }
        this.projectBusy = true;
        this.projectStatus = "Creating project…";
        try {
          const project = await fetchJson("/api/projects", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              name, description: this.projectDescriptionDraft.trim(),
            }),
          });
          this.projectNameDraft = "";
          this.projectDescriptionDraft = "";
          this.projects = [project, ...this.projects];
          await this.openProject(project.id);
          this.projectStatus = "Project created.";
        } catch (error) {
          this.projectStatus = `Could not create project: ${error.message}`;
        } finally {
          this.projectBusy = false;
        }
      },
      async openProject(projectId) {
        if (this.projectLoading) return;
        this.projectLoading = true;
        this.projectStatus = "";
        try {
          const project = await fetchJson(`/api/projects/${encodeURIComponent(projectId)}`);
          this.activeProject = project;
          this.selectedProjectId = project.id;
          this.projectName = project.name;
          this.projectDescription = project.description || "";
          this.projectLayerData = {};
          await this.$nextTick();
          this.ensureProjectMap();
          this.drawProjectLayers();
          const errors = [];
          await Promise.all(project.layers.filter(layer => layer.visible).map(async layer => {
            try {
              this.projectLayerData[layer.id] = await fetchJson(
                `/api/projects/${project.id}/layers/${layer.id}/data`);
            } catch (error) {
              errors.push(`${layer.name}: ${error.message}`);
            }
          }));
          await this.$nextTick();
          this.projectMapBasemap = project.map_state?.basemap === "streets" ? "streets" : "imagery";
          this.ensureProjectMap();
          if (project.map_state?.center) {
            GEO.projectMap?.setView(project.map_state.center, Number(project.map_state.zoom) || 11);
          } else {
            this.fitProjectLayers();
          }
          this.drawProjectLayers();
          if (errors.length) this.projectStatus = `Some layers could not be opened: ${errors.join("; ")}`;
        } catch (error) {
          this.projectStatus = `Could not open project: ${error.message}`;
        } finally {
          this.projectLoading = false;
        }
      },
      async saveProject() {
        if (!this.activeProject || this.projectBusy) return;
        const center = GEO.projectMap?.getCenter();
        const mapState = {
          center: center ? [center.lat, center.lng] : this.activeProject.map_state?.center || null,
          zoom: GEO.projectMap?.getZoom() || this.activeProject.map_state?.zoom || 11,
          basemap: this.projectMapBasemap,
        };
        this.projectBusy = true;
        this.projectStatus = "Saving project…";
        try {
          const project = await fetchJson(`/api/projects/${this.activeProject.id}`, {
            method: "PUT",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              name: this.projectName.trim(),
              description: this.projectDescription.trim(),
              map_state: mapState,
            }),
          });
          this.activeProject = project;
          this.projects = this.projects.map(item => item.id === project.id
            ? { ...item, name: project.name, description: project.description,
              updated_at: project.updated_at, layer_count: project.layers.length }
            : item);
          this.projectStatus = "Project saved.";
        } catch (error) {
          this.projectStatus = `Could not save project: ${error.message}`;
        } finally {
          this.projectBusy = false;
        }
      },
      async deleteProject() {
        if (!this.activeProject || this.projectBusy) return;
        if (!window.confirm(`Delete "${this.activeProject.name}" and its copied layer files?`)) return;
        const projectId = this.activeProject.id;
        this.projectBusy = true;
        try {
          await fetchJson(`/api/projects/${projectId}`, { method: "DELETE" });
          this.activeProject = null;
          this.selectedProjectId = "";
          this.projectLayerData = {};
          this.projects = this.projects.filter(project => project.id !== projectId);
          this.drawProjectLayers();
          this.projectStatus = "Project deleted.";
        } catch (error) {
          this.projectStatus = `Could not delete project: ${error.message}`;
        } finally {
          this.projectBusy = false;
        }
      },
      async uploadProjectLayers(fileList) {
        const files = [...(fileList || [])].filter(file => !file.name.startsWith("._"));
        if (!this.activeProject || !files.length || this.projectBusy) return;
        this.projectBusy = true;
        this.projectStatus = `Adding ${files.length === 1 ? files[0].name : files.length + " files"}…`;
        const form = new FormData();
        for (const file of files) form.append("files", file);
        try {
          await fetchJson(`/api/projects/${this.activeProject.id}/layers`, {
            method: "POST", body: form,
          });
          await this.openProject(this.activeProject.id);
          this.projects = (await fetchJson("/api/projects")).projects || [];
          this.projectStatus = "Layer added to project.";
        } catch (error) {
          this.projectStatus = `Could not add project layer: ${error.message}`;
        } finally {
          this.projectBusy = false;
        }
      },
      async loadProjectLayerData(layer) {
        if (!this.activeProject || this.projectLayerData[layer.id]) return;
        try {
          this.projectLayerData[layer.id] = await fetchJson(
            `/api/projects/${this.activeProject.id}/layers/${layer.id}/data`);
        } catch (error) {
          this.projectStatus = `Could not display ${layer.name}: ${error.message}`;
        }
      },
      async updateProjectLayer(layer) {
        if (!this.activeProject) return;
        if (layer.visible) await this.loadProjectLayerData(layer);
        this.drawProjectLayers();
        try {
          const updated = await fetchJson(
            `/api/projects/${this.activeProject.id}/layers/${layer.id}`, {
              method: "PUT",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({
                visible: layer.visible, opacity: layer.opacity, position: layer.position,
              }),
            });
          this.activeProject.layers = this.activeProject.layers.map(item =>
            item.id === updated.id ? updated : item);
          this.drawProjectLayers();
        } catch (error) {
          const projectId = this.activeProject.id;
          await this.openProject(projectId);
          this.projectStatus = `Could not save layer settings: ${error.message}`;
        }
      },
      async saveProjectLayerPositions() {
        if (!this.activeProject) return;
        await Promise.all(this.activeProject.layers.map(layer => fetchJson(
          `/api/projects/${this.activeProject.id}/layers/${layer.id}`, {
            method: "PUT",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              visible: layer.visible, opacity: layer.opacity, position: layer.position,
            }),
          })));
      },
      async moveProjectLayer(layer, direction) {
        if (!this.activeProject || this.projectBusy) return;
        const layers = [...this.activeProject.layers].sort((a, b) => a.position - b.position);
        const from = layers.findIndex(item => item.id === layer.id);
        const to = from + direction;
        if (to < 0 || to >= layers.length) return;
        [layers[from], layers[to]] = [layers[to], layers[from]];
        layers.forEach((item, index) => { item.position = index; });
        this.activeProject.layers = layers;
        this.drawProjectLayers();
        try {
          await this.saveProjectLayerPositions();
        } catch (error) {
          this.projectStatus = `Could not reorder layers: ${error.message}`;
          await this.openProject(this.activeProject.id);
        }
      },
      async removeProjectLayer(layer) {
        if (!this.activeProject || this.projectBusy) return;
        if (!window.confirm(`Remove "${layer.name}" and its copied files from this project?`)) return;
        this.projectBusy = true;
        try {
          await fetchJson(`/api/projects/${this.activeProject.id}/layers/${layer.id}`, {
            method: "DELETE",
          });
          delete this.projectLayerData[layer.id];
          this.activeProject.layers = this.activeProject.layers.filter(item => item.id !== layer.id);
          this.activeProject.layers.forEach((item, index) => { item.position = index; });
          this.drawProjectLayers();
          await this.saveProjectLayerPositions();
          this.projects = (await fetchJson("/api/projects")).projects || [];
        } catch (error) {
          this.projectStatus = `Could not remove layer: ${error.message}`;
        } finally {
          this.projectBusy = false;
        }
      },
      fitProjectLayers() {
        if (!GEO.projectMap || !this.activeProject?.layers.length) return;
        const bounds = L.latLngBounds([]);
        for (const layer of this.activeProject.layers.filter(item => item.visible)) {
          const extent = layer.summary?.bounds_wgs84;
          if (extent?.length === 4) {
            bounds.extend([[extent[1], extent[0]], [extent[3], extent[2]]]);
          }
        }
        if (bounds.isValid()) GEO.projectMap.fitBounds(bounds, { padding: [24, 24] });
      },
      // ------------------------------------------------------------ geodata
      async loadGeodata(fileList) {
        const files = [...(fileList || [])].filter(file => !file.name.startsWith("._"));
        if (!files.length || this.geodataBusy) return;
        this.geodataBusy = true;
        this.geodataStatus = `Reading ${files.length === 1 ? files[0].name : files.length + " files"}…`;
        this.geodataIndex = null;
        this.geodataClassified = null;
        const form = new FormData();
        for (const file of files) form.append("files", file);
        try {
          const result = await fetchJson("/api/geodata/inspect", { method: "POST", body: form });
          this.geodataResult = result;
          this.geodataSearch = "";
          this.geodataGeometryFilter = "";
          this.geodataFeaturePage = 0;
          this.geodataFeatures = [];
          this.geodataFeatureTotal = 0;
          this.geodataFeaturesStatus = "";
          this.geodataStatus = result.overlay_error ? `Loaded; not placed on the map: ${result.overlay_error}` : "";
          const roles = result.summary.band_roles || {};
          this.geodataBandA = roles.nir || null;
          this.geodataBandB = roles.red || null;
          this.refreshMapOverlays();
          const bounds = result.summary.bounds_wgs84;
          if (bounds) this.fitResultBounds(bounds);
          if (result.kind === "vector") await this.loadGeodataFeatures(true);
          this.pushToast(`${result.summary.format} loaded`, "ok");
        } catch (error) {
          this.geodataStatus = `Could not read the data: ${error.message}`;
        } finally {
          this.geodataBusy = false;
        }
      },
      async loadGeodataFeatures(resetPage = false) {
        if (this.geodataFeaturesBusy || this.geodataResult?.kind !== "vector") return;
        if (resetPage) this.geodataFeaturePage = 0;
        this.geodataFeaturesBusy = true;
        this.geodataFeaturesStatus = "";
        const params = new URLSearchParams({
          search: this.geodataSearch.trim(),
          geometry_type: this.geodataGeometryFilter,
          offset: String(this.geodataFeaturePage * this.geodataFeaturePageSize),
          limit: String(this.geodataFeaturePageSize),
        });
        try {
          const result = await fetchJson(`/api/geodata/features?${params}`);
          this.geodataFeatures = result.features;
          this.geodataFeatureTotal = result.total;
        } catch (error) {
          this.geodataFeaturesStatus = `Could not load features: ${error.message}`;
        } finally {
          this.geodataFeaturesBusy = false;
        }
      },
      formatGeodataValue(value) {
        if (value == null || value === "") return "—";
        const text = typeof value === "object" ? JSON.stringify(value) : String(value);
        return text.length > 120 ? `${text.slice(0, 117)}…` : text;
      },
      downloadGeodata(format) {
        const params = new URLSearchParams({
          format,
          search: this.geodataSearch.trim(),
          geometry_type: this.geodataGeometryFilter,
        });
        const link = document.createElement("a");
        link.href = `/api/geodata/export?${params}`;
        link.download = "";
        document.body.append(link);
        link.click();
        link.remove();
      },
      changeGeodataPage(page) {
        if (page < 0 || page >= this.geodataFeaturePageCount) return;
        this.geodataFeaturePage = page;
        this.loadGeodataFeatures();
      },
      async computeGeodataIndex() {
        if (this.geodataIndexBusy) return;
        this.geodataIndexBusy = true;
        const form = new FormData();
        form.append("preset", this.geodataIndexPreset);
        if (this.geodataIndexPreset === "custom") {
          form.append("band_a", String(this.geodataBandA));
          form.append("band_b", String(this.geodataBandB));
        }
        try {
          this.geodataIndex = await fetchJson("/api/geodata/index", { method: "POST", body: form });
          this.geodataShowIndex = true;
          this.refreshMapOverlays();
        } catch (error) {
          this.geodataStatus = error.message;
        } finally {
          this.geodataIndexBusy = false;
        }
      },
      async classifyGeodataRaster() {
        if (this.geodataClassifyBusy) return;
        this.geodataClassifyBusy = true;
        this.geodataStatus = "Classifying the raster tile by tile…";
        const form = new FormData();
        form.append("run", this.selectedRun);
        const roles = this.geodataResult?.summary?.band_roles || {};
        if (roles.red && roles.green && roles.blue) {
          form.append("red", String(roles.red));
          form.append("green", String(roles.green));
          form.append("blue", String(roles.blue));
        }
        try {
          this.geodataClassified = await fetchJson("/api/geodata/classify", { method: "POST", body: form });
          this.geodataStatus = "";
          this.refreshMapOverlays();
          await this.loadAgentStatus();
        } catch (error) {
          this.geodataStatus = `Classification failed: ${error.message}`;
        } finally {
          this.geodataClassifyBusy = false;
        }
      },
      analyzeGeodataExtent() {
        const bounds = this.geodataResult?.summary?.bounds_wgs84;
        if (!bounds) return;
        this.setMapBbox({ w: bounds[0], s: bounds[1], e: bounds[2], n: bounds[3] }, true);
        this.analysisSubView = "area";
      },
      askGeodataAgent() {
        const kind = this.geodataResult?.kind;
        this.view = "chat";
        this.send(kind === "raster"
          ? "Describe this raster: CRS, resolution, bands and what the values suggest."
          : "Summarise this layer: features, geometry, extent, areas and the key attributes.");
      },
    },
  };
}());
