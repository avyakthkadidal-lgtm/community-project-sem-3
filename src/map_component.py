"""
Interactive Bidirectional Map Component (Leaflet.js via st.components.v2).
Supports:
- Panning, zooming, and Street/Satellite layer switching ("can move")
- Clicking any area zone or any custom point on the map to select it
- Automatically centering and highlighting when an area is chosen in the UI
- Graceful interactive SVG fallback if external map tiles/CDN are unavailable
"""

import streamlit.components.v2 as v2

_MAP_HTML = """
<div class="krishi-map-shell">
  <div class="krishi-map-toolbar">
    <div class="krishi-map-title">
      <span class="krishi-map-dot"></span>
      <span id="krishi-map-status">Click any zone or anywhere on the map to select your farm area</span>
    </div>
    <div class="krishi-map-actions">
      <button type="button" id="krishi-btn-reset" class="krishi-btn">Reset Karnataka View</button>
    </div>
  </div>
  <div id="krishi-map-canvas" class="krishi-map-canvas"></div>
</div>
"""

_MAP_CSS = """
.krishi-map-shell {
  border: 1px solid #cbd5e1;
  border-radius: 12px;
  overflow: hidden;
  background: #f8fafc;
  box-shadow: 0 2px 8px rgba(15, 23, 42, 0.06);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
}
.krishi-map-toolbar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 10px 14px;
  background: linear-gradient(90deg, #f0fdf4 0%, #eff6ff 100%);
  border-bottom: 1px solid #e2e8f0;
  flex-wrap: wrap;
}
.krishi-map-title {
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 0.9rem;
  font-weight: 600;
  color: #1e293b;
}
.krishi-map-dot {
  width: 10px;
  height: 10px;
  border-radius: 50%;
  background: #16a34a;
  display: inline-block;
  flex-shrink: 0;
}
.krishi-map-actions {
  display: flex;
  gap: 8px;
}
.krishi-btn {
  background: #ffffff;
  border: 1px solid #cbd5e1;
  border-radius: 6px;
  padding: 5px 10px;
  font-size: 0.8rem;
  font-weight: 600;
  color: #334155;
  cursor: pointer;
  transition: background 0.15s ease, border-color 0.15s ease;
}
.krishi-btn:hover {
  background: #f1f5f9;
  border-color: #94a3b8;
}
.krishi-map-canvas {
  width: 100%;
  height: 390px;
  position: relative;
  background: #e2e8f0;
  cursor: crosshair;
}
.krishi-zone-pin {
  display: flex;
  align-items: center;
  gap: 5px;
  background: rgba(255, 255, 255, 0.95);
  border: 2px solid var(--pin-color, #2563eb);
  color: #0f172a;
  padding: 3px 8px;
  border-radius: 999px;
  font-size: 11.5px;
  font-weight: 700;
  white-space: nowrap;
  box-shadow: 0 2px 6px rgba(15, 23, 42, 0.22);
  transform: translate(-50%, -50%);
}
.krishi-zone-pin.is-active {
  background: var(--pin-color, #16a34a);
  color: #ffffff;
  border-color: #ffffff;
  box-shadow: 0 0 0 4px rgba(22, 163, 74, 0.28), 0 4px 10px rgba(15, 23, 42, 0.28);
}
.krishi-plot-pin {
  width: 18px;
  height: 18px;
  border-radius: 50%;
  background: #16a34a;
  border: 3px solid #ffffff;
  box-shadow: 0 0 0 5px rgba(22, 163, 74, 0.32), 0 3px 8px rgba(0, 0, 0, 0.35);
  transform: translate(-50%, -50%);
}
"""

_MAP_JS = """
const LEAFLET_CSS_URL = "https://unpkg.com/leaflet@1.9.4/dist/leaflet.css";
const LEAFLET_JS_URL = "https://unpkg.com/leaflet@1.9.4/dist/leaflet.js";

function ensureLeafletLoaded() {
  if (!document.getElementById("krishi-leaflet-css")) {
    const link = document.createElement("link");
    link.id = "krishi-leaflet-css";
    link.rel = "stylesheet";
    link.href = LEAFLET_CSS_URL;
    document.head.appendChild(link);
  }
  if (window.L) {
    return Promise.resolve(window.L);
  }
  if (!window._krishiLeafletPromise) {
    window._krishiLeafletPromise = new Promise((resolve, reject) => {
      const script = document.createElement("script");
      script.src = LEAFLET_JS_URL;
      script.async = true;
      script.onload = () => resolve(window.L);
      script.onerror = () => reject(new Error("Failed to load Leaflet"));
      document.head.appendChild(script);
    });
  }
  return window._krishiLeafletPromise;
}

function renderFallbackSvg(canvas, payload, emitSelection) {
  const regions = payload.regions || [];
  const activeId = payload.selected_region_id;
  const selLat = payload.selected_lat;
  const selLon = payload.selected_lon;

  const minLon = 73.8, maxLon = 78.6;
  const minLat = 11.4, maxLat = 16.0;
  const W = 800, H = 390;

  const toXY = (lat, lon) => ({
    x: ((lon - minLon) / (maxLon - minLon)) * W,
    y: H - ((lat - minLat) / (maxLat - minLat)) * H,
  });

  const toLatLon = (x, y) => ({
    lon: minLon + (x / W) * (maxLon - minLon),
    lat: minLat + ((H - y) / H) * (maxLat - minLat),
  });

  const circlesHtml = regions.map((r) => {
    const p = toXY(r.lat, r.lon);
    const isAct = r.id === activeId;
    return `
      <g class="svg-zone" data-zone-id="${r.id}" style="cursor:pointer;">
        <circle cx="${p.x}" cy="${p.y}" r="${isAct ? 36 : 26}"
                fill="${r.color}" fill-opacity="${isAct ? 0.30 : 0.16}"
                stroke="${r.color}" stroke-width="${isAct ? 3 : 1.5}" />
        <circle cx="${p.x}" cy="${p.y}" r="6" fill="${r.color}" stroke="#fff" stroke-width="2" />
        <text x="${p.x}" y="${p.y - 12}" text-anchor="middle"
              font-size="12" font-weight="700" fill="#0f172a">${r.short_name}</text>
      </g>`;
  }).join("");

  let pinHtml = "";
  if (selLat != null && selLon != null) {
    const p = toXY(selLat, selLon);
    pinHtml = `
      <circle cx="${p.x}" cy="${p.y}" r="14" fill="rgba(22,163,74,0.22)" />
      <circle cx="${p.x}" cy="${p.y}" r="7" fill="#16a34a" stroke="#fff" stroke-width="2.5" />`;
  }

  canvas.innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" width="100%" height="100%" style="background:#eef6f0; display:block;">
      <text x="16" y="26" font-size="12" fill="#475569">
        Karnataka Agro-Climatic Zones (Offline Interactive Map — click any zone or point)
      </text>
      ${circlesHtml}
      ${pinHtml}
    </svg>`;

  const svg = canvas.querySelector("svg");
  svg.querySelectorAll(".svg-zone").forEach((el) => {
    el.addEventListener("click", (ev) => {
      ev.stopPropagation();
      const zid = el.getAttribute("data-zone-id");
      const region = regions.find((r) => r.id === zid);
      if (region) {
        emitSelection({ mode: "zone", region_id: region.id, lat: region.lat, lon: region.lon });
      }
    });
  });

  svg.addEventListener("click", (ev) => {
    const rect = svg.getBoundingClientRect();
    const x = ((ev.clientX - rect.left) / rect.width) * W;
    const y = ((ev.clientY - rect.top) / rect.height) * H;
    const pt = toLatLon(x, y);
    emitSelection({ mode: "point", region_id: null, lat: Number(pt.lat.toFixed(4)), lon: Number(pt.lon.toFixed(4)) });
  });
}

function updateLeafletLayers(L, state, payload) {
  const { map, zonesLayer, selectionLayer } = state;
  const regions = payload.regions || [];
  const activeId = payload.selected_region_id || null;
  const selLat = payload.selected_lat;
  const selLon = payload.selected_lon;
  const isCustomPin = Boolean(payload.is_custom_pin);
  const focusNonce = payload.focus_nonce || 0;
  const defaultCenter = payload.default_center || [13.05, 76.60];
  const defaultZoom = payload.default_zoom || 7;

  zonesLayer.clearLayers();
  selectionLayer.clearLayers();

  regions.forEach((r) => {
    const isActive = r.id === activeId;
    const circle = L.circle([r.lat, r.lon], {
      radius: r.radius_m || 16000,
      color: r.color,
      weight: isActive ? 3 : 1.5,
      fillColor: r.color,
      fillOpacity: isActive ? 0.28 : 0.13,
    }).addTo(zonesLayer);

    circle.on("click", (e) => {
      L.DomEvent.stopPropagation(e);
      state.emitSelection({ mode: "zone", region_id: r.id, lat: r.lat, lon: r.lon });
    });

    const icon = L.divIcon({
      className: "",
      html: `<div class="krishi-zone-pin ${isActive ? "is-active" : ""}" style="--pin-color:${r.color}">
               <span>${r.short_name}</span>
             </div>`,
      iconSize: [0, 0],
    });

    const marker = L.marker([r.lat, r.lon], { icon }).addTo(zonesLayer);
    marker.bindTooltip(
      `<strong>${r.short_name}</strong><br>${r.subtitle}<br>Soil: ${r.soil_type}`,
      { direction: "top", offset: [0, -12] }
    );
    marker.on("click", (e) => {
      L.DomEvent.stopPropagation(e);
      state.emitSelection({ mode: "zone", region_id: r.id, lat: r.lat, lon: r.lon });
    });
  });

  if (selLat != null && selLon != null) {
    if (isCustomPin) {
      L.circle([selLat, selLon], {
        radius: 3500,
        color: "#16a34a",
        weight: 2,
        dashArray: "5, 5",
        fillColor: "#16a34a",
        fillOpacity: 0.16,
      }).addTo(selectionLayer);
    }

    const plotIcon = L.divIcon({
      className: "",
      html: `<div class="krishi-plot-pin"></div>`,
      iconSize: [0, 0],
    });
    const plotMarker = L.marker([selLat, selLon], { icon: plotIcon, zIndexOffset: 1000 }).addTo(selectionLayer);
    const activeRegion = regions.find((r) => r.id === activeId);
    const popupHtml = isCustomPin
      ? `<strong>Selected Farm Plot</strong><br>Lat: ${selLat.toFixed(4)}, Lon: ${selLon.toFixed(4)}<br>Mapped Zone: ${activeRegion ? activeRegion.short_name : "Custom"}`
      : `<strong>${activeRegion ? activeRegion.short_name : "Selected Area"}</strong><br>${activeRegion ? activeRegion.subtitle : ""}`;
    plotMarker.bindPopup(popupHtml);

    if (state.lastFocusNonce !== focusNonce) {
      state.lastFocusNonce = focusNonce;
      map.flyTo([selLat, selLon], isCustomPin ? 10 : 9, { duration: 0.6 });
      plotMarker.openPopup();
    }
  } else if (state.lastFocusNonce !== focusNonce) {
    state.lastFocusNonce = focusNonce;
    map.flyTo(defaultCenter, defaultZoom, { duration: 0.6 });
  }

  map.invalidateSize({ pan: false });
}

export default function(component) {
  const { data, setTriggerValue, parentElement } = component;
  const payload = data || {};
  const regions = payload.regions || [];
  const defaultCenter = payload.default_center || [13.05, 76.60];
  const defaultZoom = payload.default_zoom || 7;
  const activeId = payload.selected_region_id || null;
  const selLat = payload.selected_lat;
  const selLon = payload.selected_lon;
  const isCustomPin = Boolean(payload.is_custom_pin);
  const focusNonce = payload.focus_nonce || 0;

  const canvas = parentElement.querySelector("#krishi-map-canvas");
  const statusEl = parentElement.querySelector("#krishi-map-status");
  const resetBtn = parentElement.querySelector("#krishi-btn-reset");

  if (!canvas) {
    return;
  }

  if (statusEl) {
    if (selLat != null && selLon != null) {
      const activeRegion = regions.find((r) => r.id === activeId);
      const label = activeRegion ? activeRegion.short_name : "Custom Plot";
      statusEl.textContent = isCustomPin
        ? `Selected Plot (${selLat.toFixed(3)}°N, ${selLon.toFixed(3)}°E) → Nearest Zone: ${label}`
        : `Selected Area: ${label} (${selLat.toFixed(3)}°N, ${selLon.toFixed(3)}°E)`;
    } else {
      statusEl.textContent = "Click any zone or anywhere on the map to select your farm area";
    }
  }

  const emitSelection = (sel) => {
    setTriggerValue("selection", {
      ...sel,
      click_id: `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
    });
  };

  let cancelled = false;

  ensureLeafletLoaded()
    .then((L) => {
      if (cancelled || !canvas.isConnected) return;

      let state = canvas._krishiState;
      if (!state) {
        const initCenter = selLat != null && selLon != null ? [selLat, selLon] : defaultCenter;
        const initZoom = selLat != null && selLon != null ? (isCustomPin ? 10 : 9) : defaultZoom;

        const map = L.map(canvas, {
          center: initCenter,
          zoom: initZoom,
          zoomControl: true,
          scrollWheelZoom: true,
        });

        const osmLayer = L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
          maxZoom: 18,
          attribution: "&copy; OpenStreetMap contributors",
        });
        const satelliteLayer = L.tileLayer(
          "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
          {
            maxZoom: 18,
            attribution: "Tiles &copy; Esri",
          }
        );

        osmLayer.addTo(map);
        L.control.layers(
          { "Street Map": osmLayer, "Satellite View": satelliteLayer },
          {},
          { position: "topright" }
        ).addTo(map);

        const zonesLayer = L.layerGroup().addTo(map);
        const selectionLayer = L.layerGroup().addTo(map);

        state = {
          map,
          zonesLayer,
          selectionLayer,
          lastFocusNonce: focusNonce,
          emitSelection,
        };
        canvas._krishiState = state;

        map.on("click", (e) => {
          state.emitSelection({
            mode: "point",
            region_id: null,
            lat: Number(e.latlng.lat.toFixed(4)),
            lon: Number(e.latlng.lng.toFixed(4)),
          });
        });
      } else {
        // Refresh trigger callback reference on existing persistent map
        state.emitSelection = emitSelection;
      }

      if (resetBtn) {
        resetBtn.onclick = () => {
          state.map.flyTo(defaultCenter, defaultZoom, { duration: 0.6 });
        };
      }

      updateLeafletLayers(L, state, payload);
    })
    .catch(() => {
      if (cancelled || !canvas.isConnected) return;
      renderFallbackSvg(canvas, payload, emitSelection);
      if (resetBtn) {
        resetBtn.onclick = () => renderFallbackSvg(canvas, payload, emitSelection);
      }
    });

  // Note: Streamlit calls this returned cleanup only when the component unmounts,
  // while `data` updates re-invoke the default export on the same `canvas` element.
  return () => {
    cancelled = true;
    if (canvas._krishiState) {
      canvas._krishiState.map.remove();
      delete canvas._krishiState;
    }
  };
}
"""

_karnataka_map_component = v2.component(
    "karnataka_plot_map",
    html=_MAP_HTML,
    css=_MAP_CSS,
    js=_MAP_JS,
    isolate_styles=False,
)


def render_plot_map(
    *,
    regions: list[dict],
    default_center: tuple[float, float],
    default_zoom: int,
    selected_region_id: str | None,
    selected_lat: float | None,
    selected_lon: float | None,
    is_custom_pin: bool,
    focus_nonce: int,
    key: str = "plot_region_map",
):
    """Renders the interactive map and returns the latest click selection (if any)."""
    payload = {
        "regions": [
            {
                "id": r["id"],
                "short_name": r["short_name"],
                "subtitle": r["subtitle"],
                "soil_type": r["soil_type"],
                "lat": r["lat"],
                "lon": r["lon"],
                "radius_m": r["radius_m"],
                "color": r["color"],
            }
            for r in regions
        ],
        "default_center": list(default_center),
        "default_zoom": default_zoom,
        "selected_region_id": selected_region_id,
        "selected_lat": selected_lat,
        "selected_lon": selected_lon,
        "is_custom_pin": is_custom_pin,
        "focus_nonce": focus_nonce,
    }
    return _karnataka_map_component(
        key=key,
        data=payload,
        on_selection_change=lambda: None,
    )
