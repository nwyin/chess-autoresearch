const BUNDLE_ASSETS = (() => {
  try {
    const el = document.getElementById("bundle-assets");
    return el ? JSON.parse(el.textContent || "{}") : {};
  } catch {
    return {};
  }
})();

function assetUrl(name) {
  const pre = document.querySelector(`link[rel="preload"][data-preload="${name}"]`);
  if (pre && pre.href) return pre.href;
  if (BUNDLE_ASSETS[name]) return BUNDLE_ASSETS[name];
  return new URL("./" + name, import.meta.url).href;
}

const jsonPromiseCache = new Map();
function loadJsonAsset(name) {
  if (!jsonPromiseCache.has(name)) {
    jsonPromiseCache.set(
      name,
      fetch(assetUrl(name), { credentials: "same-origin" }).then((res) => {
        if (!res.ok) throw new Error(`Failed to fetch ${name}: HTTP ${res.status}`);
        return res.json();
      })
    );
  }
  return jsonPromiseCache.get(name);
}

const SERIES_PALETTE = [
  "#0f766e",
  "#2563eb",
  "#dc2626",
  "#d97706",
  "#7c3aed",
  "#db2777",
  "#4d7c0f",
  "#475569",
];

const AXES = {
  wall: { field: "wall_min", name: "Wall Clock", label: "WALL CLOCK (MINUTES)", tick: (n) => `${n}m` },
  tokens: { field: "cum_tokens", name: "Cumulative Tokens", label: "CUMULATIVE TOKENS", tick: fmtTokens },
  cost: { field: "cum_cost_usd", name: "Cumulative Cost", label: "CUMULATIVE COST ($)", tick: (n) => `$${n}` },
};

const UI_STORAGE_KEY = "chess_ar_static_viewer_v1";

const state = {
  view: "compare",
  selectedSession: null,
  selectedRun: null,
  xaxis: "wall",
  curveMode: "frontier",
  harnessFilter: "all",
  familyFilter: "all",
  hiddenSessions: new Set(),
  spotlightSession: null,
  stateData: null,
  compareData: null,
  metricsCache: new Map(),
  cacheCache: new Map(),
  fetchSeq: 0,
  metricsSeq: 0,
  cacheSeq: 0,
};

const el = (id) => document.getElementById(id);

function saveUiPrefs() {
  try {
    window.sessionStorage.setItem(
      UI_STORAGE_KEY,
      JSON.stringify({
        view: state.view,
        selectedSession: state.selectedSession,
        selectedRun: state.selectedRun,
        xaxis: state.xaxis,
        curveMode: state.curveMode,
        harnessFilter: state.harnessFilter,
        familyFilter: state.familyFilter,
      })
    );
  } catch {
    // Ignore storage unavailability.
  }
}

function restoreUiPrefs() {
  try {
    const params = new URLSearchParams(window.location.search);
    const qpSess = params.get("session");
    const qpRun = params.get("run");
    if (qpSess) {
      state.view = "session";
      state.selectedSession = qpSess;
      if (qpRun) state.selectedRun = qpRun;
      return;
    }
    const raw = window.sessionStorage.getItem(UI_STORAGE_KEY);
    if (!raw) return;
    const p = JSON.parse(raw);
    if (!p || typeof p !== "object") return;
    if (p.view === "compare" || p.view === "session") state.view = p.view;
    if (typeof p.selectedSession === "string" && p.selectedSession) state.selectedSession = p.selectedSession;
    if (typeof p.selectedRun === "string" && p.selectedRun) state.selectedRun = p.selectedRun;
    if (p.xaxis && AXES[p.xaxis]) state.xaxis = p.xaxis;
    if (p.curveMode === "frontier" || p.curveMode === "runs") state.curveMode = p.curveMode;
    if (typeof p.harnessFilter === "string" && p.harnessFilter) state.harnessFilter = p.harnessFilter;
    if (typeof p.familyFilter === "string" && p.familyFilter) state.familyFilter = p.familyFilter;
  } catch {
    // Ignore malformed storage.
  }
}

function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function fmtDur(seconds) {
  if (seconds == null || !Number.isFinite(seconds)) return "—";
  const s = Math.max(0, Math.round(seconds));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const rem = s % 60;
  if (h > 0) return `${h}h ${String(m).padStart(2, "0")}m`;
  return `${m}m ${String(rem).padStart(2, "0")}s`;
}

function fmtTokens(n) {
  if (!Number.isFinite(n)) return "—";
  if (n >= 1e6) return `${Number((n / 1e6).toFixed(2))}M`;
  if (n >= 1e3) return `${Number((n / 1e3).toFixed(1))}K`;
  return String(n);
}

function fmtNum(v, digits = 1) {
  return typeof v === "number" && Number.isFinite(v) ? v.toFixed(digits) : "—";
}

function setAxisMode(xaxis) {
  state.xaxis = xaxis;
  document.querySelectorAll("[data-xaxis]").forEach((b) => {
    b.setAttribute("aria-pressed", String(b.dataset.xaxis === xaxis));
  });
  saveUiPrefs();
  if (state.view === "compare" && state.compareData) renderCompareView(state.compareData);
  if (state.view === "session" && state.stateData) renderChart(state.stateData);
}

function setCurveMode(mode) {
  state.curveMode = mode;
  document.querySelectorAll("[data-curve-mode]").forEach((b) => {
    b.setAttribute("aria-pressed", String(b.dataset.curveMode === mode));
  });
  saveUiPrefs();
  if (state.compareData) renderCompareChart(state.compareData);
}

function applyViewVisibility() {
  const isCompare = state.view === "compare";
  el("compare-view").style.display = isCompare ? "" : "none";
  el("session-view").style.display = isCompare ? "none" : "";
  el("session-select").style.display = isCompare ? "none" : "";
  if (isCompare) el("transcript-link").style.display = "none";
  document.querySelectorAll("[data-view]").forEach((b) => {
    b.setAttribute("aria-pressed", String(b.dataset.view === state.view));
  });
}

function setView(nextView, forceFetch) {
  state.view = nextView;
  applyViewVisibility();
  saveUiPrefs();
  if (nextView === "compare") {
    if (state.compareData) renderCompareView(state.compareData);
    if (forceFetch || !state.compareData) refreshState();
  } else {
    if (state.stateData) {
      renderHeader(state.stateData);
      renderKpis(state.stateData);
      renderChart(state.stateData);
      renderRunsTable(state.stateData);
    }
    if (forceFetch || !state.stateData) refreshState();
  }
}

function openSession(sessionName, runId) {
  state.selectedSession = sessionName;
  state.selectedRun = runId || null;
  state.spotlightSession = null;
  saveUiPrefs();
  setView("session", true);
}

function visibleTrajectories(data) {
  const all = (data && data.trajectories) || [];
  return all.filter(
    (t) =>
      (state.harnessFilter === "all" || t.harness === state.harnessFilter) &&
      (state.familyFilter === "all" || t.family === state.familyFilter)
  );
}

function computeNiceX(maxValue, capMin) {
  let xMax = maxValue || 1;
  if (state.xaxis === "wall") {
    xMax = Math.max(5, maxValue);
    if (capMin > 0 && capMin <= Math.max(15, maxValue * 2.5)) xMax = Math.max(xMax, capMin);
  }
  const targetStep = xMax / 6;
  const magnitude = 10 ** Math.floor(Math.log10(Math.max(1e-9, targetStep)));
  const multiples = state.xaxis === "wall" ? [1, 2, 3, 5, 10] : [1, 2, 5, 10];
  let step = magnitude * (multiples.find((n) => n * magnitude >= targetStep) || 10);
  if (state.xaxis === "tokens") step = Math.max(1, step);
  const xTicks = Math.max(1, Math.ceil(xMax / step));
  return { xMax: xTicks * step, step, xTicks };
}

function computeYRange(ladder, _elos, bounds) {
  let dataMin = 0;
  let dataMax = 450;
  for (const lo of bounds.los) dataMin = Math.min(dataMin, lo);
  for (const hi of bounds.his) dataMax = Math.max(dataMax, hi);
  const ratings = (ladder && ladder.ratings) || {};
  const rungs = Object.entries(ratings)
    .map(([name, elo]) => ({ name, elo: Number(elo) }))
    .filter((x) => Number.isFinite(x.elo))
    .sort((a, b) => a.elo - b.elo);
  const yTopTarget = Math.max(dataMax + 120, 450);
  const visibleRungs = rungs.filter((r) => r.elo <= yTopTarget + 180 && r.elo >= dataMin - 80);
  for (const vr of visibleRungs) {
    dataMax = Math.max(dataMax, vr.elo + 40);
    dataMin = Math.min(dataMin, vr.elo - 40);
  }
  const yMin = Math.floor(Math.min(-50, dataMin - 30) / 50) * 50;
  const yMax = Math.ceil(Math.max(yTopTarget, dataMax) / 100) * 100;
  return { yMin, yMax, visibleRungs };
}

function renderGridAndRungs(W, H, pad, axis, xInfo, yInfo) {
  const pw = W - pad.left - pad.right;
  const ph = H - pad.top - pad.bottom;
  const xScale = (v) => pad.left + (Math.max(0, v) / xInfo.xMax) * pw;
  const yScale = (e) => pad.top + ph - ((e - yInfo.yMin) / Math.max(1, yInfo.yMax - yInfo.yMin)) * ph;

  let out = "";
  const ySpan = yInfo.yMax - yInfo.yMin;
  const yStep = ySpan <= 800 ? 100 : (ySpan <= 1600 ? 200 : 400);
  const firstTick = Math.ceil(yInfo.yMin / yStep) * yStep;
  for (let yv = firstTick; yv <= yInfo.yMax; yv += yStep) {
    const yy = yScale(yv).toFixed(1);
    out += `<line x1="${pad.left}" y1="${yy}" x2="${W - pad.right}" y2="${yy}" stroke="var(--ar-subtle)" stroke-width="1"/>`;
    out += `<text x="${pad.left - 8}" y="${Number(yy) + 4}" text-anchor="end" fill="var(--ar-muted)" font-family="var(--ar-mono)" font-size="11">${yv}</text>`;
  }

  for (let i = 0; i <= xInfo.xTicks; i++) {
    const xv = Number((i * xInfo.step).toFixed(4));
    const xx = xScale(xv).toFixed(1);
    out += `<line x1="${xx}" y1="${pad.top}" x2="${xx}" y2="${pad.top + ph}" stroke="var(--ar-grid-sub)" stroke-width="1"/>`;
    out += `<text x="${xx}" y="${pad.top + ph + 18}" text-anchor="middle" fill="var(--ar-muted)" font-family="var(--ar-mono)" font-size="11">${axis.tick(xv)}</text>`;
  }

  out += `<text x="${pad.left + pw / 2}" y="${H - 4}" text-anchor="middle" fill="var(--ar-muted)" font-size="11" font-family="var(--ar-mono)">${axis.label}</text>`;
  out += `<line x1="${pad.left}" y1="${pad.top}" x2="${pad.left}" y2="${pad.top + ph}" stroke="var(--ar-axis)" stroke-width="1"/>`;
  out += `<line x1="${pad.left}" y1="${pad.top + ph}" x2="${W - pad.right}" y2="${pad.top + ph}" stroke="var(--ar-axis)" stroke-width="1"/>`;

  let lastLabelY = -999;
  for (const r of yInfo.visibleRungs) {
    const yy = yScale(r.elo);
    out += `<line x1="${pad.left}" y1="${yy.toFixed(1)}" x2="${W - pad.right}" y2="${yy.toFixed(1)}" stroke="var(--ar-rung)" stroke-dasharray="4 4" stroke-width="1"/>`;
    let labelY = yy + 3.5;
    if (Math.abs(labelY - lastLabelY) < 12) labelY = lastLabelY - 12;
    lastLabelY = labelY;
    out += `<text x="${W - pad.right + 6}" y="${labelY.toFixed(1)}" fill="var(--ar-muted)" font-family="var(--ar-mono)" font-size="10.5">${esc(r.name)} (${Math.round(r.elo)})</text>`;
  }
  return { out, xScale, yScale, pw, ph };
}

function renderCompareHeader(data) {
  const trajs = data.trajectories || [];
  const pill = el("status-pill");
  const pillText = el("status-text");
  pill.className = "pill done";
  pillText.textContent = "COMPARE";
  el("model-meta").textContent = `${trajs.length} hardened trajectories · 30m/3m L4`;
}

function renderCompareKpis(data) {
  const trajs = visibleTrajectories(data);
  const verified = trajs.filter((t) => typeof t.verified_elo === "number");
  if (verified.length > 0) {
    const top = verified[0];
    el("cmp-kpi-best").textContent = top.verified_elo.toFixed(1);
    const ci = Array.isArray(top.verified_elo_ci95)
      ? ` [${top.verified_elo_ci95[0].toFixed(0)}, ${top.verified_elo_ci95[1].toFixed(0)}]`
      : "";
    el("cmp-kpi-best-sub").textContent = `${top.short_model} (${top.harness})${ci}`;
  } else {
    el("cmp-kpi-best").textContent = "—";
    el("cmp-kpi-best-sub").textContent = "no verified trajectories";
  }

  const byHarness = {};
  for (const t of trajs) byHarness[t.harness] = (byHarness[t.harness] || 0) + 1;
  const harnessTxt = Object.entries(byHarness).map(([k, v]) => `${v} ${k}`).join(" · ") || "none";
  el("cmp-kpi-count").textContent = String(trajs.length);
  el("cmp-kpi-count-sub").textContent = harnessTxt;

  const totalRuns = trajs.reduce((acc, t) => acc + Number(t.runs_count || 0), 0);
  const evalRuns = trajs.reduce((acc, t) => acc + Number(t.evaluated_count || 0), 0);
  el("cmp-kpi-runs").textContent = String(totalRuns);
  el("cmp-kpi-runs-sub").textContent = `${evalRuns} evaluated`;

  const totalCost = trajs.reduce((acc, t) => acc + Number(t.cost_usd || 0), 0);
  const totalTok = trajs.reduce((acc, t) => acc + Number(t.total_tokens || 0), 0);
  const totalCacheRead = trajs.reduce((acc, t) => acc + Number(t.cache?.cache_read_tokens || 0), 0);
  const totalPromptTok = trajs.reduce((acc, t) => acc + Number(t.cache?.prompt_tokens || 0), 0);
  const cacheTxt = totalPromptTok > 0
    ? ` · ${(100 * totalCacheRead / totalPromptTok).toFixed(1)}% cache hit`
    : "";
  el("cmp-kpi-cost").textContent = `$${totalCost.toFixed(2)}`;
  el("cmp-kpi-cost-sub").textContent = `${fmtTokens(totalTok)} tok${cacheTxt}`;
}

const FAMILY_LABELS = { gpt6: "GPT-6", gem4: "Gemini 4", deepseek: "DeepSeek" };

function renderCompareFamilyControls(data) {
  const all = (data && data.trajectories) || [];
  const families = Array.from(new Set(all.map((t) => t.family))).filter(Boolean);
  const box = el("compare-family-switch");
  if (!box || families.length <= 1) {
    if (box) box.style.display = "none";
    if (state.familyFilter !== "all") state.familyFilter = "all";
    return;
  }
  box.style.display = "inline-flex";
  const opts = ["all", ...families];
  box.innerHTML = opts.map((f) => (
    `<button type="button" data-family-filter="${esc(f)}" aria-pressed="${state.familyFilter === f}">${f === "all" ? "All models" : esc(FAMILY_LABELS[f] || f)}</button>`
  )).join("");
  box.querySelectorAll("[data-family-filter]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.familyFilter = btn.getAttribute("data-family-filter") || "all";
      saveUiPrefs();
      renderCompareView(state.compareData);
    });
  });
}

function renderCompareHarnessControls(data) {
  const all = (data && data.trajectories) || [];
  const harnesses = Array.from(new Set(all.map((t) => t.harness))).filter(Boolean);
  const box = el("compare-harness-switch");
  if (harnesses.length <= 1) {
    box.style.display = "none";
    if (state.harnessFilter !== "all") state.harnessFilter = "all";
    return;
  }
  box.style.display = "inline-flex";
  const opts = ["all", ...harnesses];
  box.innerHTML = opts.map((h) => (
    `<button type="button" data-harness-filter="${esc(h)}" aria-pressed="${state.harnessFilter === h}">${h === "all" ? "All" : esc(h)}</button>`
  )).join("");
  box.querySelectorAll("[data-harness-filter]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.harnessFilter = btn.getAttribute("data-harness-filter") || "all";
      saveUiPrefs();
      renderCompareView(state.compareData);
    });
  });
}

function updateSpotlightStyling() {
  const spot = state.spotlightSession;
  document.querySelectorAll("#compare-chart g[data-series]").forEach((g) => {
    const s = g.getAttribute("data-series");
    const isMatch = !spot || spot === s;
    g.style.opacity = isMatch ? "1" : "0.16";
  });
  document.querySelectorAll("#compare-legend .series-chip").forEach((chip) => {
    chip.classList.toggle("spotlit", spot === chip.getAttribute("data-session"));
  });
  document.querySelectorAll("#compare-tbody tr[data-session]").forEach((tr) => {
    tr.classList.toggle("spotlit", spot === tr.getAttribute("data-session"));
  });
}

function renderCompareChart(data) {
  const svg = el("compare-chart");
  const axis = AXES[state.xaxis];
  const title = `All Trajectories · ${axis.name} vs. Elo`;
  el("compare-chart-title").textContent = title;
  svg.setAttribute("aria-label", title);
  el("compare-tooltip").style.display = "none";

  const all = (data.trajectories || []).map((t, idx) => ({
    ...t,
    color: SERIES_PALETTE[idx % SERIES_PALETTE.length],
  }));
  const filtered = all.filter(
    (t) =>
      (state.harnessFilter === "all" || t.harness === state.harnessFilter) &&
      (state.familyFilter === "all" || t.family === state.familyFilter)
  );
  const modelCounts = {};
  for (const t of filtered) modelCounts[t.short_model] = (modelCounts[t.short_model] || 0) + 1;

  const legendEl = el("compare-legend");
  legendEl.innerHTML = filtered.map((t) => {
    const isOff = state.hiddenSessions.has(t.session_name);
    const eloTxt = typeof t.verified_elo === "number"
      ? t.verified_elo.toFixed(0)
      : (typeof t.best_elo === "number" ? `${t.best_elo.toFixed(0)}*` : "—");
    const dupSuffix = modelCounts[t.short_model] > 1 ? ` · ${t.session_name.slice(9, 15)}` : "";
    const badgeHtml = t.model_badge ? `<span class="harness-pill">${esc(t.model_badge)}</span>` : "";
    return `
      <span class="series-chip${isOff ? " off" : ""}" data-session="${esc(t.session_name)}" title="${esc(t.session_name)}">
        <span class="series-dot" style="background:${t.color};"></span>
        <span>${esc(t.short_model)}${esc(dupSuffix)}</span>
        ${badgeHtml}
        <span class="harness-pill">${esc(t.harness)}</span>
        <strong>${eloTxt}</strong>
      </span>
    `;
  }).join("");

  legendEl.querySelectorAll(".series-chip").forEach((chip) => {
    const sname = chip.getAttribute("data-session");
    chip.addEventListener("click", () => {
      if (state.hiddenSessions.has(sname)) state.hiddenSessions.delete(sname);
      else state.hiddenSessions.add(sname);
      renderCompareChart(state.compareData);
    });
    chip.addEventListener("mouseenter", () => {
      state.spotlightSession = sname;
      updateSpotlightStyling();
    });
    chip.addEventListener("mouseleave", () => {
      state.spotlightSession = null;
      updateSpotlightStyling();
    });
  });

  const active = filtered.filter((t) => !state.hiddenSessions.has(t.session_name));
  const W = 880, H = 390;
  const pad = { left: 56, right: 112, top: 20, bottom: 42 };

  let maxXVal = 0;
  let maxCapMin = 0;
  const los = [];
  const his = [];
  for (const t of active) {
    if (state.xaxis === "wall" && t.outer_seconds_cap) {
      maxCapMin = Math.max(maxCapMin, t.outer_seconds_cap / 60);
    }
    for (const p of t.points || []) {
      const xv = p[axis.field];
      if (Number.isFinite(xv)) maxXVal = Math.max(maxXVal, xv);
      if (Number.isFinite(p.elo)) {
        const ci = p.elo_ci95;
        los.push(Array.isArray(ci) ? ci[0] : p.elo - 40);
        his.push(Array.isArray(ci) ? ci[1] : p.elo + 40);
      }
    }
  }

  const xInfo = computeNiceX(maxXVal, maxCapMin);
  const yInfo = computeYRange(data.ladder, [], { los, his });
  const frame = renderGridAndRungs(W, H, pad, axis, xInfo, yInfo);
  let out = frame.out;
  const { xScale, yScale, pw, ph } = frame;

  const pointLookup = new Map();
  let anyPoints = false;

  for (const t of active) {
    const pts = (t.points || []).filter((p) => Number.isFinite(p[axis.field]) && Number.isFinite(p.elo));
    if (pts.length === 0) continue;
    anyPoints = true;

    let groupOut = `<g data-series="${esc(t.session_name)}">`;
    if (state.curveMode === "runs" && pts.length > 1) {
      const rawPoly = pts.map((p) => `${xScale(p[axis.field]).toFixed(1)},${yScale(p.elo).toFixed(1)}`).join(" ");
      groupOut += `<polyline fill="none" stroke="${t.color}" stroke-width="1.35" stroke-opacity="0.4" points="${rawPoly}"/>`;
    }

    let pathD = "";
    let prevX = null;
    let prevY = null;
    for (const p of pts) {
      const x = xScale(p[axis.field]);
      const bestVal = p.best_elo_so_far != null ? p.best_elo_so_far : p.elo;
      const y = yScale(bestVal);
      if (prevX == null) pathD += `M ${x.toFixed(1)} ${y.toFixed(1)}`;
      else pathD += ` L ${x.toFixed(1)} ${prevY.toFixed(1)} L ${x.toFixed(1)} ${y.toFixed(1)}`;
      prevX = x;
      prevY = y;
    }
    groupOut += `<path d="${pathD}" fill="none" stroke="${t.color}" stroke-width="2.3" stroke-linejoin="round"/>`;

    const lastIdx = pts.length - 1;
    for (let i = 0; i < pts.length; i++) {
      const p = pts[i];
      const showDot = state.curveMode === "runs" || p.is_best || i === lastIdx;
      if (!showDot) continue;
      const cx = xScale(p[axis.field]);
      const yVal = state.curveMode === "runs" ? p.elo : (p.best_elo_so_far != null ? p.best_elo_so_far : p.elo);
      const cy = yScale(yVal);
      const radius = p.is_best ? 4.8 : (i === lastIdx ? 4.4 : 3.5);
      const pid = `${t.session_name}::${p.run_id}`;
      pointLookup.set(pid, { traj: t, pt: p });
      if (i === lastIdx) {
        groupOut += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${radius + 2.5}" fill="none" stroke="${t.color}" stroke-opacity="0.45" stroke-width="1.3"/>`;
      }
      groupOut += `<circle class="cmp-pt" data-pid="${esc(pid)}" cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${radius}" fill="${t.color}" stroke="var(--ar-card)" stroke-width="1.4" style="cursor:pointer;"/>`;
    }
    groupOut += `</g>`;
    out += groupOut;
  }

  if (!anyPoints) {
    out += `<text x="${pad.left + pw / 2}" y="${pad.top + ph / 2}" text-anchor="middle" fill="var(--ar-muted)" font-size="13">${active.length ? `No evaluated points with ${axis.name.toLowerCase()} yet.` : "All trajectories hidden — click a legend chip to show."}</text>`;
  }

  svg.innerHTML = out;
  updateSpotlightStyling();

  const tip = el("compare-tooltip");
  const wrap = el("compare-chart-wrap");
  svg.querySelectorAll(".cmp-pt").forEach((node) => {
    node.addEventListener("mouseenter", () => {
      const rec = pointLookup.get(node.getAttribute("data-pid"));
      if (!rec) return;
      const { traj: t, pt: p } = rec;
      state.spotlightSession = t.session_name;
      updateSpotlightStyling();
      const ci = Array.isArray(p.elo_ci95) && p.elo_ci95.length === 2
        ? `[${p.elo_ci95[0].toFixed(0)}, ${p.elo_ci95[1].toFixed(0)}]` : "—";
      tip.innerHTML = `
        <div><strong style="color:${t.color};">●</strong> <strong>${esc(t.short_model)}</strong> (${esc(t.harness)})</div>
        <div>${esc(p.tag && p.tag !== p.run_id ? `${p.tag} · ` : "")}${esc(p.run_id)}</div>
        <div>Wall Clock: ${Number.isFinite(p.wall_min) ? `${p.wall_min.toFixed(2)}m` : "—"}</div>
        <div>Tokens: ${fmtTokens(p.cum_tokens)} · Cost: ${Number.isFinite(p.cum_cost_usd) ? `$${p.cum_cost_usd.toFixed(3)}` : "—"}</div>
        <div>Run Elo: ${fmtNum(p.elo)} ${ci}</div>
        <div>Frontier Elo: ${fmtNum(p.best_elo_so_far)}</div>
      `;
      tip.style.display = "block";
      const rect = wrap.getBoundingClientRect();
      const ptRect = node.getBoundingClientRect();
      const left = Math.min(rect.width - 235, Math.max(8, ptRect.left - rect.left + 12));
      const top = Math.max(8, ptRect.top - rect.top - 10);
      tip.style.left = `${left}px`;
      tip.style.top = `${top}px`;
    });
    node.addEventListener("mouseleave", () => {
      tip.style.display = "none";
      state.spotlightSession = null;
      updateSpotlightStyling();
    });
    node.addEventListener("click", () => {
      const rec = pointLookup.get(node.getAttribute("data-pid"));
      if (rec) openSession(rec.traj.session_name, rec.pt.run_id);
    });
  });
}

function renderCompareTable(data) {
  const tbody = el("compare-tbody");
  const trajs = visibleTrajectories(data).map((t) => {
    const idx = (data.trajectories || []).indexOf(t);
    return { ...t, color: SERIES_PALETTE[(idx >= 0 ? idx : 0) % SERIES_PALETTE.length] };
  });

  if (trajs.length === 0) {
    tbody.innerHTML = `<tr><td colspan="12" class="empty-msg">No trajectories match filter.</td></tr>`;
    return;
  }

  tbody.innerHTML = trajs.map((t) => {
    let auditBadge = `<span class="badge">—</span>`;
    if (t.audit_passed === true) auditBadge = `<span class="badge best">PASS</span>`;
    else if (t.audit_passed === false) auditBadge = `<span class="badge" style="color:var(--ar-danger);border-color:var(--ar-danger-border);background:var(--ar-danger-bg);">FAIL</span>`;

    let verTxt = "—";
    if (typeof t.verified_elo === "number") {
      const ci = Array.isArray(t.verified_elo_ci95) && t.verified_elo_ci95.length === 2
        ? ` <span style="color:var(--ar-muted)">[${t.verified_elo_ci95[0].toFixed(0)}, ${t.verified_elo_ci95[1].toFixed(0)}]</span>`
        : "";
      verTxt = `<strong>${t.verified_elo.toFixed(1)}</strong>${ci}`;
    }

    const bestTxt = typeof t.best_elo === "number" ? t.best_elo.toFixed(1) : "—";
    const paramsTxt = t.param_count != null ? fmtTokens(t.param_count) : "—";
    const c = t.cache || {};
    const cacheNotes = [];
    if (c.cache_busts > 0) cacheNotes.push(`${c.cache_busts} bust`);
    if (c.ttl_misses > 0) cacheNotes.push(`${c.ttl_misses} ttl`);
    if (c.compactions > 0) cacheNotes.push(`${c.compactions} compact`);
    if (c.context_edits > 0) cacheNotes.push(`${c.context_edits} ctx`);
    const cacheCell = typeof c.cache_hit_pct === "number"
      ? `<strong>${c.cache_hit_pct.toFixed(1)}%</strong>${cacheNotes.length ? `<span class="sub-id">${esc(cacheNotes.join(" · "))}</span>` : ""}`
      : "—";
    const trCell = t.has_transcript && t.transcript_url
      ? `<a href="${esc(t.transcript_url)}" target="_blank" rel="noopener">HTML ↗</a>`
      : "—";

    const modelLabel = t.model_badge ? `${t.short_model} (${t.model})` : t.model;
    const familyBadge = t.family ? ` <span class="badge">${esc(FAMILY_LABELS[t.family] || t.family)}</span>` : "";
    return `
      <tr data-session="${esc(t.session_name)}">
        <td class="tag-cell"><span class="series-dot" style="background:${t.color};margin-right:6px;"></span>${esc(modelLabel)}${familyBadge}<span class="sub-id">${esc(t.session_name)}</span></td>
        <td><span class="badge">${esc(t.harness)}</span></td>
        <td>${auditBadge}</td>
        <td>${verTxt}</td>
        <td>${bestTxt}</td>
        <td>${t.evaluated_count}/${t.runs_count}</td>
        <td>${paramsTxt}</td>
        <td>${fmtDur(t.elapsed_s)}</td>
        <td>${fmtTokens(t.total_tokens)}</td>
        <td>${cacheCell}</td>
        <td>$${Number(t.cost_usd || 0).toFixed(2)}</td>
        <td>${trCell}</td>
      </tr>
    `;
  }).join("");

  tbody.querySelectorAll("tr[data-session]").forEach((tr) => {
    const sname = tr.getAttribute("data-session");
    tr.addEventListener("mouseenter", () => {
      state.spotlightSession = sname;
      updateSpotlightStyling();
    });
    tr.addEventListener("mouseleave", () => {
      state.spotlightSession = null;
      updateSpotlightStyling();
    });
    tr.addEventListener("click", (ev) => {
      if (ev.target && ev.target.closest("a")) return;
      if (sname) openSession(sname, null);
    });
  });
  updateSpotlightStyling();
}

function renderCompareView(data) {
  renderCompareHeader(data);
  renderCompareFamilyControls(data);
  renderCompareHarnessControls(data);
  renderCompareKpis(data);
  renderCompareChart(data);
  renderCompareTable(data);
}

function renderHeader(data) {
  const sess = data.session;
  const sessions = data.sessions || [];
  const sel = el("session-select");

  const nextNamesSig = sessions.map((s) => s.session_name).join("|");
  if ((sel.dataset.namesSig || "") !== nextNamesSig || sel.options.length === 0) {
    sel.innerHTML = "";
    sel.dataset.namesSig = nextNamesSig;
    for (const s of sessions) {
      const opt = document.createElement("option");
      opt.value = s.session_name;
      const bestTxt = s.best_elo != null ? ` · ${s.best_elo.toFixed(0)} Elo` : "";
      opt.textContent = `${s.session_name} [${s.status}]${bestTxt}`;
      sel.appendChild(opt);
    }
  }
  if (data.active_session && sel.value !== data.active_session) {
    sel.value = data.active_session;
  }
  if (state.view !== "session") return;

  const pill = el("status-pill");
  const pillText = el("status-text");
  pill.className = "pill";
  if (!sess) {
    pillText.textContent = "EMPTY";
    el("model-meta").textContent = "No session selected";
    el("transcript-link").style.display = "none";
    return;
  }

  if (sess.status === "done") {
    pill.classList.add("done");
    pillText.textContent = "DONE";
  } else {
    pill.classList.add("stopped");
    pillText.textContent = String(sess.status || "UNKNOWN").toUpperCase();
  }

  const modelStr = sess.model_badge ? `${sess.short_model} (${sess.model})` : (sess.model || "unknown");
  const parts = [modelStr];
  if (sess.family) parts.push(`family:${sess.family}`);
  if (sess.harness) parts.push(`harness:${sess.harness}`);
  if (sess.thinking) parts.push(`thinking:${sess.thinking}`);
  if (sess.audit_passed === true) parts.push("audit:PASS");
  if (sess.audit_passed === false) parts.push("audit:FAIL");
  el("model-meta").textContent = parts.join(" · ");

  const trLink = el("transcript-link");
  if (sess.has_transcript && sess.transcript_url) {
    trLink.href = sess.transcript_url;
    trLink.style.display = "inline-flex";
  } else {
    trLink.style.display = "none";
  }
}

function renderKpis(data) {
  const sess = data.session;
  if (!sess) return;

  const runs = sess.runs || [];
  let bestRun = null;
  for (const r of runs) {
    if (r.eval && typeof r.eval.elo === "number") {
      if (!bestRun || r.eval.elo > bestRun.eval.elo) bestRun = r;
    }
  }

  if (bestRun) {
    el("kpi-best-elo").textContent = bestRun.eval.elo.toFixed(1);
    const ci = bestRun.eval.elo_ci95;
    const ciTxt = Array.isArray(ci) ? `[${ci[0].toFixed(0)}, ${ci[1].toFixed(0)}]` : "";
    const ind = Number.isFinite(sess.verified_elo) ? ` · verified ${sess.verified_elo.toFixed(1)}` : "";
    el("kpi-best-sub").textContent = `${bestRun.tag} ${ciTxt}${ind}`;
  } else {
    el("kpi-best-elo").textContent = "—";
    el("kpi-best-sub").textContent = "no evaluated runs";
  }

  el("kpi-wall").textContent = fmtDur(sess.elapsed_s);
  el("kpi-wall-sub").textContent = sess.outer_seconds_cap ? `cap ${fmtDur(sess.outer_seconds_cap)}` : "elapsed";

  el("kpi-runs").textContent = String(sess.runs_count ?? runs.length);
  el("kpi-runs-sub").textContent = `${sess.evaluated_count} evaluated`;

  el("kpi-activity").textContent = sess.current_activity || "done";
  const guardTxt = sess.guard_blocks > 0 ? ` · ${sess.guard_blocks} guard block` : "";
  el("kpi-activity-sub").textContent = `${sess.rounds || 0} rounds · ${sess.total_tool_calls || 0} tools${guardTxt}`;

  const cost = Number(sess.cost_usd || 0);
  const totalTok = (sess.tokens && sess.tokens.totalTokens) || 0;
  el("kpi-cost").textContent = `$${cost.toFixed(3)}`;
  el("kpi-cost-sub").textContent = `${fmtTokens(totalTok)} tokens`;

  const cs = sess.cache;
  if (!cs || typeof cs.cache_hit_pct !== "number") {
    el("kpi-cache").textContent = "—";
    el("kpi-cache-sub").textContent = "no cache events";
  } else {
    el("kpi-cache").textContent = `${cs.cache_hit_pct.toFixed(1)}%`;
    const notes = [`${fmtTokens(cs.cache_read_tokens)} read`, `${fmtTokens(cs.uncached_input_tokens)} miss`];
    if (cs.cache_busts > 0) notes.push(`${cs.cache_busts} bust`);
    if (cs.ttl_misses > 0) notes.push(`${cs.ttl_misses} ttl`);
    if (cs.compactions > 0) notes.push(`${cs.compactions} compact`);
    if (cs.context_edits > 0) notes.push(`${cs.context_edits} ctx`);
    el("kpi-cache-sub").textContent = notes.join(" · ");
  }
}

function renderCacheTimeline(cacheData) {
  const card = el("cache-card");
  const turns = (cacheData && cacheData.turns) || [];
  if (!cacheData || turns.length === 0) {
    card.style.display = "none";
    return;
  }
  card.style.display = "";
  const cs = cacheData.cache_summary || {};
  const subParts = [`${turns.length} LLM calls`, `peak ${fmtTokens(cs.peak_ctx_tokens)} ctx`];
  if (cs.cache_busts > 0) subParts.push(`${cs.cache_busts} bust(s)`);
  if (cs.ttl_misses > 0) subParts.push(`${cs.ttl_misses} TTL miss(es)`);
  if (cs.compactions > 0) subParts.push(`${cs.compactions} compaction(s)`);
  if (cs.context_edits > 0) subParts.push(`${cs.context_edits} context edit(s)`);
  el("cache-chart-sub").textContent = subParts.join(" · ");

  const W = 880, H = 185;
  const pad = { left: 56, right: 24, top: 22, bottom: 28 };
  const pw = W - pad.left - pad.right;
  const ph = H - pad.top - pad.bottom;
  const maxCtx = Math.max(1000, ...turns.map((t) => Number(t.ctx_tokens || 0)));
  const targetYStep = maxCtx / 3;
  const mag = 10 ** Math.floor(Math.log10(Math.max(1, targetYStep)));
  const yStep = mag * ([1, 2, 5, 10].find((m) => m * mag >= targetYStep) || 10);
  const yMax = Math.ceil(maxCtx / yStep) * yStep;
  const sy = (v) => pad.top + ph - (Math.max(0, v) / Math.max(1, yMax)) * ph;

  let out = "";
  for (let yv = 0; yv <= yMax; yv += yStep) {
    const yy = sy(yv).toFixed(1);
    out += `<line x1="${pad.left}" y1="${yy}" x2="${W - pad.right}" y2="${yy}" stroke="var(--ar-subtle)" stroke-width="1"/>`;
    out += `<text x="${pad.left - 8}" y="${Number(yy) + 4}" text-anchor="end" fill="var(--ar-muted)" font-family="var(--ar-mono)" font-size="10.5">${fmtTokens(yv)}</text>`;
  }
  out += `<line x1="${pad.left}" y1="${pad.top}" x2="${pad.left}" y2="${pad.top + ph}" stroke="var(--ar-axis)" stroke-width="1"/>`;
  out += `<line x1="${pad.left}" y1="${pad.top + ph}" x2="${W - pad.right}" y2="${pad.top + ph}" stroke="var(--ar-axis)" stroke-width="1"/>`;

  const slotW = pw / turns.length;
  const barW = Math.max(1.5, Math.min(12, slotW * 0.78));
  const xOff = (slotW - barW) / 2;
  const byTurn = new Map();

  const xTickStep = Math.max(1, Math.ceil(turns.length / 8));
  for (let i = 0; i < turns.length; i++) {
    const t = turns[i];
    byTurn.set(String(t.turn), t);
    const x = pad.left + i * slotW + xOff;
    if (i % xTickStep === 0 || i === turns.length - 1) {
      const label = t.wall_min != null ? `${Math.round(t.wall_min)}m` : `T${t.turn}`;
      out += `<text x="${(x + barW / 2).toFixed(1)}" y="${pad.top + ph + 16}" text-anchor="middle" fill="var(--ar-muted)" font-family="var(--ar-mono)" font-size="10">${label}</text>`;
    }
    const cr = Number(t.cache_read || 0);
    const cw = Number(t.cache_write || 0);
    const ui = Number(t.uncached_in || 0);
    const y0 = pad.top + ph;
    const yCr = sy(cr);
    const yCw = sy(cr + cw);
    const yUi = sy(cr + cw + ui);

    if (cr > 0) out += `<rect x="${x.toFixed(1)}" y="${yCr.toFixed(1)}" width="${barW.toFixed(1)}" height="${Math.max(0.5, y0 - yCr).toFixed(1)}" fill="#0f766e"/>`;
    if (cw > 0) out += `<rect x="${x.toFixed(1)}" y="${yCw.toFixed(1)}" width="${barW.toFixed(1)}" height="${Math.max(0.5, yCr - yCw).toFixed(1)}" fill="#d97706"/>`;
    if (ui > 0) out += `<rect x="${x.toFixed(1)}" y="${yUi.toFixed(1)}" width="${barW.toFixed(1)}" height="${Math.max(0.5, yCw - yUi).toFixed(1)}" fill="#dc2626"/>`;

    const badgeMap = {
      cache_bust: { ch: "!", color: "#dc2626" },
      ttl_miss: { ch: "T", color: "#d97706" },
      post_compaction: { ch: "C", color: "#2563eb" },
      post_context_edit: { ch: "E", color: "#7c3aed" },
    };
    const flag = badgeMap[t.interaction];
    if (flag) {
      out += `<text x="${(x + barW / 2).toFixed(1)}" y="${Math.max(11, yUi - 4).toFixed(1)}" text-anchor="middle" fill="${flag.color}" font-family="var(--ar-mono)" font-size="10" font-weight="700">${flag.ch}</text>`;
    }
    out += `<rect class="cache-hit-bar" data-turn="${t.turn}" x="${(pad.left + i * slotW).toFixed(1)}" y="${pad.top}" width="${Math.max(2, slotW).toFixed(1)}" height="${ph}" fill="transparent" style="cursor:crosshair;"/>`;
  }

  const svg = el("cache-chart");
  svg.innerHTML = out;
  const tip = el("cache-tooltip");
  const wrap = el("cache-chart-wrap");
  svg.querySelectorAll(".cache-hit-bar").forEach((rect) => {
    rect.addEventListener("mouseenter", () => {
      const t = byTurn.get(rect.getAttribute("data-turn"));
      if (!t) return;
      const keptTxt = typeof t.prefix_kept_pct === "number" ? `${t.prefix_kept_pct.toFixed(1)}%` : "—";
      tip.innerHTML = `
        <div><strong>Turn #${t.turn}</strong> (${esc(t.interaction)})</div>
        <div>${t.wall_min != null ? `Wall: ${t.wall_min.toFixed(2)}m · ` : ""}Gap: ${Number(t.gap_s || 0).toFixed(1)}s</div>
        <div>Context: ${fmtTokens(t.ctx_tokens)} · Hit: ${fmtNum(t.hit_pct)}%</div>
        <div>Read: ${fmtTokens(t.cache_read)} · Uncached: ${fmtTokens(t.uncached_in)} · Write: ${fmtTokens(t.cache_write)}</div>
        <div>Prefix Kept: ${keptTxt} · Cost: $${Number(t.cost_usd || 0).toFixed(4)}</div>
      `;
      tip.style.display = "block";
      const wrect = wrap.getBoundingClientRect();
      const brect = rect.getBoundingClientRect();
      const left = Math.min(wrect.width - 235, Math.max(8, brect.left - wrect.left + 10));
      tip.style.left = `${left}px`;
      tip.style.top = "8px";
    });
    rect.addEventListener("mouseleave", () => {
      tip.style.display = "none";
    });
  });

  const notableBox = el("cache-notable");
  const notable = cs.notable_events || [];
  if (notable.length === 0) {
    notableBox.innerHTML = `<span class="card-meta">Zero cache busts, TTL expiries, or compactions observed.</span>`;
  } else {
    const clsMap = { cache_bust: "bust", ttl_miss: "ttl", post_compaction: "compact", post_context_edit: "ctxedit" };
    notableBox.innerHTML = notable.map((n) => {
      const cls = clsMap[n.interaction] || "";
      const kept = typeof n.prefix_kept_pct === "number" ? ` · ${n.prefix_kept_pct.toFixed(0)}% prefix` : "";
      return `<span class="cache-pill ${cls}"><strong>T${n.turn}</strong> ${esc(n.interaction)} · ${fmtNum(n.hit_pct)}% hit${kept} (${fmtTokens(n.uncached_in)} new)</span>`;
    }).join("");
  }
}

async function loadSessionCache(sessObj) {
  if (!sessObj) {
    el("cache-card").style.display = "none";
    return;
  }
  const sname = sessObj.session_name;
  const cached = state.cacheCache.get(sname);
  if (cached) {
    renderCacheTimeline(cached);
    return;
  }
  const seq = ++state.cacheSeq;
  try {
    const allCaches = await loadJsonAsset("caches.json");
    if (seq !== state.cacheSeq) return;
    const cdata = allCaches[sname];
    if (cdata) {
      state.cacheCache.set(sname, cdata);
      if (state.stateData?.active_session === sname) renderCacheTimeline(cdata);
    } else {
      el("cache-card").style.display = "none";
    }
  } catch {
    el("cache-card").style.display = "none";
  }
}

function renderChart(data) {
  const svg = el("elo-chart");
  const sess = data.session;
  const ladder = data.ladder || { ratings: {}, gauntlet: [] };
  const axis = AXES[state.xaxis];
  const title = `${axis.name} vs. Elo`;
  el("chart-title").textContent = title;
  svg.setAttribute("aria-label", title);
  el("chart-tooltip").style.display = "none";
  const allRuns = sess?.runs || [];
  const runs = allRuns.filter((r) => Number.isFinite(r[axis.field]));
  const evaluated = runs.filter((r) => r.eval && typeof r.eval.elo === "number");

  const W = 880, H = 350;
  const pad = { left: 56, right: 112, top: 20, bottom: 42 };
  const maxValue = runs.reduce((max, r) => Math.max(max, r[axis.field]), 0);
  const capMin = state.xaxis === "wall" ? (sess?.outer_seconds_cap || 0) / 60 : 0;
  const xInfo = computeNiceX(maxValue, capMin);

  const los = [];
  const his = [];
  for (const r of evaluated) {
    const e = r.eval.elo;
    const ci = r.eval.elo_ci95;
    los.push(Array.isArray(ci) ? ci[0] : e - 50);
    his.push(Array.isArray(ci) ? ci[1] : e + 50);
  }
  const yInfo = computeYRange(ladder, [], { los, his });
  const frame = renderGridAndRungs(W, H, pad, axis, xInfo, yInfo);
  let out = frame.out;
  const { xScale, yScale, pw, ph } = frame;

  if (evaluated.length > 0) {
    let pathD = "";
    let curBest = null;
    let prevX = null;
    let prevY = null;
    for (const r of evaluated) {
      const x = xScale(r[axis.field]);
      const bestVal = r.best_elo_so_far != null ? r.best_elo_so_far : r.eval.elo;
      const y = yScale(bestVal);
      if (prevX == null) pathD += `M ${x.toFixed(1)} ${y.toFixed(1)}`;
      else pathD += ` L ${x.toFixed(1)} ${prevY.toFixed(1)} L ${x.toFixed(1)} ${y.toFixed(1)}`;
      prevX = x;
      prevY = y;
      curBest = bestVal;
    }
    if (maxValue > evaluated[evaluated.length - 1][axis.field] && curBest != null) {
      pathD += ` L ${xScale(maxValue).toFixed(1)} ${prevY.toFixed(1)}`;
    }
    out += `<path d="${pathD}" fill="none" stroke="var(--ar-best)" stroke-width="2" stroke-linejoin="round"/>`;
  }

  for (const r of evaluated) {
    const cx = xScale(r[axis.field]);
    const cy = yScale(r.eval.elo);
    const ci = r.eval.elo_ci95;
    if (Array.isArray(ci) && ci.length === 2) {
      const yLo = yScale(ci[0]);
      const yHi = yScale(ci[1]);
      out += `<line x1="${cx.toFixed(1)}" y1="${yHi.toFixed(1)}" x2="${cx.toFixed(1)}" y2="${yLo.toFixed(1)}" stroke="${r.is_best ? "var(--ar-best)" : "#93c5fd"}" stroke-width="1.5"/>`;
    }
    const isSel = state.selectedRun === r.run_id;
    const fill = r.is_best ? "var(--ar-best)" : "var(--ar-accent)";
    const radius = r.is_best ? 6 : 4.5;
    if (isSel) {
      out += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${radius + 4}" fill="none" stroke="var(--ar-ink)" stroke-width="1.5"/>`;
    }
    out += `<circle class="run-pt" data-run="${esc(r.run_id)}" cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${radius}" fill="${fill}" stroke="var(--ar-card)" stroke-width="1.5" style="cursor:pointer;"/>`;
  }

  if (runs.length === 0) {
    out += `<text x="${pad.left + pw / 2}" y="${pad.top + ph / 2}" text-anchor="middle" fill="var(--ar-muted)" font-size="13">No evaluated points recorded on this axis.</text>`;
  }

  svg.innerHTML = out;
  el("chart-sub").textContent = evaluated.length
    ? `${evaluated.length} evaluated run(s) plotted · frontier ratchet in teal`
    : "No evaluated runs on this axis";

  const tip = el("chart-tooltip");
  const wrap = el("chart-wrap");
  const byId = new Map(runs.map((r) => [r.run_id, r]));

  svg.querySelectorAll(".run-pt").forEach((node) => {
    node.addEventListener("mouseenter", () => {
      const r = byId.get(node.getAttribute("data-run"));
      if (!r) return;
      const ci = r.eval?.elo_ci95;
      const interval = Array.isArray(ci) && ci.length === 2 && ci.every(Number.isFinite)
        ? `${ci[0].toFixed(0)} to ${ci[1].toFixed(0)}` : "—";
      const wr = r.latest_metric && typeof r.latest_metric.rand_winrate_cum === "number"
        ? `Rand WR: ${(r.latest_metric.rand_winrate_cum * 100).toFixed(1)}%` : "";
      tip.innerHTML = `
        <div><strong>${esc(r.tag)}</strong>${r.is_best ? " ★ BEST" : ""}</div>
        <div>${esc(r.run_id)}</div>
        <div>Wall Clock: ${Number.isFinite(r.wall_min) ? `${r.wall_min.toFixed(2)}m` : "—"}</div>
        <div>Cumulative Tokens: ${fmtTokens(r.cum_tokens)}</div>
        <div>Cumulative Cost: ${Number.isFinite(r.cum_cost_usd) ? `$${r.cum_cost_usd.toFixed(3)}` : "—"}</div>
        <div>Elo: ${fmtNum(r.eval?.elo)} · 95% CI: ${interval}</div>
        ${wr ? `<div>${esc(wr)}</div>` : ""}
      `;
      tip.style.display = "block";
      const rect = wrap.getBoundingClientRect();
      const ptRect = node.getBoundingClientRect();
      const left = Math.min(rect.width - 210, Math.max(8, ptRect.left - rect.left + 12));
      const top = Math.max(8, ptRect.top - rect.top - 10);
      tip.style.left = `${left}px`;
      tip.style.top = `${top}px`;
    });
    node.addEventListener("mouseleave", () => {
      tip.style.display = "none";
    });
    node.addEventListener("click", () => {
      const rid = node.getAttribute("data-run");
      if (rid) selectRun(rid);
    });
  });
}

function renderRunsTable(data) {
  const tbody = el("runs-tbody");
  const runs = data.session?.runs || [];
  if (runs.length === 0) {
    tbody.innerHTML = `<tr><td colspan="6" class="empty-msg">No runs yet.</td></tr>`;
    return;
  }

  const rows = [...runs].reverse();
  tbody.innerHTML = rows.map((r) => {
    const ev = r.eval;
    const lm = r.latest_metric;
    const isSel = state.selectedRun === r.run_id;
    let statusBadge = `<span class="badge">${esc(r.status)}</span>`;
    if (r.is_best) statusBadge = `<span class="badge best">NEW BEST</span>`;
    else if (r.status === "evaluated") statusBadge = `<span class="badge eval">eval</span>`;

    let eloTxt = "—";
    if (ev && typeof ev.elo === "number") {
      const ci = Array.isArray(ev.elo_ci95)
        ? ` <span style="color:var(--ar-muted)">[${ev.elo_ci95[0].toFixed(0)}, ${ev.elo_ci95[1].toFixed(0)}]</span>`
        : "";
      eloTxt = `<strong>${ev.elo.toFixed(1)}</strong>${ci}`;
    }

    const wrTxt = lm && typeof lm.rand_winrate_cum === "number" ? `${(lm.rand_winrate_cum * 100).toFixed(1)}%` : "—";
    const paramsTxt = ev && ev.param_count ? fmtTokens(ev.param_count) : "—";

    return `
      <tr data-run="${esc(r.run_id)}" class="${isSel ? "selected" : ""}">
        <td class="tag-cell">${esc(r.tag)}<span class="sub-id">${esc(r.run_id)}</span></td>
        <td>${Number.isFinite(r.wall_min) ? `${r.wall_min.toFixed(1)}m` : "—"}</td>
        <td>${statusBadge}</td>
        <td>${eloTxt}</td>
        <td>${wrTxt}</td>
        <td>${paramsTxt}</td>
      </tr>
    `;
  }).join("");

  tbody.querySelectorAll("tr[data-run]").forEach((tr) => {
    tr.addEventListener("click", () => {
      const rid = tr.getAttribute("data-run");
      if (rid) selectRun(rid);
    });
  });
}

function renderSparklineSvg(points, key, color) {
  const vals = points
    .map((p) => ({ x: Number(p.wall_s), y: Number(p[key]) }))
    .filter((p) => Number.isFinite(p.x) && Number.isFinite(p.y));
  if (vals.length === 0) return `<div class="card-meta">No points</div>`;
  const W = 320, H = 58, padX = 4, padY = 6;
  const xMin = vals[0].x;
  const xMax = Math.max(vals[vals.length - 1].x, xMin + 1);
  let yMin = Math.min(...vals.map((v) => v.y));
  let yMax = Math.max(...vals.map((v) => v.y));
  if (yMax - yMin < 1e-6) {
    yMin -= 0.5;
    yMax += 0.5;
  }
  const sx = (x) => padX + ((x - xMin) / (xMax - xMin)) * (W - 2 * padX);
  const sy = (y) => padY + (H - 2 * padY) - ((y - yMin) / (yMax - yMin)) * (H - 2 * padY);

  const poly = vals.map((v) => `${sx(v.x).toFixed(1)},${sy(v.y).toFixed(1)}`).join(" ");
  const last = vals[vals.length - 1];
  return `
    <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:58px;display:block;">
      <polyline fill="none" stroke="${color}" stroke-width="1.75" points="${poly}" stroke-linejoin="round"/>
      <circle cx="${sx(last.x).toFixed(1)}" cy="${sy(last.y).toFixed(1)}" r="2.8" fill="${color}"/>
    </svg>
  `;
}

function renderInspector(runObj, metricsData) {
  const body = el("inspector-body");
  if (!runObj) {
    el("inspector-id").textContent = "select a run";
    body.innerHTML = `<div class="empty-msg">No run selected.</div>`;
    return;
  }
  el("inspector-id").textContent = runObj.run_id;

  const cfg = (metricsData && metricsData.config) || runObj.config || {};
  const ev = (metricsData && metricsData.eval) || runObj.eval;
  const points = (metricsData && metricsData.points) || [];

  const cfgPairs = Object.entries(cfg)
    .filter(([k]) => k !== "tag")
    .map(([k, v]) => `${k}=${typeof v === "object" ? JSON.stringify(v) : v}`)
    .join(" · ");

  let rungsHtml = "";
  if (ev && ev.results) {
    const entries = Object.entries(ev.results);
    rungsHtml = `
      <div class="rungs-grid">
        ${entries.map(([opp, info]) => {
          const sc = typeof info.score === "number" ? `${info.score.toFixed(1)}%` : "—";
          return `<div class="rung-chip"><span class="rung-name">${esc(opp)}</span><strong>${sc}</strong> (${info.games || 0}g)</div>`;
        }).join("")}
      </div>
    `;
  }

  let sparksHtml = "";
  if (points.length > 0) {
    const last = points[points.length - 1];
    const wrPct = typeof last.rand_winrate_cum === "number" ? `${(last.rand_winrate_cum * 100).toFixed(1)}%` : "—";
    sparksHtml = `
      <div class="spark-stack">
        <div class="spark-box">
          <div class="spark-head"><span>rand_winrate_cum (${last.wall_s?.toFixed?.(0) || 0}s)</span><span class="spark-val">${wrPct}</span></div>
          ${renderSparklineSvg(points, "rand_winrate_cum", "#0f766e")}
        </div>
        <div class="spark-box">
          <div class="spark-head"><span>entropy (step ${last.step})</span><span class="spark-val">${fmtNum(last.entropy, 3)}</span></div>
          ${renderSparklineSvg(points, "entropy", "#2563eb")}
        </div>
        <div class="spark-box">
          <div class="spark-head"><span>value_loss</span><span class="spark-val">${fmtNum(last.value_loss, 4)}</span></div>
          ${renderSparklineSvg(points, "value_loss", "#b45309")}
        </div>
      </div>
    `;
  } else {
    sparksHtml = `<div class="empty-msg" style="padding:16px 8px;">No training metrics points recorded for this run.</div>`;
  }

  body.innerHTML = `
    ${cfgPairs ? `<div class="cfg-line">${esc(cfgPairs)}</div>` : ""}
    ${rungsHtml}
    ${sparksHtml}
  `;
}

async function loadMetrics(sessionName, runId) {
  if (!sessionName || !runId) {
    renderInspector(null, null);
    return;
  }
  const key = `${sessionName}/${runId}`;
  const runObj = (state.stateData?.session?.runs || []).find((r) => r.run_id === runId) || null;
  if (state.metricsCache.has(key)) {
    renderInspector(runObj, state.metricsCache.get(key));
    return;
  }
  const seq = ++state.metricsSeq;
  try {
    const allMetrics = await loadJsonAsset("metrics.json");
    if (seq !== state.metricsSeq) return;
    const mdata = allMetrics[sessionName]?.[runId] || null;
    state.metricsCache.set(key, mdata);
    renderInspector(runObj, mdata);
  } catch {
    renderInspector(runObj, null);
  }
}

function selectRun(runId) {
  state.selectedRun = runId;
  saveUiPrefs();
  if (state.stateData) {
    renderChart(state.stateData);
    renderRunsTable(state.stateData);
    loadMetrics(state.stateData.active_session, runId);
  }
}

async function refreshState() {
  const seq = ++state.fetchSeq;
  try {
    if (state.view === "compare") {
      const cdata = await loadJsonAsset("compare.json");
      if (seq !== state.fetchSeq) return;
      state.compareData = cdata;
      applyViewVisibility();
      renderCompareView(cdata);
      return;
    }

    const sbundle = await loadJsonAsset("sessions.json");
    if (seq !== state.fetchSeq) return;
    const sessions = sbundle.sessions || [];
    const bySession = sbundle.by_session || {};
    const active = state.selectedSession && bySession[state.selectedSession]
      ? state.selectedSession
      : (sessions[0]?.session_name || null);
    state.selectedSession = active;
    const data = {
      ladder: sbundle.ladder,
      active_session: active,
      sessions,
      session: active ? bySession[active] : null,
    };
    state.stateData = data;

    const runs = data.session?.runs || [];
    if (!runs.some((r) => r.run_id === state.selectedRun)) {
      state.selectedRun = runs.length ? runs[runs.length - 1].run_id : null;
    }

    applyViewVisibility();
    renderHeader(data);
    renderKpis(data);
    renderChart(data);
    renderRunsTable(data);
    loadSessionCache(data.session);
    if (state.selectedRun) loadMetrics(active, state.selectedRun);
    else renderInspector(null, null);
  } catch (err) {
    el("status-pill").className = "pill stopped";
    el("status-text").textContent = "ERROR";
    el("model-meta").textContent = err?.message || "Failed to load viewer data";
  }
}

document.querySelectorAll("[data-view]").forEach((btn) => {
  btn.addEventListener("click", () => {
    const targetView = btn.dataset.view;
    if (targetView && targetView !== state.view) setView(targetView, true);
  });
});

document.querySelectorAll("[data-xaxis]").forEach((btn) => {
  btn.addEventListener("click", () => {
    if (btn.dataset.xaxis) setAxisMode(btn.dataset.xaxis);
  });
});

document.querySelectorAll("[data-curve-mode]").forEach((btn) => {
  btn.addEventListener("click", () => {
    if (btn.dataset.curveMode) setCurveMode(btn.dataset.curveMode);
  });
});

el("session-select").addEventListener("change", (ev) => {
  state.selectedSession = ev.target.value || null;
  state.selectedRun = null;
  saveUiPrefs();
  refreshState();
});

restoreUiPrefs();
document.querySelectorAll("[data-xaxis]").forEach((b) => {
  b.setAttribute("aria-pressed", String(b.dataset.xaxis === state.xaxis));
});
document.querySelectorAll("[data-curve-mode]").forEach((b) => {
  b.setAttribute("aria-pressed", String(b.dataset.curveMode === state.curveMode));
});
applyViewVisibility();
refreshState();
