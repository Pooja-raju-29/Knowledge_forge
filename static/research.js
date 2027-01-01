/* Research workbench: arXiv/OpenAlex topic harvester, interactive force-directed SVG claim graph
 * (zoom, pan, drag, min_p filter, search, path highlight), whole-graph analytics, Bayesian modelling,
 * literature synthesis, EIG queue, and Neo4j Cypher / N-Quads / Bundle exports. */
(() => {
  "use strict";
  const KF = window.KF;
  const { $, el, fill, api, toast, setLoading, download } = KF;
  const NS = "http://www.w3.org/2000/svg";

  let lastAnalysis = null;
  let lastGraphStats = null;
  let highlightedEdgeKeys = new Set();
  let minProbFilter = 0.0;
  let nodeQueryFilter = "";

  const out = () => $("#res-out");
  const svgEl = (tag, attrs = {}) => {
    const n = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
    return n;
  };

  async function loadExtractors() {
    try {
      const data = await api("/api/research/extractors");
      const sel = $("#res-extractor");
      if (!sel || !Array.isArray(data.extractors)) return;
      fill(sel, ...data.extractors.map((name) => el("option", { value: name }, name)));
    } catch (_) {
      /* keep default options */
    }
  }

  function renderClaimGraph(entities, claims, graphStats, onSelectEntity) {
    if (!entities.length) return el("p", { class: "muted" }, "No entities to graph yet.");

    const filteredClaims = claims.filter((c) => (c.p_true || 0) >= minProbFilter);
    const activeIds = new Set();
    for (const c of filteredClaims) {
      activeIds.add(c.s);
      activeIds.add(c.o);
    }
    const topEnts = (activeIds.size ? entities.filter((e) => activeIds.has(e.id)) : entities).slice(0, 28);
    const ids = new Set(topEnts.map((e) => e.id));

    const bridgeNames = new Set((graphStats && graphStats.bridges ? graphStats.bridges : []).map((b) => b.name || b));
    const shakyNames = new Set((graphStats && graphStats.shaky ? graphStats.shaky : []).map((s) => s.name || s));
    const topPrNames = new Set(((graphStats && graphStats.top_entities) || []).slice(0, 5).map((e) => e.name));

    const w = 780, h = 380;
    const nodes = topEnts.map((e, i) => {
      const a = (i / Math.max(topEnts.length, 1)) * Math.PI * 2 - Math.PI / 2;
      const rad = Math.min(w, h) * 0.34;
      return {
        id: e.id,
        ent: e,
        x: w / 2 + Math.cos(a) * rad,
        y: h / 2 + Math.sin(a) * rad,
        vx: 0,
        vy: 0,
      };
    });
    const byId = new Map(nodes.map((n) => [n.id, n]));
    const edges = filteredClaims.filter((c) => ids.has(c.s) && ids.has(c.o)).slice(0, 60);

    // Lightweight synchronous force layout (45 iterations, O(n^2) for <=28 nodes = <1ms)
    for (let step = 0; step < 45; step++) {
      for (let i = 0; i < nodes.length; i++) {
        for (let j = i + 1; j < nodes.length; j++) {
          const dx = nodes[i].x - nodes[j].x;
          const dy = nodes[i].y - nodes[j].y;
          const d2 = Math.max(dx * dx + dy * dy, 25);
          const f = 1800 / d2;
          const inv = 1 / Math.sqrt(d2);
          nodes[i].vx += dx * inv * f;
          nodes[i].vy += dy * inv * f;
          nodes[j].vx -= dx * inv * f;
          nodes[j].vy -= dy * inv * f;
        }
      }
      for (const c of edges) {
        const a = byId.get(c.s), b = byId.get(c.o);
        if (!a || !b) continue;
        const dx = b.x - a.x, dy = b.y - a.y;
        const d = Math.max(Math.sqrt(dx * dx + dy * dy), 1);
        const f = (d - 115) * 0.04;
        a.vx += (dx / d) * f;
        a.vy += (dy / d) * f;
        b.vx -= (dx / d) * f;
        b.vy -= (dy / d) * f;
      }
      for (const n of nodes) {
        n.vx = (n.vx + (w / 2 - n.x) * 0.02) * 0.72;
        n.vy = (n.vy + (h / 2 - n.y) * 0.02) * 0.72;
        n.x = Math.max(48, Math.min(w - 48, n.x + n.vx));
        n.y = Math.max(36, Math.min(h - 36, n.y + n.vy));
      }
    }

    const svg = svgEl("svg", { viewBox: `0 0 ${w} ${h}`, width: "100%", height: "380", class: "kf-res-svg" });
    const defs = svgEl("defs", {});
    const marker = svgEl("marker", {
      id: "kf-arrow", viewBox: "0 0 10 10", refX: "18", refY: "5",
      markerWidth: "6", markerHeight: "6", orient: "auto-start-reverse",
    });
    marker.appendChild(svgEl("path", { d: "M 0 1 L 10 5 L 0 9 z", fill: "currentColor", "fill-opacity": "0.65" }));
    defs.appendChild(marker);
    svg.appendChild(defs);
    const rootG = svgEl("g", {});
    svg.appendChild(rootG);

    let panX = 0, panY = 0, scale = 1;
    const applyTransform = () => rootG.setAttribute("transform", `translate(${panX},${panY}) scale(${scale})`);

    const edgeEls = [];
    for (const c of edges) {
      const a = byId.get(c.s), b = byId.get(c.o);
      const eKey = `${c.s}|${c.p}|${c.o}`;
      const isHi = highlightedEdgeKeys.has(eKey);
      const color = isHi
        ? "#2563eb"
        : c.status === "contested"
          ? "#b91c1c"
          : c.p_true >= 0.85
            ? "#15803d"
            : c.p_true >= 0.6
              ? "#b45309"
              : "#64748b";
      const line = svgEl("line", {
        x1: a.x, y1: a.y, x2: b.x, y2: b.y,
        stroke: color,
        "stroke-width": String(isHi ? 3.5 : 1 + (c.p_true || 0.3) * 1.8),
        "stroke-opacity": isHi ? "1" : "0.65",
        "marker-end": "url(#kf-arrow)",
        ...(c.status === "contested" ? { "stroke-dasharray": "4 3" } : {}),
      });
      const lbl = svgEl("text", {
        x: (a.x + b.x) / 2, y: (a.y + b.y) / 2,
        "font-size": "9", fill: "currentColor", "text-anchor": "middle", "fill-opacity": "0.8",
      });
      lbl.textContent = c.p;
      rootG.appendChild(line);
      rootG.appendChild(lbl);
      edgeEls.push({ c, a, b, line, lbl });
    }

    const q = nodeQueryFilter.trim().toLowerCase();
    for (const n of nodes) {
      const name = n.ent.name;
      const matches = !q || name.toLowerCase().includes(q);
      const isShaky = shakyNames.has(name);
      const isBridge = bridgeNames.has(name);
      const isTop = topPrNames.has(name);
      const fillCol = isBridge ? "#b45309" : isTop ? "#15803d" : "#2f4a63";

      const g = svgEl("g", { style: "cursor:grab", opacity: matches ? "1" : "0.25" });
      const r = Math.min(18, 8 + (n.ent.mentions || 1));
      const circle = svgEl("circle", {
        cx: n.x, cy: n.y, r: String(r), fill: fillCol,
        stroke: isShaky ? "#dc2626" : "#ffffff", "stroke-width": isShaky ? "2.5" : "1.2",
      });
      const txt = svgEl("text", { x: n.x, y: n.y - r - 4, "font-size": "11", fill: "currentColor", "text-anchor": "middle" });
      txt.textContent = name.slice(0, 24);
      const tip = svgEl("title", {});
      tip.textContent = `${name} (${n.ent.type || "Other"}) · ${n.ent.mentions || 1} mentions`;
      g.appendChild(tip);
      g.appendChild(circle);
      g.appendChild(txt);

      let dragged = false;
      g.addEventListener("pointerdown", (ev) => {
        ev.stopPropagation();
        dragged = false;
        const startX = ev.clientX, startY = ev.clientY;
        const origX = n.x, origY = n.y;
        const onMove = (mv) => {
          const dx = (mv.clientX - startX) / scale;
          const dy = (mv.clientY - startY) / scale;
          if (Math.abs(dx) > 2 || Math.abs(dy) > 2) dragged = true;
          n.x = origX + dx;
          n.y = origY + dy;
          circle.setAttribute("cx", n.x);
          circle.setAttribute("cy", n.y);
          txt.setAttribute("x", n.x);
          txt.setAttribute("y", n.y - r - 4);
          for (const ed of edgeEls) {
            if (ed.a === n || ed.b === n) {
              ed.line.setAttribute("x1", ed.a.x);
              ed.line.setAttribute("y1", ed.a.y);
              ed.line.setAttribute("x2", ed.b.x);
              ed.line.setAttribute("y2", ed.b.y);
              ed.lbl.setAttribute("x", (ed.a.x + ed.b.x) / 2);
              ed.lbl.setAttribute("y", (ed.a.y + ed.b.y) / 2);
            }
          }
        };
        const onUp = () => {
          window.removeEventListener("pointermove", onMove);
          window.removeEventListener("pointerup", onUp);
          if (!dragged) onSelectEntity(name);
        };
        window.addEventListener("pointermove", onMove);
        window.addEventListener("pointerup", onUp);
      });
      rootG.appendChild(g);
    }

    // Pan & Zoom on SVG background
    svg.addEventListener("wheel", (ev) => {
      ev.preventDefault();
      const factor = ev.deltaY < 0 ? 1.12 : 0.89;
      scale = Math.max(0.45, Math.min(3.0, scale * factor));
      applyTransform();
    }, { passive: false });

    svg.addEventListener("pointerdown", (ev) => {
      const sx = ev.clientX - panX, sy = ev.clientY - panY;
      const onMove = (mv) => { panX = mv.clientX - sx; panY = mv.clientY - sy; applyTransform(); };
      const onUp = () => { window.removeEventListener("pointermove", onMove); window.removeEventListener("pointerup", onUp); };
      window.addEventListener("pointermove", onMove);
      window.addEventListener("pointerup", onUp);
    });

    const resetBtn = el("button", { class: "btn", type: "button" }, "Reset view");
    resetBtn.addEventListener("click", () => { panX = 0; panY = 0; scale = 1; highlightedEdgeKeys.clear(); applyTransform(); });

    const svgBtn = el("button", { class: "btn", type: "button" }, "Export SVG");
    svgBtn.addEventListener("click", () => download("claim_graph.svg", svg.outerHTML, "image/svg+xml"));

    const minRange = el("input", { type: "range", min: "0", max: "90", step: "5", value: String(Math.round(minProbFilter * 100)), "aria-label": "Min belief %" });
    const minLbl = el("span", { class: "muted" }, `Min belief: ${Math.round(minProbFilter * 100)}%`);
    minRange.addEventListener("input", () => {
      minProbFilter = Number(minRange.value) / 100;
      minLbl.textContent = `Min belief: ${minRange.value}%`;
    });
    minRange.addEventListener("change", () => { if (lastAnalysis) renderAnalysis(lastAnalysis, lastGraphStats); });

    const searchIn = el("input", { type: "text", placeholder: "Filter nodes…", value: nodeQueryFilter, "aria-label": "Filter graph nodes" });
    searchIn.addEventListener("input", () => {
      nodeQueryFilter = searchIn.value;
      if (lastAnalysis) renderAnalysis(lastAnalysis, lastGraphStats);
    });

    const controls = el("div", { class: "res-graph-controls" }, searchIn, minLbl, minRange, resetBtn, svgBtn);
    const legend = el(
      "div",
      { class: "res-legend muted" },
      "Nodes: green = top PageRank, amber = bridge, red ring = central-but-shaky · Drag nodes, scroll to zoom, click node for dossier."
    );
    return el("div", { class: "res-graph-wrap" }, controls, svg, legend);
  }

  async function showDossier(name) {
    try {
      const d = await api("/api/research/entity", { method: "POST", body: { name } });
      const box = $("#res-dossier");
      if (!box) return;
      const claims = (d.claims || []).slice(0, 12).map((c) =>
        el("li", {}, `${c.s_name} ${c.p} ${c.o_name} (${Math.round((c.p_true || 0) * 100)}%, ${c.status})`)
      );
      fill(
        box,
        el("h4", {}, `Entity dossier: ${d.entity.name} (${d.entity.type})`),
        el("p", { class: "muted" }, `Aliases: ${(d.entity.aliases || []).join(", ") || "none"} · Neighbors: ${(d.neighbors || []).join(", ") || "none"}`),
        claims.length ? el("ul", {}, ...claims) : el("p", { class: "muted" }, "No claims.")
      );
    } catch (err) {
      toast(err.message, "error");
    }
  }

  function renderAnalysis(data, graphStats = null) {
    lastAnalysis = data;
    if (graphStats) lastGraphStats = graphStats;

    const claims = data.claims || [];
    const conflicts = data.conflicts || [];
    const merges = data.merges || [];
    const ambiguous = data.ambiguous || [];
    const variants = data.variants || [];
    const pools = data.numeric_pools || [];
    const eig = data.eig_queue || [];
    const sources = Object.entries(data.sources || {});

    const summary = el(
      "div",
      { class: "notice" },
      `Quads: ${data.quads || 0} (fallback: ${data.fallback_quads || 0}) · ` +
        `Entities: ${(data.entities || []).length} · Claims: ${claims.length} · ` +
        `Contested: ${conflicts.length} · Merges: ${merges.length} · Variants: ${variants.length}`
    );

    const graphBox = el(
      "div",
      { class: "card" },
      el("h3", {}, "Interactive claim graph"),
      renderClaimGraph(data.entities || [], claims, lastGraphStats, showDossier),
      el("div", { id: "res-dossier", class: "res-dossier-box muted" }, "Click any node to inspect its dossier.")
    );

    const gaBox = el("div", { id: "res-ga-out", class: "card" }, el("p", { class: "muted" }, "Computing PageRank, bridges & shaky entities…"));
    if (lastGraphStats) {
      const topPr = (lastGraphStats.top_entities || []).slice(0, 5).map((e) => `${e.name} (${Number(e.pagerank || 0).toFixed(3)})`).join(", ");
      const bridges = (lastGraphStats.bridges || []).slice(0, 5).map((b) => b.name || b).join(", ");
      const shaky = (lastGraphStats.shaky || []).slice(0, 5).map((s) => s.name || s).join(", ");
      fill(
        gaBox,
        el("h3", {}, "Graph analytics (PageRank, bridges & shaky hubs)"),
        el("p", {}, el("strong", {}, "Top PageRank: "), topPr || "none"),
        el("p", {}, el("strong", {}, "Bridge entities: "), bridges || "none"),
        el("p", {}, el("strong", {}, "Central-but-shaky (verify first): "), shaky || "none")
      );
    }

    const srcItems = sources.map(([s, r]) => el("li", {}, `${s}: reliability ${Math.round(r * 100)}%`));
    const poolItems = pools.map((p) =>
      el("li", {}, `${p.s_name} ${p.p}: mean=${p.pooled_mean} ± ${p.std} (I²=${p.i2}, n=${p.n})` +
        (p.outliers && p.outliers.length ? ` · OUTLIERS: ${p.outliers.map((o) => o.value).join(", ")}` : ""))
    );
    const eigItems = eig.slice(0, 6).map((c) =>
      el("li", {}, `EIG ${c.eig}: ${c.s_name} ${c.p} ${c.o_name} (${Math.round((c.p_true || 0) * 100)}%)`)
    );

    const claimItems = claims.filter((c) => (c.p_true || 0) >= minProbFilter).slice(0, 25).map((c) => {
      const pct = Math.round((c.p_true || 0) * 100);
      const echo = (c.echo_sources || []).length ? ` · echo-discounted: ${c.echo_sources.length}` : "";
      const quote = c.evidence && c.evidence[0] && c.evidence[0].quote ? ` — "${c.evidence[0].quote}"` : "";
      return el(
        "li",
        {},
        el("strong", {}, `${c.s_name} `),
        el("code", {}, c.p),
        el("strong", {}, ` ${c.o_name}`),
        ` · ${pct}% (${c.status || "unknown"}${echo})`,
        el("span", { class: "muted" }, quote)
      );
    });

    const conflictItems = conflicts.slice(0, 10).map((g) => {
      const vals = (g.values || []).map((v) => `${v.o_name} (${Math.round(v.p_true * 100)}%)`).join(" vs ");
      return el("li", {}, el("strong", {}, `${g.s_name} ${g.p}: `), vals);
    });

    const mergeItems = merges.slice(0, 10).map((m) => el("li", {}, `${m.a} ↔ ${m.b} (${m.score}, ${m.reason})`));
    const varItems = variants.slice(0, 10).map((v) => el("li", {}, `${v.from} —[variant_of]→ ${v.to}`));
    const sendResolveFeedback = async (a, b, decision) => {
      try {
        await api("/api/research/resolve/feedback", { method: "POST", body: { a, b, decision } });
        toast(`${decision === "must_link" ? "Merged" : "Separated"}: ${a} / ${b}`, "ok");
        await runAnalyze();
      } catch (err) {
        toast(err.message, "error");
      }
    };
    const ambItems = ambiguous.slice(0, 10).map((a) => {
      const cands = a.candidates || [];
      const btns = cands.slice(0, 2).flatMap((cand) => {
        const mBtn = el("button", { class: "btn", type: "button" }, `Merge w/ ${cand}`);
        mBtn.addEventListener("click", () => sendResolveFeedback(a.name, cand, "must_link"));
        const sBtn = el("button", { class: "btn ghost", type: "button" }, `Keep separate`);
        sBtn.addEventListener("click", () => sendResolveFeedback(a.name, cand, "cannot_link"));
        return [" ", mBtn, " ", sBtn];
      });
      return el("li", {}, `${a.name} → ${cands.join(", ")}`, ...btns);
    });

    const synBox = el("div", { id: "res-syn-out", class: "card" }, el("p", { class: "muted" }, "Loading literature synthesis & research gaps…"));
    api("/api/research/synthesis", { method: "POST", body: {} })
      .then((syn) => {
        const rep = (syn.replicated_claims || []).slice(0, 6).map((c) =>
          el("li", {}, `Replicated (${(c.support || []).length} papers): ${c.s_name} ${c.p} ${c.o_name}`)
        );
        const gaps = (syn.research_gaps || []).slice(0, 8).map((g) =>
          el("li", {}, `${g.method} untested on ${g.untested_on} (peer ${g.peer_method} tested it; shared: ${(g.shared || []).join(", ")})`)
        );
        fill(
          synBox,
          el("h3", {}, `Literature synthesis: ${rep.length} replicated claims · ${gaps.length} research gaps`),
          rep.length ? el("ul", {}, ...rep) : el("p", { class: "muted" }, "No multi-paper replicated claims yet."),
          gaps.length ? el("ul", {}, ...gaps) : el("p", { class: "muted" }, "No untested method-dataset gaps found yet.")
        );
      })
      .catch(() => { /* optional */ });

    const matrixBox = el("div", { id: "res-matrix-out", class: "card" }, el("p", { class: "muted" }, "Building structured extraction matrix…"));
    api("/api/research/matrix", { method: "POST", body: { min_p: minProbFilter, limit: 60 } })
      .then((mx) => {
        const rows = mx.rows || [];
        if (!rows.length) {
          fill(matrixBox, el("h3", {}, "Structured extraction matrix"), el("p", { class: "muted" }, "No rows match the current filter."));
          return;
        }
        const csvBtn = el("button", { class: "btn", type: "button" }, "Download CSV");
        csvBtn.addEventListener("click", () => {
          const esc = (v) => `"${String(v || "").replace(/"/g, '""')}"`;
          const hdr = ["paper", "subject", "predicate", "object", "p_true", "status", "quote"];
          const csv = [hdr.join(","), ...rows.map((r) => hdr.map((k) => esc(r[k])).join(","))].join("\n");
          download("research_matrix.csv", csv, "text/csv");
        });
        const tbl = el(
          "table",
          { class: "res-table" },
          el("thead", {}, el("tr", {}, ...["Paper", "Subject", "Predicate", "Object", "Belief", "Quote"].map((h) => el("th", {}, h)))),
          el("tbody", {}, ...rows.slice(0, 25).map((r) => el(
            "tr",
            {},
            el("td", {}, r.paper),
            el("td", {}, r.subject),
            el("td", {}, el("code", {}, r.predicate)),
            el("td", {}, r.object),
            el("td", {}, `${Math.round((r.p_true || 0) * 100)}%`),
            el("td", { class: "muted" }, (r.quote || "").slice(0, 90))
          )))
        );
        fill(matrixBox, el("div", { class: "card-head" }, el("h3", {}, `Structured extraction matrix (${rows.length})`), csvBtn), tbl);
      })
      .catch(() => { /* optional */ });

    fill(
      out(),
      summary,
      graphBox,
      gaBox,
      synBox,
      matrixBox,
      el("h3", {}, "Bayesian modelling: source reliability, numeric pooling & EIG queue"),
      srcItems.length ? el("ul", {}, ...srcItems) : null,
      poolItems.length ? el("ul", {}, ...poolItems) : el("p", { class: "muted" }, "No pooled numeric claims yet."),
      eigItems.length ? el("ul", {}, ...eigItems) : null,
      el("h3", {}, "Top claims"),
      claimItems.length ? el("ul", {}, ...claimItems) : el("p", { class: "muted" }, "No claims matching filter."),
      el("h3", {}, "Contested claims"),
      conflictItems.length ? el("ul", {}, ...conflictItems) : el("p", { class: "muted" }, "No contested claims."),
      el("h3", {}, "Entity merges, variants & ambiguous queue"),
      mergeItems.length ? el("ul", {}, ...mergeItems) : el("p", { class: "muted" }, "No merges yet."),
      varItems.length ? el("ul", {}, ...varItems) : null,
      ambItems.length ? el("ul", {}, ...ambItems) : null
    );
  }

  async function runExtract() {
    const btn = $("#res-extract");
    setLoading(btn, true);
    try {
      const extractor = $("#res-extractor").value || "auto";
      const res = await api("/api/research/extract", { method: "POST", body: { extractor } });
      toast(`Extracted ${res.quads} quads from ${res.new_passages} passages (${res.extractor}).`, "ok");
      await runAnalyze();
    } catch (err) {
      toast(err.message, "error");
    } finally {
      setLoading(btn, false);
    }
  }

  async function runAnalyze() {
    const btn = $("#res-analyze");
    setLoading(btn, true);
    try {
      const [data, gStats] = await Promise.all([
        api("/api/research/analyze", { method: "POST", body: { top: 60 } }),
        api("/api/research/graph", { method: "POST", body: {} }).catch(() => null),
      ]);
      renderAnalysis(data, gStats);
    } catch (err) {
      fill(out(), el("p", { class: "muted" }, err.message));
    } finally {
      setLoading(btn, false);
    }
  }

  async function exportGraph(fmt, filename) {
    try {
      const res = await fetch("/api/research/export", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ format: fmt }),
      });
      if (!res.ok) throw new Error("Export failed (run extraction first).");
      download(filename, await res.text(), "text/plain");
    } catch (err) {
      toast(err.message, "error");
    }
  }

  async function exportBundle() {
    try {
      const res = await fetch("/api/research/bundle/export", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title: "KnowledgeForge Research Graph", license: "CC-BY-4.0" }),
      });
      if (!res.ok) throw new Error("Bundle export failed (run extraction first).");
      download("graph.kfgraph.json", await res.text(), "application/json");
    } catch (err) {
      toast(err.message, "error");
    }
  }

  async function runClear() {
    try {
      await api("/api/research/clear", { method: "POST", body: {} });
      lastAnalysis = null;
      lastGraphStats = null;
      highlightedEdgeKeys.clear();
      fill(out(), el("p", { class: "placeholder" }, "Research store cleared."));
      toast("Research store cleared.", "ok");
    } catch (err) {
      toast(err.message, "error");
    }
  }

  async function searchArxiv(e) {
    e.preventDefault();
    const q = $("#res-arxiv-q").value.trim();
    if (!q) return;
    const box = $("#res-arxiv-out");
    fill(box, el("p", { class: "muted" }, "Searching arXiv…"));
    try {
      const data = await api("/api/research/arxiv/search", { method: "POST", body: { query: q, max_results: 5 } });
      const papers = data.papers || [];
      if (!papers.length) {
        fill(box, el("p", { class: "muted" }, "No papers found."));
        return;
      }
      const rows = papers.map((p) => {
        const addBtn = el("button", { class: "btn", type: "button" }, "Add");
        addBtn.addEventListener("click", async () => {
          setLoading(addBtn, true);
          try {
            await api("/api/research/arxiv/add", { method: "POST", body: { ids: [p.id] } });
            toast(`Added arXiv:${p.id}`, "ok");
            if (KF.refreshSources) KF.refreshSources();
          } catch (err) {
            toast(err.message, "error");
          } finally {
            setLoading(addBtn, false);
          }
        });
        return el("div", { class: "row" }, el("span", {}, `${p.id} — ${p.title}`), addBtn);
      });
      fill(box, ...rows);
    } catch (err) {
      fill(box, el("p", { class: "muted" }, err.message));
    }
  }

  async function harvestTopic() {
    const q = $("#res-arxiv-q").value.trim();
    if (!q) return toast("Enter a topic query first.", "error");
    const provider = ($("#res-harvest-provider") && $("#res-harvest-provider").value) || "arxiv";
    const btn = $("#res-harvest");
    setLoading(btn, true);
    const box = $("#res-arxiv-out");
    fill(box, el("p", { class: "muted" }, `Harvesting up to 25 papers from ${provider} for "${q}"…`));
    try {
      const data = await api("/api/research/harvest", { method: "POST", body: { query: q, max_papers: 25, provider } });
      toast(`Harvested ${data.added} papers for "${q}".`, "ok");
      if (KF.refreshSources) KF.refreshSources();
      const rows = (data.papers || []).map((p) => el("li", {}, `${p.id} — ${p.title}`));
      fill(box, el("p", {}, `Added ${data.added} papers to KB.`), rows.length ? el("ul", {}, ...rows) : null);
    } catch (err) {
      toast(err.message, "error");
      fill(box, el("p", { class: "muted" }, err.message));
    } finally {
      setLoading(btn, false);
    }
  }

  async function askGraph(e) {
    e.preventDefault();
    const question = $("#res-ask-q").value.trim();
    if (!question) return;
    const box = $("#res-ask-out");
    fill(box, el("p", { class: "muted" }, "Querying claim graph…"));
    try {
      const data = await api("/api/research/ask", { method: "POST", body: { question, k: 8 } });
      const ans = data.answer ? el("p", {}, data.answer) : el("p", { class: "muted" }, "Model not configured; showing retrieved claims.");
      const claims = (data.claims || []).map((c) =>
        el("li", {}, `${c.s_name} ${c.p} ${c.o_name} (${Math.round((c.p_true || 0) * 100)}%)`)
      );
      fill(box, ans, claims.length ? el("ul", {}, ...claims) : null);
    } catch (err) {
      fill(box, el("p", { class: "muted" }, err.message));
    }
  }

  async function findPath(e) {
    e.preventDefault();
    const a = $("#res-path-a").value.trim();
    const b = $("#res-path-b").value.trim();
    if (!a || !b) return;
    const box = $("#res-path-out");
    fill(box, el("p", { class: "muted" }, `Tracing belief path: ${a} → ${b}…`));
    try {
      const data = await api("/api/research/path", { method: "POST", body: { a, b } });
      highlightedEdgeKeys = new Set((data.steps || []).map((st) => `${st.claim.s}|${st.claim.p}|${st.claim.o}`));
      const items = (data.steps || []).map((st) =>
        el("li", {}, `${st.claim.s_name} ${st.claim.p} ${st.claim.o_name} (${Math.round((st.claim.p_true || 0) * 100)}%)`)
      );
      fill(box, el("p", {}, `Joint belief: ${Math.round((data.p || 0) * 100)}%`), el("ul", {}, ...items));
      if (lastAnalysis) renderAnalysis(lastAnalysis, lastGraphStats);
    } catch (err) {
      fill(box, el("p", { class: "muted" }, err.message));
    }
  }

  async function diffSources(e) {
    e.preventDefault();
    const source_a = $("#res-diff-a").value.trim();
    const source_b = $("#res-diff-b").value.trim();
    if (!source_a || !source_b) return;
    const box = $("#res-diff-out");
    fill(box, el("p", { class: "muted" }, `Comparing ${source_a} vs ${source_b}…`));
    try {
      const d = await api("/api/research/diff", { method: "POST", body: { source_a, source_b } });
      const divs = (d.divergences || []).map((x) =>
        el("li", {}, `${x.s_name} ${x.p}: ${x.a_values.join(", ")} vs ${x.b_values.join(", ")}`)
      );
      fill(
        box,
        el("p", {}, `Shared: ${(d.shared || []).length} · Divergences: ${divs.length} · Only A: ${(d.only_a || []).length} · Only B: ${(d.only_b || []).length}`),
        divs.length ? el("ul", {}, ...divs) : null
      );
    } catch (err) {
      fill(box, el("p", { class: "muted" }, err.message));
    }
  }

  $("#res-extract")?.addEventListener("click", runExtract);
  $("#res-analyze")?.addEventListener("click", runAnalyze);
  $("#res-export-cypher")?.addEventListener("click", () => exportGraph("cypher", "knowledge_forge.cypher"));
  $("#res-export-nq")?.addEventListener("click", () => exportGraph("nquads", "knowledge_forge.nq"));
  $("#res-export-bundle")?.addEventListener("click", exportBundle);
  $("#res-clear")?.addEventListener("click", runClear);
  $("#res-harvest")?.addEventListener("click", harvestTopic);
  $("#res-arxiv-form")?.addEventListener("submit", searchArxiv);
  $("#res-ask-form")?.addEventListener("submit", askGraph);
  $("#res-path-form")?.addEventListener("submit", findPath);
  $("#res-diff-form")?.addEventListener("submit", diffSources);
  loadExtractors();
})();
