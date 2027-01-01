/* Research workbench: arXiv search/add, quad extraction, interactive SVG claim graph, Bayesian modelling, EIG queue & Neo4j Cypher export. */
(() => {
  "use strict";
  const KF = window.KF;
  const { $, el, fill, api, toast, setLoading, download } = KF;
  const NS = "http://www.w3.org/2000/svg";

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

  function renderClaimGraph(entities, claims, onSelectEntity) {
    if (!entities.length) return el("p", { class: "muted" }, "No entities to graph yet.");
    const topEnts = entities.slice(0, 18);
    const ids = new Set(topEnts.map((e) => e.id));
    const w = 720, h = 320, cx = w / 2, cy = h / 2, r = Math.min(w, h) * 0.36;
    const pos = new Map();
    topEnts.forEach((e, i) => {
      const a = (i / topEnts.length) * Math.PI * 2 - Math.PI / 2;
      pos.set(e.id, { x: cx + Math.cos(a) * r, y: cy + Math.sin(a) * r, ent: e });
    });

    const svg = svgEl("svg", { viewBox: `0 0 ${w} ${h}`, width: "100%", height: "320", class: "kf-res-svg" });
    for (const c of claims.slice(0, 35)) {
      if (!ids.has(c.s) || !ids.has(c.o)) continue;
      const a = pos.get(c.s), b = pos.get(c.o);
      const color = c.status === "contested" ? "#b91c1c" : c.p_true >= 0.85 ? "#15803d" : c.p_true >= 0.6 ? "#b45309" : "#64748b";
      svg.appendChild(svgEl("line", {
        x1: a.x, y1: a.y, x2: b.x, y2: b.y,
        stroke: color, "stroke-width": String(1 + (c.p_true || 0.3) * 2), "stroke-opacity": "0.65",
      }));
      const mx = (a.x + b.x) / 2, my = (a.y + b.y) / 2;
      const lbl = svgEl("text", { x: mx, y: my, "font-size": "9", fill: "currentColor", "text-anchor": "middle" });
      lbl.textContent = c.p;
      svg.appendChild(lbl);
    }
    for (const { x, y, ent } of pos.values()) {
      const g = svgEl("g", { style: "cursor:pointer" });
      g.appendChild(svgEl("circle", { cx: x, cy: y, r: String(Math.min(18, 9 + (ent.mentions || 1))), fill: "#2f4a63" }));
      const txt = svgEl("text", { x, y: y - 14, "font-size": "11", fill: "currentColor", "text-anchor": "middle" });
      txt.textContent = ent.name.slice(0, 24);
      g.appendChild(txt);
      g.addEventListener("click", () => onSelectEntity(ent.name));
      svg.appendChild(g);
    }
    return svg;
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

  function renderAnalysis(data) {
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

    const graphBox = el("div", { class: "card" },
      el("h3", {}, "Claim graph (click a node for dossier)"),
      renderClaimGraph(data.entities || [], claims, showDossier),
      el("div", { id: "res-dossier", class: "muted" }, "Click any node to inspect its dossier.")
    );

    const srcItems = sources.map(([s, r]) => el("li", {}, `${s}: reliability ${Math.round(r * 100)}%`));
    const poolItems = pools.map((p) =>
      el("li", {}, `${p.s_name} ${p.p}: mean=${p.pooled_mean} ± ${p.std} (I²=${p.i2}, n=${p.n})` +
        (p.outliers && p.outliers.length ? ` · OUTLIERS: ${p.outliers.map((o) => o.value).join(", ")}` : ""))
    );
    const eigItems = eig.slice(0, 6).map((c) =>
      el("li", {}, `EIG ${c.eig}: ${c.s_name} ${c.p} ${c.o_name} (${Math.round((c.p_true || 0) * 100)}%)`)
    );

    const claimItems = claims.slice(0, 25).map((c) => {
      const pct = Math.round((c.p_true || 0) * 100);
      const quote = c.evidence && c.evidence[0] && c.evidence[0].quote ? ` — "${c.evidence[0].quote}"` : "";
      return el(
        "li",
        {},
        el("strong", {}, `${c.s_name} `),
        el("code", {}, c.p),
        el("strong", {}, ` ${c.o_name}`),
        ` · ${pct}% (${c.status || "unknown"})`,
        el("span", { class: "muted" }, quote)
      );
    });

    const conflictItems = conflicts.slice(0, 10).map((g) => {
      const vals = (g.values || []).map((v) => `${v.o_name} (${Math.round(v.p_true * 100)}%)`).join(" vs ");
      return el("li", {}, el("strong", {}, `${g.s_name} ${g.p}: `), vals);
    });

    const mergeItems = merges.slice(0, 10).map((m) => el("li", {}, `${m.a} ↔ ${m.b} (${m.score}, ${m.reason})`));
    const varItems = variants.slice(0, 10).map((v) => el("li", {}, `${v.from} —[variant_of]→ ${v.to}`));
    const ambItems = ambiguous.slice(0, 10).map((a) => el("li", {}, `${a.name} → ${(a.candidates || []).join(", ")}`));

    const synBox = el("div", { id: "res-syn-out", class: "muted" }, "Loading literature synthesis & research gaps…");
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
          el("h4", {}, `Literature synthesis: ${rep.length} replicated claims · ${gaps.length} research gaps`),
          rep.length ? el("ul", {}, ...rep) : el("p", { class: "muted" }, "No multi-paper replicated claims yet."),
          gaps.length ? el("ul", {}, ...gaps) : el("p", { class: "muted" }, "No untested method-dataset gaps found yet.")
        );
      })
      .catch(() => { /* optional */ });

    fill(
      out(),
      summary,
      graphBox,
      el("h3", {}, "Literature synthesis & research gaps"),
      synBox,
      el("h3", {}, "Bayesian modelling: source reliability, numeric pooling & EIG queue"),
      srcItems.length ? el("ul", {}, ...srcItems) : null,
      poolItems.length ? el("ul", {}, ...poolItems) : el("p", { class: "muted" }, "No pooled numeric claims yet."),
      eigItems.length ? el("ul", {}, ...eigItems) : null,
      el("h3", {}, "Top claims"),
      claimItems.length ? el("ul", {}, ...claimItems) : el("p", { class: "muted" }, "No claims yet."),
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
      const data = await api("/api/research/analyze", { method: "POST", body: { top: 50 } });
      renderAnalysis(data);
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

  async function runClear() {
    try {
      await api("/api/research/clear", { method: "POST", body: {} });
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

  async function harvestTopic() {
    const q = $("#res-arxiv-q").value.trim();
    if (!q) return toast("Enter a topic query first.", "error");
    const btn = $("#res-harvest");
    setLoading(btn, true);
    const box = $("#res-arxiv-out");
    fill(box, el("p", { class: "muted" }, `Harvesting up to 25 papers for "${q}"…`));
    try {
      const data = await api("/api/research/harvest", { method: "POST", body: { query: q, max_papers: 25, provider: "arxiv" } });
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

  $("#res-extract")?.addEventListener("click", runExtract);
  $("#res-analyze")?.addEventListener("click", runAnalyze);
  $("#res-export-cypher")?.addEventListener("click", () => exportGraph("cypher", "knowledge_forge.cypher"));
  $("#res-export-nq")?.addEventListener("click", () => exportGraph("nquads", "knowledge_forge.nq"));
  $("#res-clear")?.addEventListener("click", runClear);
  $("#res-harvest")?.addEventListener("click", harvestTopic);
  $("#res-arxiv-form")?.addEventListener("submit", searchArxiv);
  $("#res-ask-form")?.addEventListener("submit", askGraph);
  loadExtractors();
})();
