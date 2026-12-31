/* Research workbench POC: arXiv search/add, quad extraction, Bayesian claim beliefs, disputes, and entity merges. */
(() => {
  "use strict";
  const KF = window.KF;
  const { $, el, fill, api, toast, setLoading } = KF;

  const out = () => $("#res-out");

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

  function renderAnalysis(data) {
    const claims = data.claims || [];
    const conflicts = data.conflicts || [];
    const merges = data.merges || [];
    const ambiguous = data.ambiguous || [];

    const summary = el(
      "div",
      { class: "notice" },
      `Quads: ${data.quads || 0} (fallback: ${data.fallback_quads || 0}) · ` +
        `Entities: ${(data.entities || []).length} · Claims: ${claims.length} · ` +
        `Contested: ${conflicts.length} · Merges: ${merges.length}`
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

    const mergeItems = merges.slice(0, 10).map((m) =>
      el("li", {}, `${m.a} ↔ ${m.b} (${m.score}, ${m.reason})`)
    );

    const ambItems = ambiguous.slice(0, 10).map((a) =>
      el("li", {}, `${a.name} → candidates: ${(a.candidates || []).join(", ")}`)
    );

    fill(
      out(),
      summary,
      el("h3", {}, "Top claims"),
      claimItems.length ? el("ul", {}, ...claimItems) : el("p", { class: "muted" }, "No claims yet."),
      el("h3", {}, "Contested claims"),
      conflictItems.length ? el("ul", {}, ...conflictItems) : el("p", { class: "muted" }, "No contested claims."),
      el("h3", {}, "Entity merges & ambiguous queue"),
      mergeItems.length ? el("ul", {}, ...mergeItems) : el("p", { class: "muted" }, "No merges yet."),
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

  $("#res-extract")?.addEventListener("click", runExtract);
  $("#res-analyze")?.addEventListener("click", runAnalyze);
  $("#res-clear")?.addEventListener("click", runClear);
  $("#res-arxiv-form")?.addEventListener("submit", searchArxiv);
  $("#res-ask-form")?.addEventListener("submit", askGraph);
  loadExtractors();
})();
