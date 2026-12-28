    (() => {
        const API = "";  // same-origin
        const $ = (id) => document.getElementById(id);

        marked.setOptions({ breaks: true, gfm: true });
        function renderMd(text) {
            const html = DOMPurify.sanitize(marked.parse(text || ""));
            if (!html.includes("<table")) return html;
            // Wrap tables so wide ones scroll horizontally instead of breaking page layout.
            const tmp = document.createElement("div");
            tmp.innerHTML = html;
            tmp.querySelectorAll("table").forEach((t) => {
                const wrap = document.createElement("div");
                wrap.className = "table-scroll";
                t.replaceWith(wrap);
                wrap.appendChild(t);
            });
            return tmp.innerHTML;
        }

        function applyCitations(html, map, refByNum) {
            if (!map || !Object.keys(map).length) return html;
            // Code, $math$ and tags are left alone. A bracket glued to a name or symbol
            // (matrix[1], σ[1], f(x)[1]) or following an operator (x = [1]) is notation,
            // so a citation needs a space or punctuation before it.
            const re = /(<(pre|code)\b[^>]*>[\s\S]*?<\/\2>|<[^>]*>|\$\$[\s\S]*?\$\$|\$(?!\s)[^$<\n]*(?<!\s)\$(?!\d))|(?<![\p{L}\p{M}\p{N}_\]\[\}]|[\p{L}\p{N}_]\([^()<>]*\)|[=+*\/^{]\s*)((?:\[\d{1,2}\])+)(?!\()/gu;
            return html.replace(re, (m, skip, _tag, run) => {
                if (skip) return skip;
                return run.replace(/\[(\d{1,2})\]/g, (c, n) => cite(c, n));
            });

            function cite(m, n) {
                const g = map[Number(n)];
                if (!g) return m;
                const ref = refByNum && refByNum[g];
                if (ref && ref.url) {
                    const label = escapeHtml(ref.file || ref.url);
                    return `<sup class="cite"><a href="${escapeHtml(ref.url)}" target="_blank" rel="noopener" title="Source: ${label}">${g}</a></sup>`;
                }
                return `<sup class="cite"><a href="#ref-${g}" title="Jump to reference">${g}</a></sup>`;
            }
        }

        const TOPIC_CHIPS = [
            "What is a transformer?",
            "How does machine learning work?",
            "How does retrieval-augmented generation work?",
            "Explain neural networks",
            "What are diffusion models?",
            "What is the Turing test?",
            "What is a large language model?",
            "What is AI alignment?",
        ];
        const RANDOM_TOPICS = TOPIC_CHIPS.concat([
            "What is reinforcement learning?",
            "Explain backpropagation",
            "What is computer vision?",
            "What is natural language processing?",
            "Explain the attention mechanism",
            "What is overfitting?",
            "What is a generative adversarial network?",
            "Explain supervised versus unsupervised learning",
            "What is artificial general intelligence?",
            "What is prompt engineering?",
            "Explain gradient descent",
            "What is a vector embedding?",
        ]);

        const DID_YOU_KNOW = [
            "The term \"Artificial Intelligence\" was coined by John McCarthy for the 1956 Dartmouth Workshop, widely considered the field's founding event.",
            "ELIZA, built in 1966 by Joseph Weizenbaum, simulated a psychotherapist and convinced some users they were talking to a real person — decades before the term \"chatbot\" existed.",
            "The Turing Test was proposed by Alan Turing in his 1950 paper \"Computing Machinery and Intelligence\" as a way to ask \"can machines think?\" without defining \"thinking\".",
            "In 1997, IBM's Deep Blue became the first computer to beat a reigning world chess champion, Garry Kasparov, in a full match.",
            "The 2012 ImageNet competition win by AlexNet — a deep convolutional network — is widely credited with kicking off the modern deep learning boom.",
            "\"Attention Is All You Need\", the 2017 paper that introduced the transformer architecture, now underpins nearly every modern large language model.",
            "AlphaGo defeated world champion Lee Sedol at Go in 2016 — a game once thought too intuitive for computers to master.",
            "DeepMind's AlphaFold made headlines in 2020 for predicting protein 3D structures with accuracy rivaling years of lab work.",
            "The backpropagation algorithm that trains most neural networks today was popularized in a 1986 paper by Rumelhart, Hinton, and Williams.",
            "GPT-3, released in 2020 with 175 billion parameters, demonstrated that scaling language models could produce surprisingly general-purpose behavior.",
            "ChatGPT reached an estimated 100 million users within two months of its November 2022 launch — one of the fastest consumer adoptions of any application.",
            "Word embeddings like word2vec (2013) showed that vector arithmetic on words could capture meaning: \"king\" − \"man\" + \"woman\" ≈ \"queen\".",
            "The Perceptron, an early neural network model, was introduced by Frank Rosenblatt in 1958 — and could already learn to classify simple images.",
            "Retrieval-augmented generation (RAG), the approach this app uses, was formalized in a 2020 paper as a way to ground language models in external documents instead of relying purely on memorized weights.",
            "Stable Diffusion's 2022 open-source release put high-quality text-to-image generation on consumer hardware for the first time.",
            "BERT, released by Google in 2018, was among the first models to show that pretraining on unlabeled text then fine-tuning could beat task-specific architectures across the board.",
        ];

        const state = {
            indexLoaded: false,
            serverOnline: false,
            sending: false,
            persona: "archivist",
            topic: "",
            stayOnTopic: false,
            personaList: [],
            turns: [],
            nextTurnId: 1,
            lastReferences: [],
            currentHistoryId: null,
            view: "hero",
        };

        const sessionId = Math.random().toString(36).slice(2, 8).toUpperCase();
        $("bootTime").textContent = nowStamp();

        // ─── Local persistence (history + notebook) ───
        const LS_HISTORY_KEY = "archive.history.v1";
        const LS_NOTEBOOK_KEY = "archive.notebook.v1";
        const HISTORY_LIMIT = 30;

        function generateId() {
            return "h" + Date.now().toString(36) + Math.random().toString(36).slice(2, 8);
        }
        function loadHistoryList() {
            try { return JSON.parse(localStorage.getItem(LS_HISTORY_KEY) || "[]"); } catch { return []; }
        }
        function saveHistoryList(list) {
            try { localStorage.setItem(LS_HISTORY_KEY, JSON.stringify(list)); } catch { /* storage unavailable */ }
        }
        function loadNotebook() {
            try { return JSON.parse(localStorage.getItem(LS_NOTEBOOK_KEY) || "[]"); } catch { return []; }
        }
        function saveNotebook(list) {
            try { localStorage.setItem(LS_NOTEBOOK_KEY, JSON.stringify(list)); } catch { /* storage unavailable */ }
        }
        function timeAgo(ts) {
            const s = Math.max(0, Math.floor((Date.now() - ts) / 1000));
            if (s < 60) return "just now";
            const m = Math.floor(s / 60);
            if (m < 60) return m + "m ago";
            const h = Math.floor(m / 60);
            if (h < 24) return h + "h ago";
            return Math.floor(h / 24) + "d ago";
        }

        function persistCurrentArticle() {
            if (!state.turns.length || !state.currentHistoryId) return;
            const list = loadHistoryList();
            const idx = list.findIndex((h) => h.id === state.currentHistoryId);
            const snapshot = {
                id: state.currentHistoryId,
                title: deriveTitle(state.topic || state.turns[0].question),
                topic: state.topic,
                persona: state.persona,
                stayOnTopic: state.stayOnTopic,
                turns: state.turns.map((t) => ({
                    id: t.id,
                    question: t.question,
                    sectionTitle: t.sectionTitle,
                    markdown: t.markdown,
                    sourcesRaw: t.sourcesRaw,
                    usedWiki: t.usedWiki,
                    suggestions: t.suggestions,
                    persona: t.persona,
                    status: "done",
                    error: t.error,
                    ts: t.ts,
                })),
                updatedAt: Date.now(),
            };
            if (idx === -1) list.unshift(snapshot); else list[idx] = snapshot;
            list.sort((a, b) => b.updatedAt - a.updatedAt);
            saveHistoryList(list.slice(0, HISTORY_LIMIT));
            renderHistoryList();
        }

        function renderHistoryList() {
            const wrap = $("historyList");
            const list = loadHistoryList();
            if (!list.length) {
                wrap.innerHTML = `<p class="empty-state">No past articles yet.</p>`;
                return;
            }
            wrap.innerHTML = list.map((h) => `
                <div class="history-item${h.id === state.currentHistoryId ? " active" : ""}" data-id="${escapeHtml(h.id)}" role="button" tabindex="0">
                    <div class="history-title">${escapeHtml(h.title)}</div>
                    <div class="history-meta">${h.turns.length} section${h.turns.length === 1 ? "" : "s"} · ${timeAgo(h.updatedAt)}</div>
                    <button type="button" class="history-remove" data-id="${escapeHtml(h.id)}" title="Remove from history">×</button>
                </div>
            `).join("");
            wrap.querySelectorAll(".history-item").forEach((el) => {
                el.addEventListener("click", () => openHistoryItem(el.dataset.id));
                el.addEventListener("keydown", (e) => {
                    if (e.target === el && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); openHistoryItem(el.dataset.id); }
                });
            });
            wrap.querySelectorAll(".history-remove").forEach((btn) => {
                btn.addEventListener("click", (e) => {
                    e.stopPropagation();
                    const id = btn.dataset.id;
                    if (state.sending && state.currentHistoryId === id) { toast("Wait for the current answer to finish.", ""); return; }
                    saveHistoryList(loadHistoryList().filter((h) => h.id !== id));
                    if (state.currentHistoryId === id) newArticle(); else renderHistoryList();
                });
            });
        }

        function openHistoryItem(id) {
            if (state.sending) return;
            const item = loadHistoryList().find((h) => h.id === id);
            if (!item) return;
            state.turns = item.turns.map((t) => ({ ...t }));
            state.nextTurnId = state.turns.reduce((m, t) => Math.max(m, t.id), 0) + 1;
            state.topic = item.topic || "";
            state.persona = item.persona || state.persona;
            state.stayOnTopic = !!item.stayOnTopic;
            state.currentHistoryId = item.id;

            $("topicInput").value = state.topic;
            if (state.personaList.some((p) => p.id === state.persona)) $("personaSelect").value = state.persona;
            updatePersonaBlurb();
            $("topicToggle").classList.toggle("on", state.stayOnTopic);
            $("topicToggle").setAttribute("aria-checked", state.stayOnTopic);

            setView("article");
            rebuildArticle();
            renderHistoryList();
            logEntry("HIST", "opened “" + item.title + "”", "warn");
        }

        function notebookKeyFor(historyId, turnId) { return (historyId || "x") + ":" + turnId; }
        function isPinned(historyId, turnId) {
            return loadNotebook().some((n) => n.key === notebookKeyFor(historyId, turnId));
        }
        function togglePin(turn) {
            const key = notebookKeyFor(state.currentHistoryId, turn.id);
            const list = loadNotebook();
            const idx = list.findIndex((n) => n.key === key);
            if (idx !== -1) {
                list.splice(idx, 1);
            } else {
                list.unshift({
                    key,
                    historyId: state.currentHistoryId,
                    articleTitle: deriveTitle(state.topic || state.turns[0].question),
                    sectionTitle: turn.sectionTitle,
                    question: turn.question,
                    markdown: turn.markdown,
                    sourcesRaw: turn.sourcesRaw,
                    usedWiki: turn.usedWiki,
                    ts: turn.ts,
                    savedAt: Date.now(),
                });
            }
            saveNotebook(list);
            updateNotebookBadge();
            rebuildArticle();
        }
        function updateNotebookBadge() {
            const n = loadNotebook().length;
            $("notebookBtn").textContent = n ? `Notebook (${n})` : "Notebook";
        }

        function renderNotebookView() {
            const list = loadNotebook();
            const wrap = $("notebookView");
            if (!list.length) {
                wrap.innerHTML = `
                    <div class="article-eyebrow">Your saved sections</div>
                    <h1>Notebook</h1>
                    <p class="empty-state" style="margin-top: 20px;">Nothing pinned yet. Click ☆ Pin under any answer to save it here.</p>
                `;
                return;
            }
            wrap.innerHTML = `
                <div class="article-eyebrow">Your saved sections</div>
                <h1>Notebook</h1>
                <div class="article-byline">${list.length} pinned section${list.length === 1 ? "" : "s"}</div>
                <div class="sections" id="notebookSections"></div>
            `;
            const container = wrap.querySelector("#notebookSections");
            const historyIds = new Set(loadHistoryList().map((h) => h.id));
            list.forEach((n) => {
                const map = {};
                const refByNum = {};
                (n.sourcesRaw || []).forEach((s, i) => { map[i + 1] = i + 1; refByNum[i + 1] = s; });
                const sec = document.createElement("section");
                sec.className = "entry-section" + (n.usedWiki ? " wiki" : "");
                sec.innerHTML = `
                    <div class="section-head">
                        <h2>${escapeHtml(n.sectionTitle)}</h2>
                        ${n.usedWiki ? '<span class="badge-wiki">Wikipedia</span>' : ""}
                    </div>
                    <p class="section-caption">From <em>${escapeHtml(n.articleTitle)}</em> · pinned ${timeAgo(n.savedAt)}</p>
                    <div class="section-body">${applyCitations(renderMd(n.markdown), map, refByNum)}</div>
                    ${(n.sourcesRaw || []).length ? `<ol class="notebook-refs">${n.sourcesRaw.map((s) => `
                        <li>
                            ${s.url ? `<a href="${escapeHtml(s.url)}" target="_blank" rel="noopener">${escapeHtml(s.file || s.url)}</a>` : `<span class="ref-file">${escapeHtml(s.file || "document")}</span>`}
                            <span class="ref-score">match ${Math.round((s.score || 0) * 100)}%</span>
                        </li>`).join("")}</ol>` : ""}
                    <div class="entry-actions" style="opacity: 1;">
                        <button type="button" class="openArticleBtn"${historyIds.has(n.historyId) ? "" : " disabled title=\"Original article no longer in history\""}>Open article</button>
                        <button type="button" class="removeBtn">Remove</button>
                    </div>
                `;
                sec.querySelector(".removeBtn").addEventListener("click", () => {
                    saveNotebook(loadNotebook().filter((x) => x.key !== n.key));
                    updateNotebookBadge();
                    renderNotebookView();
                });
                sec.querySelector(".openArticleBtn").addEventListener("click", () => openHistoryItem(n.historyId));
                container.appendChild(sec);
            });
        }

        // ─── Boot ───
        async function loadPersonas() {
            try {
                const r = await fetch(`${API}/personas`);
                const d = await r.json();
                state.personaList = d.personas;
                state.persona = d.default;
                const sel = $("personaSelect");
                sel.innerHTML = "";
                d.personas.forEach((p) => {
                    const opt = document.createElement("option");
                    opt.value = p.id;
                    opt.textContent = p.name;
                    opt.title = p.blurb;
                    if (p.id === d.default) opt.selected = true;
                    sel.appendChild(opt);
                });
                updatePersonaBlurb();
            } catch {
                // server not up yet; checkStatus will retry
            }
        }

        function updatePersonaBlurb() {
            const p = state.personaList.find((x) => x.id === state.persona);
            $("personaBlurb").textContent = p ? p.blurb : "";
        }

        async function checkStatus() {
            try {
                const r = await fetch(`${API}/status`);
                const d = await r.json();
                state.serverOnline = true;
                state.indexLoaded = d.index_loaded;
                $("metaDocs").textContent = d.documents ?? (d.index_loaded ? "?" : "—");
            } catch {
                state.serverOnline = false;
                state.indexLoaded = false;
            }
            updateStatus();
        }

        function updateStatus() {
            const disabled = !state.serverOnline || !state.indexLoaded || state.sending;

            if (!state.serverOnline) {
                $("indexState").className = "index-state offline";
                $("indexStateText").textContent = "Server unreachable";
            } else if (state.indexLoaded) {
                $("indexState").className = "index-state ready";
                $("indexStateText").textContent = "Ready";
            } else {
                $("indexState").className = "index-state warn";
                $("indexStateText").textContent = "No documents loaded yet";
            }

            ["heroSearchInput", "heroSearchBtn", "userInput", "sendBtn", "randomBtn"].forEach((id) => {
                $(id).disabled = disabled;
            });
            $("inputFrame").classList.toggle("disabled", disabled);
            $("heroSearchFrame").classList.toggle("disabled", disabled);
        }

        // ─── Document loading ───
        async function loadIndex() {
            logEntry("LOAD", "loading documents", "warn");
            try {
                const r = await fetch(`${API}/load-index`, { method: "POST" });
                const d = await r.json();
                if (d.success) {
                    state.indexLoaded = true;
                    if (d.documents !== undefined) $("metaDocs").textContent = d.documents ?? "?";
                    updateStatus();
                    toast("Documents loaded.", "ok");
                    logEntry("OK", "documents loaded", "ok");
                } else {
                    toast(d.message, "err");
                    logEntry("ERR", d.message || "load failed", "err");
                }
            } catch (e) {
                toast("Server unreachable: " + e.message, "err");
                logEntry("ERR", "connection failed", "err");
            }
        }

        async function buildIndex() {
            toast("Reading your documents — this may take a moment.", "");
            logEntry("BUILD", "rebuild started", "warn");
            try {
                const r = await fetch(`${API}/build-index`, { method: "POST" });
                const d = await r.json();
                if (d.success) {
                    state.indexLoaded = true;
                    if (d.documents !== undefined) $("metaDocs").textContent = d.documents ?? "?";
                    updateStatus();
                    toast("Documents ready.", "ok");
                    logEntry("OK", "rebuild complete", "ok");
                } else {
                    toast(d.message || d.detail || "Rebuild failed", "err");
                    logEntry("ERR", d.message || d.detail || "build failed", "err");
                }
            } catch (e) {
                toast("Server unreachable: " + e.message, "err");
                logEntry("ERR", "connection failed", "err");
            }
        }

        // ─── Article model ───
        function deriveTitle(raw) {
            let t = (raw || "").trim();
            t = t.replace(/^(what is|what are|what's|who is|who was|who's|how does|how do|explain|describe|define|tell me about)\s+/i, "");
            t = t.replace(/[?.!]+$/, "").trim();
            if (!t) return "Untitled";
            return t.charAt(0).toUpperCase() + t.slice(1);
        }
        function deriveSectionTitle(raw) {
            let t = deriveTitle(raw);
            if (t.length > 70) t = t.slice(0, 67) + "…";
            return t;
        }

        function buildHistoryPayload(excludeTurnId) {
            const out = [];
            for (const t of state.turns) {
                // Failed or unfinished turns are not conversation: send neither half.
                if (t.id === excludeTurnId || t.error || t.status !== "done" || !t.markdown) continue;
                out.push({ role: "user", content: t.question });
                out.push({ role: "assistant", content: t.markdown });
            }
            return out;
        }

        function setView(view) {
            state.view = view;
            $("hero").style.display = view === "hero" ? "" : "none";
            $("article").style.display = view === "article" ? "" : "none";
            $("notebookView").style.display = view === "notebook" ? "" : "none";
            $("dock").style.display = view === "article" ? "" : "none";
            setNavOpen(false);
            $("reader").classList.toggle("is-hero", view === "hero");
            if (view !== "article") $("reader").scrollTop = 0;
            refreshActionAvailability();
        }
        function setNavOpen(open) {
            document.querySelector(".app").classList.toggle("nav-open", open);
            $("menuBtn").setAttribute("aria-expanded", open);
        }
        function refreshActionAvailability() {
            const enabled = state.view === "article" && state.turns.length > 0;
            $("exportBtn").disabled = !enabled;
            $("printBtn").disabled = !enabled;
        }

        function rebuildArticle() {
            const references = [];
            const seen = new Map();
            const citationMaps = new Map();

            state.turns.forEach((t) => {
                const map = {};
                (t.sourcesRaw || []).forEach((s, i) => {
                    const key = s.url ? "u:" + s.url : "f:" + (s.file || "") + "::" + (s.text || "").slice(0, 80);
                    let num = seen.get(key);
                    if (num === undefined) {
                        num = references.length + 1;
                        seen.set(key, num);
                        references.push({ num, file: s.file, url: s.url, text: s.text, score: s.score });
                    }
                    map[i + 1] = num;
                });
                citationMaps.set(t.id, map);
            });

            state.lastReferences = references;
            renderArticleHead();
            renderInfobox(references);
            renderToc();
            renderSections(citationMaps);
            renderFollowups();
            renderReferencesList(references);
            refreshActionAvailability();
        }

        function renderFollowups() {
            const wrap = $("followupsWrap");
            const last = state.turns[state.turns.length - 1];
            const suggestions = last && last.status === "done" && !last.error ? (last.suggestions || []) : [];
            if (!suggestions.length) { wrap.innerHTML = ""; return; }
            wrap.innerHTML = `
                <div class="followups-head">Where would you like to go next?</div>
                <div class="followups-grid">
                    ${suggestions.map((q) => `
                        <button type="button" class="followup-card">
                            <span>${escapeHtml(q)}</span>
                            <span class="followup-arrow">↪</span>
                        </button>
                    `).join("")}
                </div>
            `;
            wrap.querySelectorAll(".followup-card").forEach((btn, i) => {
                btn.addEventListener("click", () => send(suggestions[i]));
            });
        }

        function renderArticleHead() {
            if (!state.turns.length) { $("articleHead").innerHTML = ""; return; }
            const title = deriveTitle(state.topic || state.turns[0].question);
            $("articleHead").innerHTML = `
                <h1>${escapeHtml(title)}</h1>
                <div class="article-byline">${escapeHtml(articleStyleLabel())} · ${state.turns.length} section${state.turns.length === 1 ? "" : "s"} · updated ${nowStamp()}</div>
            `;
        }

        function renderInfobox(references) {
            if (!state.turns.length) { $("infobox").innerHTML = ""; return; }
            const wikiTurns = state.turns.filter((t) => t.usedWiki).length;
            let origin = "Local corpus";
            if (wikiTurns === state.turns.length) origin = "Wikipedia";
            else if (wikiTurns > 0) origin = "Mixed";
            const scores = state.turns.flatMap((t) => (t.sourcesRaw || []).map((s) => s.score)).filter((n) => typeof n === "number");
            const bestScore = scores.length ? Math.max(...scores) : undefined;
            const title = deriveTitle(state.topic || state.turns[0].question);

            $("infobox").innerHTML = `
                <div class="infobox-title">${escapeHtml(title)}</div>
                <div class="row"><span class="k">Style</span><span class="v">${escapeHtml(articleStyleLabel())}</span></div>
                <div class="row"><span class="k">Source</span><span class="v">${origin}</span></div>
                <div class="row"><span class="k">Sections</span><span class="v">${state.turns.length}</span></div>
                <div class="row"><span class="k">References</span><span class="v">${references.length}</span></div>
                ${bestScore !== undefined ? `<div class="row"><span class="k">Match</span><span class="v">${Math.round(bestScore * 100)}%</span></div>` : ""}
                <div class="row"><span class="k">Stays on topic</span><span class="v">${state.stayOnTopic ? "Yes" : "No"}</span></div>
            `;
        }

        function renderToc() {
            const wrap = $("tocWrap");
            if (state.turns.length < 2) { wrap.style.display = "none"; wrap.innerHTML = ""; return; }
            wrap.style.display = "block";
            wrap.innerHTML = `
                <div class="toc-title">Contents</div>
                <ol class="toc-list">
                    ${state.turns.map((t, i) => `<li><a href="#section-${i + 1}">${i + 1}. ${escapeHtml(t.sectionTitle)}</a></li>`).join("")}
                    ${state.lastReferences.length ? `<li class="toc-refs"><a href="#references">References</a></li>` : ""}
                </ol>
            `;
        }

        function renderSections(citationMaps) {
            const container = $("sections");
            container.innerHTML = "";
            const mixedStyles = new Set(state.turns.map((t) => t.persona || state.persona)).size > 1;
            const refByNum = {};
            state.lastReferences.forEach((r) => { refByNum[r.num] = r; });
            state.turns.forEach((t, idx) => {
                const map = citationMaps.get(t.id) || {};
                const isLast = idx === state.turns.length - 1;
                const sec = document.createElement("section");
                sec.className = "entry-section" + (t.usedWiki ? " wiki" : "") + (t.error ? " error" : "");
                sec.id = `section-${idx + 1}`;

                let bodyHtml;
                if (t.status === "streaming" && !t.markdown) {
                    bodyHtml = `<div class="thinking">Retrieving from corpus<span class="thinking-dots"><span></span><span></span><span></span></span></div>`;
                } else if (t.status === "streaming") {
                    bodyHtml = renderMd(t.markdown);
                } else {
                    bodyHtml = applyCitations(renderMd(t.markdown), map, refByNum);
                }

                sec.innerHTML = `
                    <div class="section-head">
                        <h2><span class="section-num">${idx + 1}</span>${escapeHtml(t.sectionTitle)}</h2>
                        ${t.usedWiki ? '<span class="badge-wiki">Wikipedia</span>' : ""}
                    </div>
                    <p class="section-caption">You asked <em>"${escapeHtml(t.question)}"</em> · ${t.ts}${mixedStyles ? " · " + escapeHtml(personaNameFor(t.persona || state.persona)) : ""}</p>
                    <div class="section-body"></div>
                    <div class="entry-actions"></div>
                `;
                sec.querySelector(".section-body").innerHTML = bodyHtml;
                t._bodyEl = sec.querySelector(".section-body");

                if (t.status === "done") {
                    const actions = sec.querySelector(".entry-actions");
                    const copyBtn = document.createElement("button");
                    copyBtn.type = "button";
                    copyBtn.textContent = "Copy";
                    copyBtn.addEventListener("click", () => copyTurn(t, copyBtn));
                    actions.appendChild(copyBtn);

                    const pinned = isPinned(state.currentHistoryId, t.id);
                    const pinBtn = document.createElement("button");
                    pinBtn.type = "button";
                    pinBtn.className = pinned ? "pinned" : "";
                    pinBtn.textContent = pinned ? "★ Pinned" : "☆ Pin";
                    pinBtn.title = pinned ? "Remove from notebook" : "Save this section to your notebook";
                    pinBtn.addEventListener("click", () => togglePin(t));
                    actions.appendChild(pinBtn);

                    if (isLast) {
                        const regenBtn = document.createElement("button");
                        regenBtn.type = "button";
                        regenBtn.textContent = "Regenerate";
                        regenBtn.addEventListener("click", () => regenerateTurn(t.id));
                        actions.appendChild(regenBtn);
                    }
                }

                container.appendChild(sec);
            });
        }

        function renderReferencesList(references) {
            const wrap = $("referencesWrap");
            if (!references.length) { wrap.innerHTML = ""; return; }
            wrap.innerHTML = `
                <h2 id="references">References</h2>
                <ol class="ref-list">
                    ${references.map((r) => `
                        <li id="ref-${r.num}" class="ref-item" tabindex="0" aria-expanded="false">
                            <div class="ref-head">
                                <span class="ref-title">${r.url
                                    ? `<a href="${escapeHtml(r.url)}" target="_blank" rel="noopener">${escapeHtml(r.file || r.url)}</a>`
                                    : `<span class="ref-file">${escapeHtml(r.file || "document")}</span>`}</span>
                                <span class="ref-score">match ${Math.round((r.score || 0) * 100)}%</span>
                            </div>
                            <div class="ref-snippet">${escapeHtml(r.text || "")}</div>
                        </li>
                    `).join("")}
                </ol>
            `;
            wrap.querySelectorAll(".ref-item").forEach((el) => {
                const toggle = () => el.setAttribute("aria-expanded", el.classList.toggle("expanded"));
                el.addEventListener("click", (e) => {
                    if (e.target.tagName === "A") return;
                    toggle();
                });
                el.addEventListener("keydown", (e) => {
                    if (e.target === el && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); toggle(); }
                });
            });
        }

        // ─── Ask / stream ───
        async function send(prefilled) {
            if (state.sending || !state.indexLoaded) return;
            const question = (prefilled ?? "").trim();
            if (!question) return;

            if (state.turns.length === 0) {
                if (!state.topic) {
                    state.topic = question;
                    $("topicInput").value = state.topic;
                }
                if (!state.currentHistoryId) state.currentHistoryId = generateId();
            }

            setView("article");

            const turn = {
                id: state.nextTurnId++,
                question,
                sectionTitle: deriveSectionTitle(question),
                markdown: "",
                sourcesRaw: [],
                usedWiki: false,
                suggestions: [],
                persona: state.persona,
                status: "streaming",
                error: false,
                ts: nowStamp(),
            };
            const historyPayload = buildHistoryPayload(turn.id);
            state.turns.push(turn);
            state.sending = true;
            updateStatus();
            rebuildArticle();
            scrollToBottom();

            const qNum = state.turns.length;
            logEntry("Q" + String(qNum).padStart(3, "0"), "querying corpus", "warn");

            // The answer is complete at "done"; follow-up suggestions arrive later on
            // the same stream, so unlock the reader here rather than at stream close.
            let finished = false;
            const finish = () => {
                if (finished) return;
                finished = true;
                turn.status = "done";
                state.sending = false;
                rebuildArticle();
                updateStatus();
                persistCurrentArticle();
                scrollToBottom();
                if (document.activeElement !== $("userInput")) $("userInput").focus();
            };

            try {
                const resp = await fetch(`${API}/chat`, {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({
                        question,
                        history: historyPayload,
                        stream: true,
                        persona: state.persona,
                        topic: state.topic,
                        stay_on_topic: state.stayOnTopic,
                    }),
                });
                if (!resp.ok) throw new Error("HTTP " + resp.status);

                const reader = resp.body.getReader();
                const decoder = new TextDecoder();
                let buf = "";
                while (true) {
                    const { value, done } = await reader.read();
                    if (done) break;
                    buf += decoder.decode(value, { stream: true });
                    const events = buf.split("\n\n");
                    buf = events.pop() || "";
                    for (const ev of events) {
                        const line = ev.split("\n").find((l) => l.startsWith("data: "));
                        if (!line) continue;
                        let payload;
                        try { payload = JSON.parse(line.slice(6)); } catch { continue; }

                        if (payload.type === "delta") {
                            turn.markdown += payload.text;
                            if (turn._bodyEl) turn._bodyEl.innerHTML = renderMd(turn.markdown);
                            scrollToBottom();
                        } else if (payload.type === "done") {
                            turn.sourcesRaw = payload.sources || [];
                            turn.usedWiki = !!payload.used_wikipedia;
                            logEntry("A" + String(qNum).padStart(3, "0"), "response received" + (turn.usedWiki ? " · wikipedia" : ""), "ok");
                            finish();
                        } else if (payload.type === "suggestions") {
                            turn.suggestions = payload.suggestions || [];
                            // Ignore if the reader has moved on (regenerated, new chat, other article).
                            if (state.turns.includes(turn)) {
                                renderFollowups();
                                if (!state.sending) persistCurrentArticle();
                            }
                        } else if (payload.type === "error") {
                            // After "done" the answer is complete and stays valid.
                            if (!finished) {
                                turn.markdown = "**Error:** " + payload.message;
                                turn.error = true;
                            }
                            logEntry("ERR", payload.message, "err");
                        }
                    }
                }
                if (!finished && !turn.error) throw new Error("connection closed before the answer finished");
            } catch (e) {
                if (!finished) {
                    turn.markdown += (turn.markdown ? "\n\n" : "") + "**Error:** " + e.message;
                    turn.error = true;
                }
                logEntry("ERR", "request failed: " + e.message, "err");
            } finally {
                finish();
            }
        }

        function regenerateTurn(turnId) {
            if (state.sending) return;
            const idx = state.turns.findIndex((t) => t.id === turnId);
            if (idx === -1) return;
            const { question } = state.turns[idx];
            state.turns.splice(idx, 1);
            rebuildArticle();
            send(question);
        }

        function copyTurn(turn, btn) {
            navigator.clipboard.writeText(turn.markdown).then(() => {
                const old = btn.textContent;
                btn.textContent = "Copied";
                setTimeout(() => (btn.textContent = old), 1200);
            }).catch(() => { btn.textContent = "Failed"; });
        }

        // ─── Navigation ───
        function newArticle() {
            // Resetting mid-answer would drop the streaming section before it is saved.
            if (state.sending) { toast("Wait for the current answer to finish.", ""); return; }
            state.turns = [];
            state.topic = "";
            state.currentHistoryId = null;
            $("topicInput").value = "";
            setView("hero");
            refreshFact();
            renderHistoryList();
            logEntry("NEW", "started a new chat", "warn");
        }

        function startNewArticle(question) {
            if (!question) return;
            state.turns = [];
            state.topic = "";
            state.currentHistoryId = null;
            $("topicInput").value = "";
            $("reader").scrollTop = 0;
            send(question);
        }

        function randomTopic() {
            if (state.sending || !state.indexLoaded) return;
            const q = RANDOM_TOPICS[Math.floor(Math.random() * RANDOM_TOPICS.length)];
            startNewArticle(q);
        }

        function exportArticle() {
            if (!state.turns.length) return;
            const title = deriveTitle(state.topic || state.turns[0].question);
            const lines = [`# ${title}`, "", `*The Archive · Persona: ${currentPersonaName()} · Session ${sessionId}*`, ""];
            state.turns.forEach((t, i) => {
                lines.push(`## ${i + 1}. ${t.sectionTitle}`, "", t.markdown, "");
            });
            if (state.lastReferences.length) {
                lines.push("## References", "");
                state.lastReferences.forEach((r) => {
                    lines.push(`${r.num}. ${r.file || "document"}${r.url ? " — " + r.url : ""}`);
                });
            }
            const blob = new Blob([lines.join("\n")], { type: "text/markdown" });
            const url = URL.createObjectURL(blob);
            const a = document.createElement("a");
            a.href = url;
            a.download = `archive-${sessionId}.md`;
            a.click();
            setTimeout(() => URL.revokeObjectURL(url), 0);  // revoking in the same tick can cancel the download in Firefox
            logEntry("EXP", "article exported", "ok");
        }

        // ─── Homepage widgets ───
        function refreshFact() {
            $("factText").textContent = DID_YOU_KNOW[Math.floor(Math.random() * DID_YOU_KNOW.length)];
        }

        // ─── Toast / log ───
        function toast(message, kind) {
            if (!message) return;
            const stack = $("toastStack");
            const el = document.createElement("div");
            el.className = "toast" + (kind ? " " + kind : "");
            el.textContent = message;
            stack.appendChild(el);
            setTimeout(() => {
                el.style.transition = "opacity 0.3s";
                el.style.opacity = "0";
                setTimeout(() => el.remove(), 300);
            }, 3200);
        }

        function logEntry(code, msg, kind) {
            const feed = $("logFeed");
            const el = document.createElement("div");
            el.className = "log-entry " + (kind || "");
            el.innerHTML = `<span class="time">${nowStamp()}</span><span class="msg">[${code}] ${escapeHtml(msg)}</span>`;
            feed.appendChild(el);
            feed.scrollTop = feed.scrollHeight;
        }

        // ─── Helpers ───
        function currentPersonaName() {
            return personaNameFor(state.persona);
        }
        function personaNameFor(id) {
            const p = state.personaList.find((x) => x.id === id);
            return p ? p.name : "The Archive";
        }
        // Turns carry the persona that actually generated them. Older saved turns
        // (before this was tracked) fall back to the article's current persona.
        function articleStyleLabel() {
            if (!state.turns.length) return currentPersonaName();
            const ids = new Set(state.turns.map((t) => t.persona || state.persona));
            if (ids.size > 1) return "Mixed";
            return personaNameFor([...ids][0]);
        }
        function nowStamp() { return new Date().toTimeString().slice(0, 8); }
        function escapeHtml(s) {
            return String(s)
                .replace(/&/g, "&amp;")
                .replace(/</g, "&lt;")
                .replace(/>/g, "&gt;")
                .replace(/"/g, "&quot;");
        }
        function autosize(el) {
            el.style.height = "auto";
            el.style.height = Math.min(el.scrollHeight, 200) + "px";
        }
        function updateCharCount() {
            $("charCount").textContent = $("userInput").value.length + " chars";
        }
        function scrollToBottom() {
            const el = $("reader");
            el.scrollTo({ top: el.scrollHeight, behavior: "smooth" });
        }

        // ─── Bindings ───
        const inputEl = $("userInput");
        inputEl.addEventListener("input", () => { autosize(inputEl); updateCharCount(); });
        inputEl.addEventListener("keydown", (e) => {
            if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                const q = inputEl.value.trim();
                inputEl.value = "";
                autosize(inputEl);
                updateCharCount();
                send(q);
            } else if (e.key === "Escape") {
                inputEl.value = "";
                autosize(inputEl);
                updateCharCount();
            }
        });
        $("sendBtn").addEventListener("click", () => {
            const q = inputEl.value.trim();
            inputEl.value = "";
            autosize(inputEl);
            updateCharCount();
            send(q);
        });

        $("heroSearchForm").addEventListener("submit", (e) => {
            e.preventDefault();
            const input = $("heroSearchInput");
            const q = input.value.trim();
            input.value = "";
            send(q);
        });

        $("loadBtn").addEventListener("click", loadIndex);
        $("buildBtn").addEventListener("click", buildIndex);
        $("newConvoBtn").addEventListener("click", newArticle);
        $("exportBtn").addEventListener("click", exportArticle);
        $("printBtn").addEventListener("click", () => window.print());
        $("randomBtn").addEventListener("click", randomTopic);
        $("factRefresh").addEventListener("click", refreshFact);
        $("notebookBtn").addEventListener("click", () => {
            setView("notebook");
            renderNotebookView();
        });

        $("personaSelect").addEventListener("change", (e) => {
            state.persona = e.target.value;
            updatePersonaBlurb();
            logEntry("PER", "style → " + currentPersonaName(), "warn");
        });
        $("topicInput").addEventListener("input", (e) => { state.topic = e.target.value.trim(); });
        $("topicToggle").addEventListener("click", () => {
            state.stayOnTopic = !state.stayOnTopic;
            $("topicToggle").classList.toggle("on", state.stayOnTopic);
            $("topicToggle").setAttribute("aria-checked", state.stayOnTopic);
            logEntry("TOPIC", state.stayOnTopic ? "anchored" : "free", "warn");
        });
        $("topicToggle").addEventListener("keydown", (e) => {
            if (e.key === "Enter" || e.key === " ") { e.preventDefault(); $("topicToggle").click(); }
        });
        $("menuBtn").addEventListener("click", () => {
            setNavOpen(!document.querySelector(".app").classList.contains("nav-open"));
        });

        document.addEventListener("keydown", (e) => {
            if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
                e.preventDefault();
                newArticle();
            }
        });

        // Boot
        refreshFact();
        renderHistoryList();
        updateNotebookBadge();
        (async () => {
            await loadPersonas();
            await checkStatus();
            setInterval(() => { if (!state.sending) checkStatus(); }, 8000);
        })();
    })();