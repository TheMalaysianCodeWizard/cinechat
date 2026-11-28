/* CineChat — conversational, proactive movie recommender (runs fully in the browser).
 *
 * Model: biased matrix factorization trained offline with ALS (model/build_model.py).
 * A new visitor's taste vector is solved here from their ratings ("fold-in"),
 * which is the same ridge-regression step ALS uses for users during training.
 * Extra signals: content similarity (genres + tags) and association rules
 * ("fans of X also liked Y") are used for ranking boosts and explanations.
 */
"use strict";

const S = {
  model: null, items: [], genres: [], k: 0, mu: 3.5, lam: 5,
  ratings: new Map(),       // item index -> stars (0.5..5)
  order: [],                // rating order, for undo
  hidden: new Set(), saved: new Set(),
  filters: { include: new Set(), exclude: new Set(), yMin: null, yMax: null },
  anchor: null,             // item index for "more like X"
  popW: 0.25,               // popularity weight (Familiar <-> Adventurous)
  proactive: true,
  page: 0, shown: [], user: null,
  lastInteraction: Date.now(), nudges: 0, idleFired: false,
  lastInsightAt: 0, bubbleWarnedFor: null,
  titleIndex: [],
};

// ---------------------------------------------------------------- utilities
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const norm = (s) => s.normalize("NFD").replace(/[̀-ͯ]/g, "").toLowerCase()
  .replace(/&/g, " and ").replace(/[^a-z0-9]+/g, " ").replace(/^(the|a|an) /, "").trim();
const label = (j) => { const it = S.items[j]; return it.y ? `${it.t} (${it.y})` : it.t; };
const gname = (g) => S.genres[g];
const stars = (x) => `★ ${x.toFixed(1)}`;

// ---------------------------------------------------------------- model math
function solve(A, b) { // Gaussian elimination with partial pivoting
  const n = b.length, M = A.map((row, i) => [...row, b[i]]);
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    [M[c], M[p]] = [M[p], M[c]];
    for (let r = c + 1; r < n; r++) {
      const f = M[r][c] / M[c][c];
      for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k];
    }
  }
  const x = new Array(n).fill(0);
  for (let r = n - 1; r >= 0; r--) {
    let s = M[r][n];
    for (let k = r + 1; k < n; k++) s -= M[r][k] * x[k];
    x[r] = s / M[r][r];
  }
  return x;
}

function foldIn() { // solve (A^T A + lambda I) x = A^T y for the visitor
  if (S.ratings.size === 0) { S.user = null; return; }
  const K = S.k + 1;
  const A = Array.from({ length: K }, () => new Array(K).fill(0));
  const b = new Array(K).fill(0);
  for (const [j, r] of S.ratings) {
    const it = S.items[j], x = [...it.q, 1], y = r - S.mu - it.b;
    for (let a = 0; a < K; a++) { b[a] += x[a] * y; for (let c = 0; c < K; c++) A[a][c] += x[a] * x[c]; }
  }
  for (let a = 0; a < K; a++) A[a][a] += S.lam;
  const x = solve(A, b);
  S.user = { p: x.slice(0, S.k), bu: x[S.k] };
}

function predict(j) {
  const it = S.items[j];
  if (!S.user) return it.bay;
  let s = S.mu + S.user.bu + it.b;
  for (let f = 0; f < S.k; f++) s += S.user.p[f] * it.q[f];
  return Math.min(5, Math.max(0.5, s));
}

function cosQ(a, b) {
  const qa = S.items[a].q, qb = S.items[b].q;
  let d = 0, na = 0, nb = 0;
  for (let f = 0; f < S.k; f++) { d += qa[f] * qb[f]; na += qa[f] * qa[f]; nb += qb[f] * qb[f]; }
  return d / (Math.sqrt(na * nb) + 1e-9);
}

const contentSim = (a, b) => { const hit = S.items[a].cn.find((n) => n[0] === b); return hit ? hit[1] : 0; };
const rule = (a, b) => S.items[a].ar.find((n) => n[0] === b) || null;
const liked = () => [...S.ratings].filter(([, r]) => r >= 4).map(([j]) => j);
const disliked = () => [...S.ratings].filter(([, r]) => r <= 2).map(([j]) => j);
const genreJaccard = (a, b) => {
  const A = new Set(S.items[a].g), B = S.items[b].g;
  const inter = B.filter((g) => A.has(g)).length;
  return inter / (A.size + B.length - inter || 1);
};

// ---------------------------------------------------------------- ranking
function passesFilters(j) {
  const it = S.items[j], f = S.filters;
  if (S.ratings.has(j) || S.hidden.has(j) || S.saved.has(j) || j === S.anchor) return false;
  if (f.include.size && !it.g.some((g) => f.include.has(g))) return false;
  if (it.g.some((g) => f.exclude.has(g))) return false;
  if (f.yMin && (!it.y || it.y < f.yMin)) return false;
  if (f.yMax && (!it.y || it.y > f.yMax)) return false;
  return true;
}

function scoreAll() {
  foldIn();
  const likes = liked(), dislikes = disliked();
  const affinity = new Map(), penalty = new Map();
  for (const i of likes) for (const [j, s] of S.items[i].cn) affinity.set(j, Math.max(affinity.get(j) || 0, s));
  for (const i of likes) for (const [j, lift, conf] of S.items[i].ar) affinity.set(j, Math.max(affinity.get(j) || 0, Math.min(1, conf + 0.1)));
  for (const i of dislikes) for (const [j, s] of S.items[i].cn) penalty.set(j, Math.max(penalty.get(j) || 0, s));

  const out = [];
  for (let j = 0; j < S.items.length; j++) {
    if (!passesFilters(j)) continue;
    const it = S.items[j], pred = predict(j);
    let score = pred + S.popW * Math.log1p(it.n);
    score += 0.5 * (affinity.get(j) || 0) - 0.6 * (penalty.get(j) || 0);
    let anchorSim = 0;
    if (S.anchor !== null) {
      const r = rule(S.anchor, j);
      anchorSim = 0.45 * Math.max(0, cosQ(S.anchor, j)) + 0.45 * contentSim(S.anchor, j) + (r ? 0.3 : 0);
      score += 3 * anchorSim;
    }
    out.push({ j, score, pred, anchorSim });
  }
  out.sort((a, b) => b.score - a.score);
  return diversify(out.slice(0, 120));
}

function diversify(cands) { // Maximal Marginal Relevance on genres; stronger when "Adventurous"
  const lambda = 0.9 - 0.5 * (1 - S.popW / 0.5);
  const picked = [];
  const pool = cands.slice();
  const top = pool.length ? pool[0].score : 1, low = pool.length ? pool[pool.length - 1].score : 0;
  const scale = (s) => (s - low) / (top - low + 1e-9);
  while (pool.length && picked.length < 60) {
    let best = 0, bestVal = -Infinity;
    for (let n = 0; n < pool.length; n++) {
      const sim = picked.length ? Math.max(...picked.slice(-8).map((p) => genreJaccard(p.j, pool[n].j))) : 0;
      const val = lambda * scale(pool[n].score) - (1 - lambda) * sim;
      if (val > bestVal) { bestVal = val; best = n; }
    }
    picked.push(pool.splice(best, 1)[0]);
  }
  return picked;
}

// ---------------------------------------------------------------- explanations
function explain(c) {
  const j = c.j, it = S.items[j], likes = liked();
  const reasons = [];
  if (S.anchor !== null && c.anchorSim >= 0.15) {
    const shared = it.g.filter((g) => S.items[S.anchor].g.includes(g)).map(gname);
    reasons.push({ w: 3, text: `Similar to ${S.items[S.anchor].t}${shared.length ? ` (${shared.slice(0, 2).join(", ")})` : ""}` });
  }
  for (const i of likes) {
    const r = rule(i, j);
    if (r && r[1] >= 1.3) reasons.push({ w: 2 + r[2], text: `${Math.round(r[2] * 100)}% of people who liked ${S.items[i].t} also liked this (${r[1]}× the usual rate)` });
    const cs = contentSim(i, j);
    if (cs > 0.3) {
      const shared = it.g.filter((g) => S.items[i].g.includes(g)).map(gname);
      reasons.push({ w: 1.5 + cs, text: `Because you liked ${S.items[i].t}${shared.length ? ` — both ${shared.slice(0, 2).join(" & ")}` : ""}` });
    }
  }
  if (S.user) reasons.push({ w: 1, text: `Your taste profile predicts ${stars(c.pred)} for you` });
  reasons.push({ w: 0.5, text: `Crowd favourite: ${stars(it.avg)} average from ${it.n} MovieLens ratings` });
  reasons.sort((a, b) => b.w - a.w);
  return reasons;
}

function confidence() {
  const n = S.ratings.size;
  if (n === 0) return "not personalised yet";
  if (n < 3) return `low confidence · ${n} rating${n > 1 ? "s" : ""}`;
  if (n < 8) return `medium confidence · ${n} ratings`;
  return `high confidence · ${n} ratings`;
}

// ---------------------------------------------------------------- rendering
function render() {
  const ranked = scoreAll();
  const per = 9;
  const pages = Math.max(1, Math.ceil(ranked.length / per));
  S.page = S.page % pages;
  S.shown = ranked.slice(S.page * per, S.page * per + per);
  const grid = $("grid");
  if (!S.shown.length) {
    grid.innerHTML = `<p class="empty">No movies match these filters. Try “clear filters”.</p>`;
  } else {
    grid.innerHTML = S.shown.map((c) => card(c)).join("");
  }
  const f = S.filters;
  const title = S.anchor !== null ? `More like ${S.items[S.anchor].t}` :
    S.ratings.size ? "Recommended for you" : "Popular picks to start with";
  $("recs-title").textContent = title;
  const tags = [];
  for (const g of f.include) tags.push(`<button class="filter" data-unfilter="inc:${g}">${esc(gname(g))} ✕</button>`);
  for (const g of f.exclude) tags.push(`<button class="filter" data-unfilter="exc:${g}">no ${esc(gname(g))} ✕</button>`);
  if (f.yMin || f.yMax) tags.push(`<button class="filter" data-unfilter="year">${f.yMin || "…"}–${f.yMax || "now"} ✕</button>`);
  if (S.anchor !== null) tags.push(`<button class="filter" data-unfilter="anchor">like ${esc(S.items[S.anchor].t)} ✕</button>`);
  $("filters").innerHTML = tags.join("");
  renderProfile();
  checkFilterBubble();
}

function card(c) {
  const it = S.items[c.j], reasons = explain(c);
  const score = S.user ? `${stars(c.pred)} predicted for you <span class="conf">(${confidence()})</span>`
    : `${stars(it.avg)} average <span class="conf">· ${it.n} ratings</span>`;
  return `<article class="card" data-j="${c.j}">
    <div class="title">${esc(it.t)} <span class="year">${it.y || ""}</span></div>
    <div class="genres">${it.g.map((g) => `<span class="pill">${esc(gname(g))}</span>`).join("")}</div>
    <div class="score">${score}</div>
    <div class="reason">${esc(reasons[0].text)}</div>
    <details><summary>Why this?</summary><ul>${reasons.slice(0, 4).map((r) => `<li>${esc(r.text)}</li>`).join("")}</ul></details>
    <div class="actions">
      <button data-act="like" title="I liked it (4.5 stars)">👍 Liked it</button>
      <button data-act="dislike" title="Not for me (1.5 stars)">👎 Not for me</button>
      <button data-act="save" title="Save for later">＋ Save</button>
      <button data-act="similar" title="Show more like this">Similar</button>
      <button data-act="hide" title="Hide without rating" aria-label="Hide">✕</button>
    </div>
  </article>`;
}

function renderProfile() {
  const n = S.ratings.size;
  const likes = liked();
  $("profile-summary").textContent = n === 0 ? "Nothing yet. Rate a few movies and I'll learn your taste."
    : `${n} rating${n > 1 ? "s" : ""}, ${likes.length} liked. Recommendations are ${confidence()}.`;
  const counts = new Map();
  for (const j of likes) for (const g of S.items[j].g) counts.set(g, (counts.get(g) || 0) + 1);
  const top = [...counts].sort((a, b) => b[1] - a[1]).slice(0, 6);
  const max = top.length ? top[0][1] : 1;
  $("genre-bars").innerHTML = top.map(([g, c]) =>
    `<div class="bar"><span>${esc(gname(g))}</span><div class="fill" style="width:${(100 * c / max).toFixed(0)}%"></div></div>`).join("");
  $("rated").innerHTML = S.order.filter((j) => S.ratings.has(j)).slice().reverse().map((j) =>
    `<li><span>${esc(S.items[j].t)} · ${S.ratings.get(j)}★</span><button data-unrate="${j}" title="Remove this rating">✕</button></li>`).join("")
    || `<li class="muted">None yet</li>`;
  $("saved").innerHTML = [...S.saved].map((j) =>
    `<li><span>${esc(label(j))}</span><button data-unsave="${j}" title="Remove">✕</button></li>`).join("")
    || `<li class="muted">None yet</li>`;
}

// ---------------------------------------------------------------- chat output
function say(text, opts = {}) {
  const div = document.createElement("div");
  div.className = `msg ${opts.user ? "user" : "bot"}${opts.proactive ? " proactive" : ""}`;
  div.innerHTML = (opts.proactive ? `<span class="kicker">Suggestion</span>` : "") + esc(text);
  $("log").appendChild(div);
  $("log").scrollTop = $("log").scrollHeight;
}

function chips(list) { // list of [label, action]
  $("chips").innerHTML = "";
  for (const [text, action] of list) {
    const b = document.createElement("button");
    b.className = "chip";
    b.textContent = text;
    b.onclick = () => { touch(); say(text, { user: true }); action(); };
    $("chips").appendChild(b);
  }
}

function topPicksText(n = 3) {
  return S.shown.slice(0, n).map((c, k) => `${k + 1}. ${label(c.j)} — ${explain(c)[0].text}`).join("\n");
}

// ---------------------------------------------------------------- actions
function rate(j, stars_, quiet = false) {
  S.ratings.set(j, stars_);
  S.order = S.order.filter((x) => x !== j).concat(j);
  S.hidden.delete(j); S.saved.delete(j);
  S.page = 0;
  render();
  if (!quiet) {
    const verdict = stars_ >= 4 ? "Got it — you liked" : stars_ <= 2 ? "Noted — not for you:" : "Okay, middle of the road:";
    say(`${verdict} ${label(j)} (${stars_}★). I've updated your picks.\nTop pick now: ${S.shown.length ? label(S.shown[0].j) : "—"}`);
  }
  afterRating();
}

function afterRating() {
  const n = S.ratings.size;
  if (!S.proactive) { defaultChips(); return; }
  if (n >= 3 && n - S.lastInsightAt >= 3) {
    S.lastInsightAt = n;
    const counts = new Map();
    for (const j of liked()) for (const g of S.items[j].g) counts.set(g, (counts.get(g) || 0) + 1);
    const top = [...counts].sort((a, b) => b[1] - a[1])[0];
    if (top && top[1] >= 2) {
      const g = top[0];
      say(`I'm noticing a pattern: ${top[1]} of the movies you liked are ${gname(g)}. Should I lean into that, or keep things varied?`, { proactive: true });
      chips([
        [`Lean into ${gname(g)}`, () => { S.filters.include = new Set([g]); S.page = 0; render(); say(`Focusing on ${gname(g)}:\n${topPicksText()}`); defaultChips(); }],
        ["Keep it varied", () => { setExplore(85); say("Okay — I'll mix in more variety."); defaultChips(); }],
        ["Stop suggesting things", () => setProactive(false)],
      ]);
      return;
    }
  }
  defaultChips();
}

function setExplore(v) { $("explore").value = v; S.popW = 0.5 * (1 - v / 100); S.page = 0; render(); }
function setProactive(on) {
  S.proactive = on; $("proactive").checked = on;
  say(on ? "Proactive suggestions are on. I'll occasionally point things out." :
    "Okay, I'll stay quiet unless you ask. You can turn suggestions back on at the top.");
  defaultChips();
}

function checkFilterBubble() {
  if (!S.proactive || S.shown.length < 6 || S.ratings.size < 2) return;
  const counts = new Map();
  for (const c of S.shown) for (const g of S.items[c.j].g) counts.set(g, (counts.get(g) || 0) + 1);
  const [g, c] = [...counts].sort((a, b) => b[1] - a[1])[0];
  if (c / S.shown.length >= 0.75 && !S.filters.include.has(g) && S.bubbleWarnedFor !== g) {
    S.bubbleWarnedFor = g;
    setTimeout(() => {
      say(`Heads-up: ${c} of your ${S.shown.length} current picks are ${gname(g)}. Want a few that aren't?`, { proactive: true });
      chips([
        [`Show me non-${gname(g)} picks`, () => { S.filters.exclude.add(g); S.page = 0; render(); say(`Here's a change of pace:\n${topPicksText()}`); defaultChips(); }],
        ["That's fine", () => { say("No problem."); defaultChips(); }],
      ]);
    }, 400);
  }
}

function defaultChips() {
  if (S.ratings.size === 0) return onboardingChips();
  chips([
    ["Why the top pick?", () => explainTop()],
    ["Surprise me", () => { setExplore(100); say(`Going off the beaten path:\n${topPicksText()}`); defaultChips(); }],
    ["Show different picks", () => { S.page++; render(); say(`Here are some others:\n${topPicksText()}`); }],
    ["Clear filters", () => clearFilters()],
  ]);
}

function onboardingChips() {
  const seen = new Set(), picks = [];
  const byPop = S.items.map((it, j) => [j, it.bay * Math.log1p(it.n)]).sort((a, b) => b[1] - a[1]);
  for (const [j] of byPop) { // one well-known movie per main genre for a varied start
    const g = S.items[j].g[0];
    if (seen.has(g) || S.ratings.has(j)) continue;
    seen.add(g); picks.push(j);
    if (picks.length === 7) break;
  }
  chips(picks.map((j) => [`👍 ${S.items[j].t}`, () => rate(j, 4.5)]));
}

function explainTop() {
  if (!S.shown.length) { say("There's nothing on screen to explain right now."); return; }
  const c = S.shown[0];
  const reasons = explain(c).slice(0, 3).map((r) => `• ${r.text}`).join("\n");
  say(`${label(c.j)} is first because:\n${reasons}\n(${confidence()}.)`);
  defaultChips();
}

function clearFilters() {
  S.filters = { include: new Set(), exclude: new Set(), yMin: null, yMax: null };
  S.anchor = null; S.page = 0; render();
  say("Filters cleared."); defaultChips();
}

function resetAll() {
  S.ratings.clear(); S.order = []; S.hidden.clear(); S.saved.clear();
  S.anchor = null; S.lastInsightAt = 0; S.bubbleWarnedFor = null; S.nudges = 0;
  S.filters = { include: new Set(), exclude: new Set(), yMin: null, yMax: null };
  render();
  say("Done — I've forgotten your ratings and saved movies. Let's start fresh. Tap a few you've enjoyed, or tell me about one.");
  onboardingChips();
}

function setAnchor(j) {
  S.anchor = j; S.page = 0; render();
  say(`Movies like ${label(j)}:\n${topPicksText()}`);
  chips([
    [`I loved ${S.items[j].t}`, () => rate(j, 5)],
    [`I didn't like it`, () => rate(j, 1.5)],
    ["Back to my picks", () => { S.anchor = null; S.page = 0; render(); say(`Your picks:\n${topPicksText()}`); defaultChips(); }],
  ]);
}

// ---------------------------------------------------------------- language understanding
const GENRE_WORDS = [
  ["Action", /\baction\b/], ["Adventure", /\badventures?\b/],
  ["Animation", /\b(animat\w*|cartoons?|anime|pixar)\b/], ["Children", /\b(kids?|children'?s?|family)\b/],
  ["Comedy", /\b(comed(y|ies)|funny|funnier|hilarious|laughs?|rom-?coms?)\b/], ["Crime", /\b(crime|gangsters?|heists?|mob|mafia)\b/],
  ["Documentary", /\b(documentar(y|ies)|docs?)\b/], ["Drama", /\b(dramas?|dramatic)\b/],
  ["Fantasy", /\b(fantasy|magic(al)?|dragons?)\b/], ["Film-Noir", /\bnoir\b/],
  ["Horror", /\b(horror|scary|scarier|creepy|spooky)\b/], ["Musical", /\bmusicals?\b/],
  ["Mystery", /\b(myster(y|ies)|whodunn?its?|detective)\b/], ["Romance", /\b(romance|romances|romantic|love stor(y|ies)|rom-?coms?)\b/],
  ["Sci-Fi", /\b(sci-?fi|science fiction|futuristic)\b/], ["Thriller", /\b(thrillers?|suspense\w*|tense)\b/],
  ["War", /\bwar\b/], ["Western", /\b(westerns?|cowboys?)\b/],
];

function genresIn(text) {
  const out = [];
  for (const [name, re] of GENRE_WORDS) {
    const g = S.genres.indexOf(name);
    if (g >= 0 && re.test(text)) out.push(g);
  }
  return out;
}

function parseConstraints(text) { // returns {include, exclude, yMin, yMax, found}
  const c = { include: [], exclude: [], yMin: null, yMax: null, found: false };
  const negRe = /\b(?:no|not|without|except|avoid|skip|nothing|hate)\s+(?:any\s+|more\s+)?([a-z-]+(?:\s+[a-z-]+)?)/g;
  let stripped = text, m;
  while ((m = negRe.exec(text))) {
    const gs = genresIn(m[1]);
    if (gs.length) { c.exclude.push(...gs); stripped = stripped.replace(m[0], " "); }
  }
  c.include = genresIn(stripped).filter((g) => !c.exclude.includes(g));
  const dec = text.match(/\b(19|20)?(\d)0'?s\b/);
  if (dec) {
    const d = Number(dec[2]);
    const century = dec[1] ? Number(dec[1]) * 100 : (d >= 2 ? 1900 : 2000);
    c.yMin = century + d * 10; c.yMax = c.yMin + 9;
  }
  const after = text.match(/\b(?:after|since|from|post)\s+((?:19|20)\d\d)\b/);
  const before = text.match(/\b(?:before|pre|until|older than)\s+((?:19|20)\d\d)\b/);
  if (after) c.yMin = Number(after[1]);
  if (before) c.yMax = Number(before[1]);
  if (/\b(recent|newer|modern|latest|new)\b/.test(text) && !c.yMin) c.yMin = 2010;
  if (/\b(old|older|classic|classics|vintage)\b/.test(text) && !c.yMax) c.yMax = 1979;
  c.found = c.include.length + c.exclude.length > 0 || c.yMin !== null || c.yMax !== null;
  return c;
}

function findTitle(query) {
  let q = query.trim(), year = null;
  const ym = q.match(/\(?\b((?:19|20)\d\d)\)?\s*$/);
  if (ym && q.length > 6) { year = Number(ym[1]); q = q.slice(0, ym.index); }
  const qn = norm(q);
  if (!qn) return [];
  const qt = new Set(qn.split(" "));
  const res = [];
  for (const [j, names] of S.titleIndex) {
    let best = 0;
    for (const nm of names) {
      let s = 0;
      if (nm === qn) s = 1;
      else if (nm.startsWith(qn + " ") || nm.startsWith(qn + ":")) s = 0.82 + 0.1 * (qn.length / nm.length);
      else if (qn.length >= 4 && nm.includes(qn)) s = 0.65 + 0.15 * (qn.length / nm.length);
      else {
        const nt = nm.split(" ");
        const inter = nt.filter((t) => qt.has(t)).length;
        s = 0.7 * inter / (new Set([...nt, ...qt]).size);
      }
      best = Math.max(best, s);
    }
    if (year && S.items[j].y === year) best += 0.1;
    if (best > 0.4) res.push({ j, s: best + Math.log1p(S.items[j].n) / 200 });
  }
  return res.sort((a, b) => b.s - a.s).slice(0, 5);
}

// Resolve a title; asks a clarifying question when ambiguous. Calls fn(j) on success.
function withTitle(text, fn, failMsg) {
  const hits = findTitle(text);
  if (!hits.length) { say(failMsg || `I couldn't find “${text}” in the MovieLens catalogue. Check the spelling or try another title.`); defaultChips(); return; }
  const [a, b] = hits;
  if (a.s >= 0.95 || !b || a.s - b.s > 0.12) { fn(a.j); return; }
  say(`Which one did you mean?`);
  chips(hits.slice(0, 4).map((h) => [label(h.j), () => fn(h.j)]));
}

const SENTIMENT = [
  [/^(?:i\s+)?(?:really\s+|absolutely\s+|totally\s+)?(?:loved|adored|love|adore)\s+(.+)$/i, 5],
  [/^(?:i\s+)?(?:really\s+)?(?:liked|enjoyed|enjoy)\s+(.+)$/i, 4],
  [/^i\s+(?:really\s+)?like\s+(.+)$/i, 4],
  [/^(?:i\s+)?(?:thought\s+)?(.+?)\s+was\s+(?:ok|okay|fine|alright|meh)\.?$/i, 3],
  [/^(?:i\s+)?(?:really\s+)?(?:hated|hate|couldn'?t stand|can'?t stand)\s+(.+)$/i, 1],
  [/^(?:i\s+)?(?:disliked|dislike|didn'?t like|did not like|don'?t like|do not like)\s+(.+)$/i, 2],
  [/^(?:i\s+)?(?:watched|saw|seen)\s+(.+)$/i, 3],
];

function handle(raw) {
  const text = raw.trim();
  if (!text) return;
  const low = text.toLowerCase().replace(/[.!?]+$/, "");
  touch();
  say(text, { user: true });

  if (/^(help|\?|what can you do|how does this work)/.test(low)) return help();
  if (/^(reset|start over|forget everything|clear all)/.test(low)) return resetAll();
  if (/^(clear filters?|no filters?|any genre|remove filters?)$/.test(low)) return clearFilters();
  if (/^(why|explain)/.test(low)) {
    const rest = low.replace(/^(why|explain)\s*(this|that|the top pick|is|did you pick|recommend)?\s*/, "");
    if (rest) {
      const hit = findTitle(rest)[0];
      const shownHit = hit && S.shown.find((c) => c.j === hit.j);
      if (shownHit) { const r = explain(shownHit).slice(0, 3).map((x) => `• ${x.text}`).join("\n"); say(`${label(hit.j)}:\n${r}`); return defaultChips(); }
    }
    return explainTop();
  }
  if (/^(more|next|show more|others?|something else|different)/.test(low)) { S.page++; render(); say(`Here are some others:\n${topPicksText()}`); return defaultChips(); }
  if (/surprise me|something different|off the beaten/.test(low)) { setExplore(100); say(`Going off the beaten path:\n${topPicksText()}`); return defaultChips(); }
  if (/^undo/.test(low)) {
    const j = S.order.pop();
    if (j === undefined) { say("There's nothing to undo."); return defaultChips(); }
    S.ratings.delete(j); render(); say(`Removed your rating for ${label(j)}.`); return defaultChips();
  }
  if (/^(stop|quiet|be quiet|no suggestions|stop suggesting)/.test(low)) return setProactive(false);

  // Explicit star rating: "rate Heat 4", "Heat 4.5 stars", "give Alien a 3"
  // Needs "rate/give" in front or "stars" after, so titles like "Toy Story 2" aren't read as ratings.
  let m = text.match(/^(?:rate|give)\s+(.+?)\s+(?:an?\s+)?(\d(?:\.5)?)\s*(?:stars?|\/\s*5|out of 5)?\.?$/i) ||
    text.match(/^(.+?)\s+(\d(?:\.5)?)\s*(?:stars?|\/\s*5|out of 5)\.?$/i);
  if (m && Number(m[2]) >= 0.5 && Number(m[2]) <= 5) {
    const v = Math.round(Number(m[2]) * 2) / 2;
    return withTitle(m[1], (j) => rate(j, v));
  }

  // "more like X", "something like X but funnier"
  m = text.match(/(?:similar to|more like|movies? like|films? like|something like|anything like|^like)\s+(.+?)(?:\s+but\s+(.+))?\.?$/i);
  if (m) {
    const extra = m[2] ? parseConstraints(m[2].toLowerCase()) : null;
    return withTitle(m[1], (j) => {
      if (extra && extra.found) applyConstraints(extra, true);
      setAnchor(j);
    });
  }

  // Sentiment about a title, or a genre preference ("I love sci-fi")
  for (const [re, v] of SENTIMENT) {
    m = text.match(re);
    if (!m) continue;
    const obj = m[1].replace(/[.!]+$/, "");
    const asGenre = parseConstraints(obj.toLowerCase());
    const hits = findTitle(obj);
    const listParts = obj.split(/\s*,\s*|\s+and\s+/).filter(Boolean);
    const anyTitle = (hits[0] && hits[0].s >= 0.95) ||
      (listParts.length > 1 && listParts.some((p) => { const h = findTitle(p)[0]; return h && h.s >= 0.8; }));
    if (asGenre.found && !anyTitle) {
      if (v >= 4) { applyConstraints(asGenre); say(`Good to know. Here's what I'd suggest:\n${topPicksText()}`); }
      else { asGenre.include.forEach((g) => S.filters.exclude.add(g)); render(); say(`Okay, I'll leave those out.\n${topPicksText()}`); }
      return defaultChips();
    }
    // allow lists: "I liked Heat, Alien and Fargo"
    const parts = hits[0] && hits[0].s >= 0.9 ? [obj] : listParts;
    if (parts.length > 1) {
      const done = [];
      for (const p of parts) { const h = findTitle(p)[0]; if (h && h.s >= 0.6) { S.ratings.set(h.j, v); S.order.push(h.j); done.push(label(h.j)); } }
      if (done.length) { S.page = 0; render(); say(`Saved ${done.length} rating${done.length > 1 ? "s" : ""} (${v}★): ${done.join(", ")}.\nTop picks now:\n${topPicksText()}`); afterRating(); return; }
    }
    return withTitle(obj, (j) => rate(j, v));
  }

  // Constraints only: "90s comedies", "no horror", "something recent"
  const strong = findTitle(text)[0];
  const cons = parseConstraints(low);
  if (cons.found && !(strong && strong.s >= 0.95)) {
    applyConstraints(cons);
    say(S.shown.length ? `Here's what fits:\n${topPicksText()}` : "Nothing fits those filters. Try loosening them or say “clear filters”.");
    return defaultChips();
  }

  // A bare title: show similar movies and offer to rate it
  if (strong && strong.s >= 0.6) return setAnchor(strong.j);

  say("I didn't quite get that. You can tell me a movie you liked (“I loved Heat”), ask for “movies like Alien”, or describe a mood (“funny 90s movies, no horror”).");
  defaultChips();
}

function applyConstraints(c, keepAnchor = false) {
  // A new genre request replaces earlier genre choices; exclusions accumulate.
  if (c.include.length) S.filters.include = new Set();
  if (!keepAnchor) S.anchor = null;
  c.include.forEach((g) => { S.filters.include.add(g); S.filters.exclude.delete(g); });
  c.exclude.forEach((g) => { S.filters.exclude.add(g); S.filters.include.delete(g); });
  if (c.yMin !== null) S.filters.yMin = c.yMin;
  if (c.yMax !== null) S.filters.yMax = c.yMax;
  S.page = 0; render();
}

function help() {
  say("Here's what I understand:\n• “I loved Heat”, “I didn't like Titanic”, “rate Alien 4”\n• “movies like Inception”, “like Toy Story but funnier”\n• “90s comedies”, “no horror”, “something recent”\n• “why?”, “more”, “surprise me”, “undo”, “clear filters”, “reset”\nOr just use the buttons on each card.");
  defaultChips();
}

// ---------------------------------------------------------------- proactive idle nudge
function touch() { S.lastInteraction = Date.now(); S.idleFired = false; }
setInterval(() => {
  if (!S.model || !S.proactive || S.idleFired || S.nudges >= 3) return;
  if (S.ratings.size < 1 || Date.now() - S.lastInteraction < 45000) return;
  const c = S.shown[0];
  if (!c) return;
  S.idleFired = true; S.nudges++;
  say(`While you're deciding: ${label(c.j)}. ${explain(c)[0].text}. Want me to save it for later?`, { proactive: true });
  chips([
    ["Save it", () => { S.saved.add(c.j); render(); say(`Saved ${S.items[c.j].t}.`); defaultChips(); }],
    ["Not for me", () => rate(c.j, 1.5)],
    ["Stop suggesting things", () => setProactive(false)],
  ]);
}, 5000);

// ---------------------------------------------------------------- events
$("form").addEventListener("submit", (e) => { e.preventDefault(); const v = $("input").value; $("input").value = ""; handle(v); });
$("explore").addEventListener("input", (e) => { touch(); S.popW = 0.5 * (1 - e.target.value / 100); S.page = 0; render(); });
$("proactive").addEventListener("change", (e) => { touch(); setProactive(e.target.checked); });
$("more").addEventListener("click", () => { touch(); S.page++; render(); });
$("reset").addEventListener("click", () => { touch(); resetAll(); });
$("grid").addEventListener("click", (e) => {
  const btn = e.target.closest("button[data-act]");
  if (!btn) return;
  touch();
  const j = Number(btn.closest(".card").dataset.j);
  const act = btn.dataset.act;
  if (act === "like") rate(j, 4.5);
  else if (act === "dislike") rate(j, 1.5);
  else if (act === "save") { S.saved.add(j); render(); say(`Saved ${S.items[j].t} for later.`); }
  else if (act === "hide") { S.hidden.add(j); render(); }
  else if (act === "similar") setAnchor(j);
});
document.body.addEventListener("click", (e) => {
  const t = e.target;
  if (t.dataset.unrate) { S.ratings.delete(Number(t.dataset.unrate)); S.order = S.order.filter((x) => x !== Number(t.dataset.unrate)); render(); }
  if (t.dataset.unsave) { S.saved.delete(Number(t.dataset.unsave)); render(); }
  if (t.dataset.unfilter) {
    const [kind, g] = t.dataset.unfilter.split(":");
    if (kind === "inc") S.filters.include.delete(Number(g));
    if (kind === "exc") S.filters.exclude.delete(Number(g));
    if (kind === "year") { S.filters.yMin = null; S.filters.yMax = null; }
    if (kind === "anchor") S.anchor = null;
    S.page = 0; render();
  }
});

// ---------------------------------------------------------------- boot
fetch("model.json").then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); }).then((model) => {
  S.model = model; S.items = model.items; S.genres = model.genres;
  S.k = model.meta.k; S.mu = model.meta.mu; S.lam = model.meta.lambda;
  S.titleIndex = S.items.map((it, j) => [j, [norm(it.t), ...(it.a ? [norm(it.a.replace(/^a\.k\.a\.\s*/i, ""))] : [])]]);
  $("meta").textContent = `${model.meta.movies_exported.toLocaleString()} movies · ${model.meta.ratings.toLocaleString()} ratings · ${model.meta.k} latent factors`;
  render();
  say("Hi! I'm CineChat. Tell me a movie you enjoyed (or tap a few below) and I'll find what to watch next — and tell you why I picked it.");
  onboardingChips();
}).catch((err) => {
  $("meta").textContent = "Model not found";
  say(`I couldn't load model.json (${err.message}). Run model/build_model.py first — see the README.`);
});
