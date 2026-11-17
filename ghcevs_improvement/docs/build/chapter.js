// Builds the chapter 'Introduction + Literature Review' in MDPI journal style (.docx).
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType, Table, TableRow, TableCell,
  WidthType, ShadingType, BorderStyle, ImageRun, PageBreak, Footer, Header, PageNumber,
  TableOfContents, LevelFormat, TabStopType, VerticalAlign,
} = require("docx");

const FIG = path.join(__dirname, "fig");
const OUT = process.argv[2];


const FONT = "Palatino Linotype";
const ACCENT = "000000";
const TEXT_W = 9638; // A4 minus 2 cm margins (DXA)
// MDPI-formatted references with verified DOIs (docs/build/doi/mdpi_refs.py)
const REF = JSON.parse(fs.readFileSync(path.join(__dirname, "doi", "refs_mdpi.json"), "utf8"));

const order = [];
function num(k) {
  if (!REF[k]) throw new Error("unknown ref " + k);
  let i = order.indexOf(k);
  if (i < 0) { order.push(k); i = order.length - 1; }
  return i + 1;
}
function cite(keys) {
  const ns = keys.split(",").map((k) => num(k.trim())).sort((a, b) => a - b);
  // compress runs: 3,4,5 -> 3–5
  const parts = []; let s = ns[0], p = ns[0];
  for (let i = 1; i <= ns.length; i++) {
    if (i < ns.length && ns[i] === p + 1) { p = ns[i]; continue; }
    parts.push(s === p ? `${s}` : p === s + 1 ? `${s}, ${p}` : `${s}–${p}`);
    if (i < ns.length) { s = p = ns[i]; }
  }
  return "[" + parts.join(", ") + "]";
}

// ------------------------------------------------------------------ inline markup
// **bold**, ^^italic^^, {k1,k2} -> citation
function runs(text, base = {}) {
  text = text.replace(/\{([a-z0-9_,\s]+)\}/g, (m, k) => (k.split(",").every((x) => REF[x.trim()]) ? cite(k) : m));
  const out = [];
  const re = /(\*\*[^*]+\*\*|\^\^[^^]+\^\^)/g;
  let last = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), ...base }));
    const t = m[0];
    if (t.startsWith("**")) out.push(new TextRun({ text: t.slice(2, -2), bold: true, ...base }));
    else out.push(new TextRun({ text: t.slice(2, -2), italics: true, ...base }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), ...base }));
  return out;
}

const P = (t, o = {}) => new Paragraph({ children: runs(t), alignment: AlignmentType.JUSTIFIED, spacing: { after: 100 }, indent: { firstLine: 425 }, ...o });
const H1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(t)], spacing: { before: 480, after: 200 } });
const H1p = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(t)], pageBreakBefore: true });
const H1n = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(t)] });
const H2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(t)] });
const H3 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_3, children: [new TextRun(t)] });
const B = (t, lvl = 0) => new Paragraph({ children: runs(t), numbering: { reference: "bul", level: lvl }, spacing: { after: 60 }, alignment: AlignmentType.LEFT });
const N = (t, ref = "num") => new Paragraph({ children: runs(t), numbering: { reference: ref, level: 0 }, spacing: { after: 60 } });
let eqNo = 0;
const EQ = (t) => { eqNo++; return new Paragraph({
  tabStops: [{ type: TabStopType.CENTER, position: TEXT_W / 2 }, { type: TabStopType.RIGHT, position: TEXT_W }],
  spacing: { before: 80, after: 120 },
  children: [new TextRun({ text: "\t" }), new TextRun({ text: t, italics: true, font: "Cambria Math" }), new TextRun({ text: `\t(${eqNo})` })],
}); };
const BOX = (title, lines) => new Table({
  width: { size: TEXT_W, type: WidthType.DXA }, columnWidths: [TEXT_W],
  rows: [new TableRow({ children: [new TableCell({
    width: { size: TEXT_W, type: WidthType.DXA },
    shading: { type: ShadingType.CLEAR, fill: "EEF3FA", color: "auto" },
    margins: { top: 120, bottom: 120, left: 180, right: 180 },
    borders: { top: { style: BorderStyle.SINGLE, size: 4, color: "2A78D6" }, bottom: { style: BorderStyle.SINGLE, size: 4, color: "2A78D6" }, left: { style: BorderStyle.SINGLE, size: 18, color: "2A78D6" }, right: { style: BorderStyle.NONE, size: 0, color: "FFFFFF" } },
    children: [new Paragraph({ children: [new TextRun({ text: title, bold: true, color: ACCENT })], spacing: { after: 60 } }),
      ...lines.map((l) => new Paragraph({ children: runs(l), spacing: { after: 40 } }))],
  })] })],
});

let figNo = 0, tabNo = 0;
function FIGURE(file, caption, widthIn = 6.2) {
  figNo++;
  const buf = fs.readFileSync(path.join(FIG, file));
  const w = buf.readUInt32BE(16), h = buf.readUInt32BE(20);
  const px = widthIn * 96;
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 120, after: 60 }, keepNext: true,
      children: [new ImageRun({ type: "png", data: buf, transformation: { width: px, height: Math.round(px * h / w) },
        altText: { title: `Figure ${figNo}`, description: caption.replace(/[*_{}]/g, ""), name: file } })] }),
    new Paragraph({ alignment: AlignmentType.LEFT, spacing: { after: 200 },
      children: [new TextRun({ text: `Figure ${figNo}. `, bold: true, size: 18 }), ...runs(caption, { size: 18 })] }),
  ];
}
const figRef = (offset = 1) => `Figure ${figNo + offset}`;

const border = { style: BorderStyle.SINGLE, size: 4, color: "BFBFBF" };
const borders = { top: border, bottom: border, left: border, right: border };
function TABLE(caption, header, rows, widths, opts = {}) {
  tabNo++;
  const total = widths.reduce((a, b) => a + b, 0);
  const cell = (t, i, head) => new TableCell({
    width: { size: widths[i], type: WidthType.DXA }, borders,
    verticalAlign: VerticalAlign.CENTER,
    shading: undefined,
    margins: { top: 50, bottom: 50, left: 90, right: 90 },
    children: [new Paragraph({ alignment: (opts.align && opts.align[i]) || AlignmentType.LEFT,
      children: runs(String(t), { size: 18, bold: head || undefined }) })],
  });
  return [
    new Paragraph({ keepNext: true, spacing: { before: 160, after: 80 },
      children: [new TextRun({ text: `Table ${tabNo}. `, bold: true, size: 18 }), ...runs(caption, { size: 18 })] }),
    new Table({ width: { size: total, type: WidthType.DXA }, columnWidths: widths,
      rows: [new TableRow({ tableHeader: true, children: header.map((h, i) => cell(h, i, true)) }),
        ...rows.map((r) => new TableRow({ cantSplit: true, children: r.map((c, i) => cell(c, i, false)) }))] }),
    ...(opts.note ? [new Paragraph({ spacing: { before: 60, after: 160 }, children: runs(opts.note, { size: 17, italics: true, color: "52514E" }) })]
      : [new Paragraph({ spacing: { after: 120 }, children: [] })]),
  ];
}
const tabRef = (offset = 1) => `Table ${tabNo + offset}`;
const C = AlignmentType.CENTER;


// ================================================================== CONTENT
const body = [];
const add = (...xs) => xs.forEach((x) => (Array.isArray(x) ? body.push(...x) : body.push(x)));

add(
  new Paragraph({ spacing: { after: 120 }, children: [new TextRun({ text: "Chapter", italics: true, size: 20 })] }),
  new Paragraph({ spacing: { after: 240 }, children: [new TextRun({ text: "Learning Where to Split: Reinforcement-Learning-Guided Local Search for Overlapping Clustering by Vertex Splitting", bold: true, size: 36 })] }),
  new Paragraph({ spacing: { after: 80 }, children: [new TextRun({ text: "Omar Kaddoura", bold: true, size: 20 })] }),
  new Paragraph({ spacing: { after: 360 }, border: { bottom: { style: BorderStyle.SINGLE, size: 4, color: "999999", space: 6 } },
    children: [new TextRun({ text: "Introduction and Literature Review", italics: true, size: 20 })] }),
);

// ================================================================ 1
add(H1("1. Introduction"));
add(H2("1.1. Background"));
add(P("Graph clustering finds groups of vertices that are densely linked inside and sparsely linked to the rest. A classical model is ^^Cluster Editing^^: change as few vertex pairs as possible (add or delete edges) so that the graph becomes a ^^cluster graph^^, a disjoint union of cliques {bendor,shamir}. Cluster Editing is the unweighted form of correlation clustering {bansal} and has strong exact and heuristic solvers {bocker,blasius,pace}."));
add(P("Cluster Editing has one built-in limitation: each vertex ends in exactly one cluster. In many networks this is false. Proteins belong to several complexes, words have several senses, and people belong to several communities. Forcing such a vertex into one cluster either breaks a true group or merges two groups into one. Fellows et al. {fellows} were the first to model overlap in graph-based clustering. Abu-Khzam et al. {cevs} proposed a simpler and more general device: the ^^vertex split^^, illustrated in Figure 1."));
add(...FIGURE("fig1_split.png", "One vertex split. (a) Vertex v belongs to two groups, {a, u, v} and {v, w, b}; (u, v, w) is a conflict triple. (b) Splitting v into v₁ and v₂ yields a cluster graph with one operation. Without splitting, two edge deletions are needed and one true group loses v.", 5.8));

add(H2("1.2. Problem Definition"));
add(P("Let G = (V, E) be a simple, unweighted, undirected graph with n = |V|. A ^^conflict triple^^ (u, v, w) has uv ∈ E, vw ∈ E and uw ∉ E; G is a cluster graph exactly when it has no conflict triple. Three operations are allowed, each with cost 1: adding an edge, deleting an edge, and splitting a vertex. An (exclusive) split {cevs,ghcevs} replaces a vertex v by two copies v₁, v₂ whose neighbourhoods partition N(v), with N[v₁] ∩ N[v₂] = ∅, u ∈ N(v₁) and w ∈ N(v₂) for some conflict triple (u, v, w)."));
add(P("Cluster Editing with Vertex Splitting (CEVS) asks for the shortest sequence of operations that turns G into a cluster graph; its length is denoted k. CEVS is NP-hard and fixed-parameter tractable in k {cevs}. Any solution can be described by its final ^^cluster family^^ 𝒞, a set of possibly overlapping vertex subsets of V. If vertex v lies in mᵥ clusters and cᵤᵥ is the number of clusters containing both u and v, the minimum number of operations that realise 𝒞 is"));
add(EQ("k(𝒞) = Σᵥ (mᵥ − 1) + Σᵤ,ᵥ | cᵤᵥ − eᵤᵥ |   (u < v),   eᵤᵥ = [uv ∈ E]"));
add(P("The first sum counts splits (a vertex in mᵥ clusters needs mᵥ − 1 splits) and the second counts edge edits. This value is both a lower bound for every operation sequence that ends in 𝒞 and achievable by an explicit legal sequence, so Equation (1) turns CEVS into a search over overlapping cluster families."));
add(P("CEVS is one member of a family of ^^vertex-splitting problems^^ that share the same split operation but differ in the target graph class and in the allowed edits (Table 1)."));
add(...TABLE("Vertex-splitting problems considered in this work.",
  ["Problem", "Target class", "Allowed operations", "Published practical method"],
  [["CEVS {cevs}", "disjoint cliques", "add, delete, split", "GHCEVS (greedy) {ghcevs}"],
   ["2-club clustering with splitting {twoclub}", "disjoint 2-clubs (diameter ≤ 2)", "delete, split", "2CCEDVS (heuristic) {twoclub}"],
   ["Cluster vertex splitting (split-only) {firbas24}", "disjoint cliques", "split only", "none (complexity results only)"],
   ["Planarization by splitting {nollenburg}", "planar graphs", "split only", "none for general graphs"]],
  [2700, 2100, 1800, 3038]));

add(H2("1.3. Significance"));
add(P("Vertex splitting is used in several areas. In overlapping clustering and community detection, it turns overlap detection into graph editing with exact objective values and interpretable operations {cevs,twoclub,bentert}; ego-splitting {epasto17} and persona embeddings {epasto19} apply the same idea at web scale. In computational biology, cluster editing was first used to cluster gene-expression data {bendor}, and protein-interaction networks are a standard test bed for overlapping 2-club clustering {twoclub,netrepo}. In graph drawing, splitting vertices removes crossings (planarization) or reduces a drawing to a simpler class {nollenburg,gronemann,eades,ahmed22,ahmed23}. In circuit design, splitting vertices of directed acyclic graphs limits path lengths in partial-scan designs {paik}."));
add(P("These problems are NP-hard {faria,firbas24,firbassorge}, so practical use depends on heuristics. Better heuristics therefore lead directly to better overlapping clusters, cleaner drawings and fewer operations on inputs that exact methods cannot handle."));

add(H2("1.4. Motivation"));
add(P("Two observations motivate this work. First, few practical methods exist for splitting problems, and they have not been measured against optimal solutions. For CEVS, the only practical algorithm is GHCEVS {ghcevs}, a short conference heuristic without public code, which was compared only with clustering methods that do not split vertices. Second, reinforcement learning (RL) has recently produced strong results on closely related graph partitioning problems. Li et al. {li} solve multicut (correlation clustering without overlap) with a bilevel graph network and dueling double DQN and outperform greedy and local-search solvers, and ECO-DQN {eco} showed that an agent which improves a solution with reversible moves outperforms agents that build one. Li et al. list reversible actions and other partitioning problems as future work {li}. Vertex splitting extends this setting to partitioning with overlap."));

add(H2("1.5. Aim and Contributions"));
add(P("The aim of this work is to determine whether an RL agent can learn better vertex-splitting decisions than hand-designed rules, with one design shared across the clustering problems with splitting (CEVS, 2-club clustering with splitting and split-only clustering). Instead of editing the graph directly, the agent improves a family of overlapping clusters with small reversible moves and learns where these moves should be applied; each splitting problem enters only as a plug-in that defines the cost and legality of a move. The intended contributions are (i) the first learned method for vertex-splitting problems, (ii) one agent design evaluated on three clustering problems with splitting: CEVS, 2-club clustering with splitting and split-only clustering, and (iii) an evaluation against the same search without learning at equal step and time budgets, with exact optima where they can be computed. Planarization by splitting has no cluster-shaped solution (a solution assigns the edges of each vertex to its copies) and is left for future work."));

add(H2("1.6. Organisation"));
add(P("Section 2 reviews the literature in four themes: clustering by editing and splitting, pure vertex splitting towards different target classes, exact methods and benchmarks, and RL for graph combinatorial optimization. It closes with a comparison of the closest works, a literature map and the resulting research gap."));

// ================================================================ 2
add(H1("2. Literature Review"));
add(H2("2.1. Review Method"));
add(P("The review was built in two passes. The first pass started from the core papers of this work (CEVS {cevs}, GHCEVS {ghcevs}, 2CCEDVS {twoclub}, ECO-DQN {eco} and Li et al. {li}) and followed their references and citing papers (backward and forward snowballing) in DBLP, arXiv and the publishers’ digital libraries. The second pass used keyword searches combining “vertex splitting”, “cluster editing”, “overlapping clustering”, “correlation clustering”, “splitting number” and “planarization” with “heuristic”, “exact”, “reinforcement learning” and “graph neural network”. A paper was kept if it (i) defines or studies an operation that replaces a vertex by copies, (ii) gives an exact method, benchmark or measure used to judge clustering-by-editing solutions, or (iii) learns heuristics for graph combinatorial optimization. This produced 39 papers, grouped into four themes (Figure 2)."));

add(H2("2.2. Theme 1: Clustering by Editing and Splitting"));
add(P("Cluster Editing was introduced for gene-expression clustering {bendor} and shown NP-hard by Shamir et al. {shamir}; correlation clustering {bansal} is its weighted and approximation-oriented form. Fellows et al. {fellows} gave the first overlap model, which bounds how many clusters a vertex may join. Bonchi et al. {bonchi} studied overlapping correlation clustering with local-search heuristics evaluated against ground truth. Abu-Khzam et al. {cevs} introduced the vertex-splitting operation and CEVS and proved it fixed-parameter tractable; the algorithm is of theoretical interest and is not meant for practice. Arrighi et al. {arrighi} studied cluster editing with overlapping communities from a parameterized point of view, and Bentert et al. {bentert} gave a 7-approximation for correlation clustering with ^^permissive^^ vertex splitting (copies may share neighbours), together with strong inapproximability results. Abu-Khzam et al. extended splitting to bicluster editing {bicluster}."));
add(P("Only three practical algorithms for editing with splitting or overlap exist. GHCEVS {ghcevs} first marks each edge as ^^permanent^^ or ^^forbidden^^ using common-neighbour ratios, an idea taken from data polishing {uno}, and then repeatedly resolves a conflict triple: it splits the middle vertex if both edges are permanent and the third pair is forbidden, and otherwise applies the cheapest edge edit. It was compared only with cluster editing without splitting and with k-means. 2CCEDVS {twoclub} targets disjoint 2-clubs with deletions and splits, grows clusters with random walks, and is evaluated on LFR overlapping benchmarks {lfr09} and biological networks {netrepo} against established overlapping clustering tools. Chagas et al. {chagas} proposed a hybrid metaheuristic for a different overlapping cluster editing model. None of these methods uses learning, none has been compared with exact optima, and each is designed for a single problem."));

add(H2("2.3. Theme 2: Pure Vertex Splitting towards Different Targets"));
add(P("Vertex splitting alone, without edge edits, has a long history. The ^^splitting number^^ of a graph, the fewest splits that make it planar, is NP-complete to compute {faria}. Firbas and Sorge {firbassorge} studied splitting towards any hereditary graph class, which is the most general framing of this work, and Firbas et al. {firbas24} studied split-only clustering (Cluster Vertex Splitting). Recent work gives hardness results for splitting into cographs, chordal graphs and other classes {gaikwad,jana}, which shows that the topic is active. In graph drawing, splitting removes crossings {nollenburg}, reaches outerplanarity {gronemann}, solves bipartite drawing problems {ahmed22} and simplifies 2-layer drawings {ahmed23}; Eades and de Mendonça Neto {eades} added splitting to spring layouts. In circuit design, splitting limits path lengths in directed acyclic graphs {paik}. At web scale, ego-splitting {epasto17} and Splitter embeddings {epasto19} split nodes into personas. Across this theme, every method is a complexity result, an exact or FPT algorithm, or a rule designed for one target."));

add(H2("2.4. Theme 3: Exact Methods, Benchmarks and Lower Bounds"));
add(P("Judging a heuristic requires a reference. For Cluster Editing without splitting, exact ILP and branch-and-bound solvers reach graphs of about 1000 vertices {bocker,blasius}, and the PACE 2021 challenge {pace} published exact-track instances (dense, up to a few hundred vertices) and heuristic-track instances with up to about two million vertices. When exact solutions are out of reach, practical lower bounds {veldt} and best-known solutions {pace} are used. For overlapping clustering with ground truth, the LFR benchmark and its overlapping version {lfr08,lfr09} and the FBCubed measure {amigo} are standard, and the Network Repository {netrepo} provides real networks. No exact solver, lower bound or benchmark suite exists for CEVS or any other splitting problem, which is why GHCEVS has not been evaluated against the optimum."));

add(H2("2.5. Theme 4: Reinforcement Learning for Graph Combinatorial Optimization"));
add(P("Learning heuristics for combinatorial optimization is an active field {bengio}. Two families of methods exist. ^^Construction^^ methods build a solution step by step: Dai et al. {dai} combined a structure2vec graph embedding with deep Q-learning, and Kool et al. {kool} used attention models for routing problems. ^^Improvement^^ methods start from a solution and learn which local change to make: ECO-DQN {eco} learned reversible vertex flips for Max-Cut, with rewards for new best solutions and features that let the agent explore. Closest to vertex splitting, Li et al. {li} formulated multicut as an edge-contraction Markov decision process, used a graph neural network over both the current contracted graph and the original graph (a bilevel design), trained it with 3-step dueling double DQN, and used an ensemble of ten saved policies at test time. Their greedy baselines were only 2–4% worse than optimal, and the learned method consistently closed part of this gap."));
add(P("Two limits of this line of work matter here. First, edge contraction only shrinks the graph, so every vertex ends in exactly one cluster; splitting, in contrast, makes the graph grow. Second, a learned solver is convincing only when it is compared with strong classical heuristics under equal budgets, including the same search without learning."));

add(H2("2.6. Comparison of the Closest Works"));
add(...TABLE("Closest works compared on the properties required for learned vertex splitting.",
  ["Work", "Problem", "Overlap / split", "Method", "Learned", "Compared with optimum", "Code"],
  [["GHCEVS {ghcevs}", "CEVS", "yes", "greedy rules", "no", "no", "no"],
   ["2CCEDVS {twoclub}", "2-club + split", "yes", "random-walk heuristic", "no", "no", "no"],
   ["Bentert et al. {bentert}", "CC + permissive split", "yes", "approximation", "no", "bound only", "–"],
   ["Bonchi et al. {bonchi}", "overlapping CC", "yes", "local search", "no", "no", "–"],
   ["Böcker et al. {bocker}", "cluster editing", "no", "exact ILP / B&B", "no", "exact", "yes"],
   ["ECO-DQN {eco}", "Max-Cut", "no", "RL, improvement", "yes", "yes (small)", "yes"],
   ["Li et al. {li}", "multicut", "no", "RL, construction", "yes", "yes", "yes"],
   ["This work", "CEVS, 2-club, split-only", "yes", "RL-guided local search", "yes", "yes", "yes"]],
  [1950, 1550, 1000, 1800, 900, 1400, 1038], { align: [null, null, C, null, C, C, C],
    note: "CC: correlation clustering; B&B: branch-and-bound." }));

add(H2("2.7. Literature Map"));
add(P("Figure 2 summarises the review. It reads from top to bottom: the topic; the four themes; sub-groups within each theme with all 39 papers and their reference numbers; for the papers this work builds on, how each one is used; what each theme leaves open; and how these open points combine into the research gap."));
add(...FIGURE("fig2_litmap_chapter.png", "Literature map (39 papers in four themes). Bold with ★: core references. Orange arrows: how this work uses a paper (problem, baseline, template, test data or metric).", 6.5));

add(H2("2.8. Research Gap"));
add(P("The four themes leave five open points. (i) No learned method exists for any vertex-splitting problem: Themes 1 and 2 contain only complexity results, exact or FPT algorithms and hand-designed heuristics, while RL work (Theme 4) targets partitioning without overlap. (ii) The practical state of the art has not been measured against the optimum, because no exact reference exists for splitting problems (Theme 3). (iii) On dense graphs, exact cluster-editing methods stop scaling, so fast heuristics matter most exactly where their quality is least known. (iv) Methods are problem-specific; nothing is shared across splitting targets, although the operation is common to all of them. (v) RL for graph partitioning cannot represent overlap, since edge contraction only shrinks the graph. This work addresses these points with an RL agent that learns where a local search over overlapping cluster families should act, designed once and applied to three clustering problems with splitting."));

// ---------------------------------------------------------------- references (MDPI)
const refs = [new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun("References")], spacing: { before: 360, after: 160 } })];
order.forEach((k, i) => refs.push(new Paragraph({
  tabStops: [{ type: TabStopType.LEFT, position: 425 }], indent: { left: 425, hanging: 425 }, spacing: { after: 60 },
  alignment: AlignmentType.LEFT,
  children: [new TextRun({ text: `${i + 1}.\t`, size: 18 }), ...runs(REF[k], { size: 18 })],
})));
const unused = Object.keys(REF).filter((k) => !order.includes(k));
const MAP = JSON.parse(fs.readFileSync(path.join(__dirname, "doi", "map_keys.json"), "utf8"));
const notOnMap = order.filter((k) => !MAP.includes(k)), missing = MAP.filter((k) => !order.includes(k));
if (notOnMap.length || missing.length) { console.error("MAP MISMATCH", { notOnMap, missing }); process.exit(1); }
fs.writeFileSync(path.join(__dirname, "refnums_chapter.json"), JSON.stringify(Object.fromEntries(order.map((k, i) => [k, i + 1]))));

const doc = new Document({
  creator: "Omar Kaddoura",
  title: "Learning Where to Split: Introduction and Literature Review",
  styles: {
    default: { document: { run: { font: FONT, size: 20 }, paragraph: { spacing: { line: 260 } } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 20, bold: true, font: FONT }, paragraph: { spacing: { before: 300, after: 120 }, outlineLevel: 0, keepNext: true } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 20, italics: true, font: FONT }, paragraph: { spacing: { before: 200, after: 80 }, outlineLevel: 1, keepNext: true } },
    ],
  },
  numbering: { config: [
    { reference: "bul", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 500, hanging: 280 } } } }] },
    { reference: "num", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 500, hanging: 320 } } } }] },
  ] },
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1418, bottom: 1418, left: 1134, right: 1134 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.RIGHT,
      children: [new TextRun({ children: [PageNumber.CURRENT], size: 16 })] })] }) },
    children: [...body, ...refs],
  }],
});
Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(OUT, buf); console.log("wrote", OUT, "refs:", order.length, "figs:", figNo, "tables:", tabNo); });
