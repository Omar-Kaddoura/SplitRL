// Builds the rubric-structured research proposal (.docx).
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType, Table, TableRow, TableCell,
  WidthType, ShadingType, BorderStyle, ImageRun, PageBreak, Footer, Header, PageNumber,
  TableOfContents, LevelFormat, TabStopType, VerticalAlign,
} = require("docx");

const FIG = path.join(__dirname, "fig");
const OUT = process.argv[2];

const FONT = "Calibri";
const ACCENT = "1F3864";
const TEXT_W = 9026; // A4 minus 1" margins (DXA)

// ------------------------------------------------------------------ references
const REF = {
  ghcevs: "F. N. Abu-Khzam, J. R. Barr, A. Fakhereldine, and P. Shaw, “A greedy heuristic for cluster editing with vertex splitting,” in Proc. 4th Int. Conf. Artificial Intelligence for Industries (AI4I), IEEE, 2021, pp. 38–41, doi: 10.1109/AI4I51902.2021.00017.",
  cevs: "F. N. Abu-Khzam, J. Egan, S. Gaspers, A. Shaw, and P. Shaw, “Cluster editing with vertex splitting,” in Proc. ISCO 2018, LNCS 10856, Springer, 2018, pp. 1–13. Extended version with E. Arrighi, M. Bentert, P. G. Drange, B. D. Sullivan, and P. Wolf: arXiv:1901.00156; Discrete Applied Mathematics, vol. 371, pp. 185–195, 2025.",
  firbas24: "A. Firbas, A. Dobler, F. Holzer, J. Schafellner, M. Sorge, A. Villedieu, and M. Wißmann, “The complexity of cluster vertex splitting and company,” in Proc. SOFSEM 2024, LNCS, Springer, 2024, pp. 226–239, doi: 10.1007/978-3-031-52113-3_16.",
  bentert: "M. Bentert, A. Crane, P. G. Drange, F. Reidl, and B. D. Sullivan, “Correlation clustering with vertex splitting,” in Proc. SWAT 2024, LIPIcs, vol. 294, 2024, pp. 8:1–8:17.",
  twoclub: "F. N. Abu-Khzam, L. Isenmann, and S. Thoumi, “Correlation clustering with overlap: a heuristic graph editing approach,” arXiv:2412.02704, 2024.",
  bicluster: "F. N. Abu-Khzam, L. Isenmann, and Z. Merchad, “Bicluster editing with overlaps: a vertex splitting approach,” arXiv:2505.03959, 2025.",
  fellows: "M. R. Fellows, J. Guo, C. Komusiewicz, R. Niedermeier, and J. Uhlmann, “Graph-based data clustering with overlaps,” Discrete Optimization, vol. 8, no. 1, pp. 2–17, 2011.",
  bonchi: "F. Bonchi, A. Gionis, and A. Ukkonen, “Overlapping correlation clustering,” Knowledge and Information Systems, vol. 35, pp. 1–32, 2013.",
  bocker: "S. Böcker, S. Briesemeister, and G. W. Klau, “Exact algorithms for cluster editing: evaluation and experiments,” Algorithmica, vol. 60, no. 2, pp. 316–334, 2011.",
  blasius: "T. Bläsius et al., “A branch-and-bound algorithm for cluster editing,” in Proc. SEA 2022, LIPIcs, vol. 233, 2022, pp. 13:1–13:19.",
  pace: "L. Kellerhals, T. Koana, A. Nichterlein, and P. Zschoche, “The PACE 2021 parameterized algorithms and computational experiments challenge: Cluster Editing,” in Proc. IPEC 2021, LIPIcs, vol. 214, 2021, pp. 26:1–26:18.",
  veldt: "N. Veldt, “Correlation clustering via strong triadic closure labeling: fast approximation algorithms and practical lower bounds,” arXiv:2111.10699, 2021.",
  dai: "H. Dai, E. B. Khalil, Y. Zhang, B. Dilkina, and L. Song, “Learning combinatorial optimization algorithms over graphs,” in Advances in Neural Information Processing Systems (NeurIPS), 2017.",
  eco: "T. D. Barrett, W. R. Clements, J. N. Foerster, and A. I. Lvovsky, “Exploratory combinatorial optimization with reinforcement learning,” in Proc. AAAI Conf. Artificial Intelligence, vol. 34, no. 4, 2020, pp. 3243–3250.",
  li: "Z. Li et al., “Deep graph reinforcement learning for solving multicut problem,” IEEE Trans. Neural Networks and Learning Systems, vol. 36, no. 7, pp. 12707–12720, 2025, doi: 10.1109/TNNLS.2024.3443413.",
  bengio: "Y. Bengio, A. Lodi, and A. Prouvost, “Machine learning for combinatorial optimization: a methodological tour d’horizon,” European Journal of Operational Research, vol. 290, no. 2, pp. 405–421, 2021.",
  angelini: "M. C. Angelini and F. Ricci-Tersenghi, “Modern graph neural networks do worse than classical greedy algorithms in solving combinatorial optimization problems like maximum independent set,” Nature Machine Intelligence, vol. 5, pp. 29–31, 2023.",
  amigo: "E. Amigó, J. Gonzalo, J. Artiles, and F. Verdejo, “A comparison of extrinsic clustering evaluation metrics based on formal constraints,” Information Retrieval, vol. 12, no. 4, pp. 461–486, 2009.",
  lfr09: "A. Lancichinetti and S. Fortunato, “Benchmarks for testing community detection algorithms on directed and weighted graphs with overlapping communities,” Physical Review E, vol. 80, 016118, 2009.",
  lfr08: "A. Lancichinetti, S. Fortunato, and F. Radicchi, “Benchmark graphs for testing community detection algorithms,” Physical Review E, vol. 78, 046110, 2008.",
  netrepo: "R. A. Rossi and N. K. Ahmed, “The network data repository with interactive graph analytics and visualization,” in Proc. AAAI Conf. Artificial Intelligence, 2015.",
  bendor: "A. Ben-Dor, R. Shamir, and Z. Yakhini, “Clustering gene expression patterns,” Journal of Computational Biology, vol. 6, no. 3–4, pp. 281–297, 1999.",
  shamir: "R. Shamir, R. Sharan, and D. Tsur, “Cluster graph modification problems,” Discrete Applied Mathematics, vol. 144, pp. 173–182, 2004.",
  bansal: "N. Bansal, A. Blum, and S. Chawla, “Correlation clustering,” Machine Learning, vol. 56, no. 1–3, pp. 89–113, 2004.",
  arrighi: "E. Arrighi, M. Bentert, P. G. Drange, B. D. Sullivan, and P. Wolf, “Cluster editing with overlapping communities,” in Proc. IPEC 2023, LIPIcs, vol. 285, 2023, pp. 2:1–2:12.",
  chagas: "G. O. Chagas, L. A. N. Lorena, and R. D. C. dos Santos, “A hybrid heuristic for the overlapping cluster editing problem,” Applied Soft Computing, vol. 81, 105482, 2019.",
  uno: "T. Uno, H. Maegawa, T. Nakahara, Y. Hamuro, R. Yoshinaka, and M. Tatsuta, “Micro-clustering by data polishing,” in Proc. IEEE BigData 2017, pp. 1012–1018.",
  faria: "L. Faria, C. M. H. de Figueiredo, and C. F. X. de Mendonça, “Splitting number is NP-complete,” in Proc. WG 1998, LNCS 1517; Discrete Applied Mathematics, vol. 108, no. 1–2, pp. 65–83, 2001.",
  firbassorge: "A. Firbas and M. Sorge, “On the complexity of establishing hereditary graph properties via vertex splitting,” in Proc. ISAAC 2024, LIPIcs; arXiv:2401.16296, 2024.",
  gaikwad: "A. Gaikwad, H. Kumar, S. Padmapriya, P. K. Patra, H. Sanklecha, and S. Maity, “Inclusive and exclusive vertex splitting into specific graph classes: NP hardness and algorithms,” arXiv:2510.26938, 2025.",
  jana: "S. Jana, S. K. Roy, and R. B. Sandeep, “Hardness of vertex splitting: cographs, chordal graphs, and beyond,” arXiv:2607.13517, 2026.",
  eades: "P. Eades and C. F. X. de Mendonça Neto, “Vertex splitting and tension-free layout,” in Proc. Graph Drawing (GD) 1995, LNCS 1027, pp. 202–211.",
  nollenburg: "M. Nöllenburg, M. Sorge, S. Terziadis, A. Villedieu, H.-Y. Wu, and J. Wulms, “Planarizing graphs and their drawings by vertex splitting,” in Proc. GD 2022, pp. 232–246; Journal of Computational Geometry, vol. 16, no. 1, 2025.",
  gronemann: "M. Gronemann, M. Nöllenburg, and A. Villedieu, “Splitting plane graphs to outerplanarity,” arXiv:2301.09440, 2023.",
  ahmed22: "R. Ahmed, S. Kobourov, and M. Kryven, “An FPT algorithm for bipartite vertex splitting,” in Proc. GD 2022, pp. 261–268.",
  ahmed23: "R. Ahmed et al., “Splitting vertices in 2-layer graph drawings,” arXiv:2301.10872, 2023.",
  paik: "D. Paik, S. Reddy, and S. Sahni, “Vertex splitting in DAGs and applications to partial scan designs and lossy circuits,” Int. Journal of Foundations of Computer Science, 1998.",
  epasto17: "A. Epasto, S. Lattanzi, and R. Paes Leme, “Ego-splitting framework: from non-overlapping to overlapping clusters,” in Proc. ACM SIGKDD (KDD), 2017.",
  epasto19: "A. Epasto and B. Perozzi, “Is a single embedding enough? Learning node representations that capture multiple social contexts,” in Proc. The Web Conference (WWW), 2019.",
  kool: "W. Kool, H. van Hoof, and M. Welling, “Attention, learn to solve routing problems!,” in Proc. Int. Conf. Learning Representations (ICLR), 2019.",
  wu: "Y. Wu, W. Song, Z. Cao, J. Zhang, and A. Lim, “Learning improvement heuristics for solving routing problems,” IEEE Trans. Neural Networks and Learning Systems, vol. 33, no. 9, pp. 5057–5069, 2022.",
  chen: "X. Chen and Y. Tian, “Learning to perform local rewriting for combinatorial optimization,” in Advances in Neural Information Processing Systems (NeurIPS), 2019.",
  ecord: "T. D. Barrett, C. W. F. Parsonson, and A. Laterre, “Learning to solve combinatorial graph partitioning problems via efficient exploration,” arXiv:2205.14105, 2022.",
  cappart: "Q. Cappart, D. Chételat, E. B. Khalil, A. Lodi, C. Morris, and P. Veličković, “Combinatorial optimization and reasoning with graph neural networks,” Journal of Machine Learning Research, vol. 24, no. 130, pp. 1–61, 2023.",
  bother: "M. Böther, O. Kißig, M. Taraz, S. Cohen, K. Seidel, and T. Friedrich, “What’s wrong with deep learning in tree search for combinatorial optimization,” in Proc. ICLR, 2022.",
  mnih: "V. Mnih et al., “Human-level control through deep reinforcement learning,” Nature, vol. 518, pp. 529–533, 2015.",
  ddqn: "H. van Hasselt, A. Guez, and D. Silver, “Deep reinforcement learning with double Q-learning,” in Proc. AAAI Conf. Artificial Intelligence, 2016.",
  dueling: "Z. Wang, T. Schaul, M. Hessel, H. van Hasselt, M. Lanctot, and N. de Freitas, “Dueling network architectures for deep reinforcement learning,” in Proc. Int. Conf. Machine Learning (ICML), 2016.",
  sutton: "R. S. Sutton and A. G. Barto, Reinforcement Learning: An Introduction, 2nd ed. Cambridge, MA, USA: MIT Press, 2018.",
  gilmer: "J. Gilmer, S. S. Schoenholz, P. F. Riley, O. Vinyals, and G. E. Dahl, “Neural message passing for quantum chemistry,” in Proc. ICML, 2017.",
  ils: "H. R. Lourenço, O. C. Martin, and T. Stützle, “Iterated local search,” in Handbook of Metaheuristics, F. Glover and G. Kochenberger, Eds. Boston, MA, USA: Springer, 2003, pp. 320–353.",
  wilcoxon: "F. Wilcoxon, “Individual comparisons by ranking methods,” Biometrics Bulletin, vol. 1, no. 6, pp. 80–83, 1945.",
  holm: "S. Holm, “A simple sequentially rejective multiple test procedure,” Scandinavian Journal of Statistics, vol. 6, no. 2, pp. 65–70, 1979.",
  dolan: "E. D. Dolan and J. J. Moré, “Benchmarking optimization software with performance profiles,” Mathematical Programming, vol. 91, pp. 201–213, 2002.",
  clusterone: "T. Nepusz, H. Yu, and A. Paccanaro, “Detecting overlapping protein complexes in protein-protein interaction networks,” Nature Methods, vol. 9, pp. 471–472, 2012.",
  mcl: "A. J. Enright, S. Van Dongen, and C. A. Ouzounis, “An efficient algorithm for large-scale detection of protein families,” Nucleic Acids Research, vol. 30, no. 7, pp. 1575–1584, 2002.",
};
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

const P = (t, o = {}) => new Paragraph({ children: runs(t), alignment: AlignmentType.JUSTIFIED, spacing: { after: 120 }, ...o });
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
      children: [new TextRun({ text: `Figure ${figNo}. `, bold: true, size: 19 }), ...runs(caption, { size: 19 })] }),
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
    shading: head ? { type: ShadingType.CLEAR, fill: "DCE6F2", color: "auto" } : undefined,
    margins: { top: 50, bottom: 50, left: 90, right: 90 },
    children: [new Paragraph({ alignment: (opts.align && opts.align[i]) || AlignmentType.LEFT,
      children: runs(String(t), { size: 18, bold: head || undefined }) })],
  });
  return [
    new Paragraph({ keepNext: true, spacing: { before: 160, after: 80 },
      children: [new TextRun({ text: `Table ${tabNo}. `, bold: true, size: 19 }), ...runs(caption, { size: 19 })] }),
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

// ---------------------------------------------------------------- title page
add(
  new Paragraph({ spacing: { before: 2400 }, children: [] }),
  new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: "RESEARCH PROPOSAL", bold: true, color: "52514E", size: 22, characterSpacing: 60 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 240, after: 120 }, children: [new TextRun({ text: "Learning Where to Split:", bold: true, size: 44, color: ACCENT })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 480 }, children: [new TextRun({ text: "Reinforcement-Learning-Guided Local Search for Graph Problems with Vertex Splitting", size: 32, color: ACCENT })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 80 }, children: [new TextRun({ text: "Omar Kaddoura", size: 26 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 1600 }, children: [new TextRun({ text: "5 October 2026", size: 22, color: "52514E" })] }),
);
// ---------------------------------------------------------------- abstract + toc
add(new Paragraph({ children: [new PageBreak()] }));
add(new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun("Abstract")] }));
add(P("Many real networks contain overlapping groups: a protein takes part in several complexes and a person belongs to several social circles. Graph clustering by editing forces every vertex into exactly one group. ^^Vertex splitting^^ removes this limit: a vertex may be replaced by copies, one per group. Splitting is used for overlapping clustering, for 2-club clustering, for graph drawing and for circuit design, but every existing method is either a complexity result, an exact algorithm for small inputs, or a hand-designed heuristic for one problem. No learned method exists."));
add(P("This proposal asks whether reinforcement learning (RL) can learn better vertex-splitting decisions than hand-designed rules, with one agent for several splitting problems. Preliminary experiments on 331 graphs indicate where improvement is possible. The only published heuristic for Cluster Editing with Vertex Splitting (CEVS), GHCEVS, is on average 73% above the optimum on sparse graphs and up to about 300% above the best-known solution on dense graphs. A strong local search closes most of that gap on sparse graphs, but on dense random graphs it is still 4–5% above the best-known solution after 1 s and 1–2% after 60 s, and exact solvers fail from about 40 vertices."));
add(P("We propose an improvement-style Markov decision process in which the agent repeatedly chooses where a local search acts, over a problem-independent representation of the solution as a family of overlapping clusters; each splitting problem enters only as a plug-in that defines move costs. A bilevel graph neural network, trained with n-step dueling double DQN, scores every vertex. The method is first developed for CEVS and then applied, unchanged, to 2-club clustering with splitting and split-only clustering. Evaluation uses exact optima where available, equal-step and equal-time comparisons against unguided search and best-of-N baselines, paired statistical tests and a go/no-go checkpoint. The target venue is IEEE Transactions on Neural Networks and Learning Systems."));
add(new Paragraph({ spacing: { before: 120 }, children: [new TextRun({ text: "Keywords: ", bold: true }), new TextRun("vertex splitting; cluster editing; overlapping clustering; deep reinforcement learning; graph neural networks; learned local search; combinatorial optimization.")] }));
add(new Paragraph({ children: [new PageBreak()] }));
add(new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun("Contents")] }));
add(new TableOfContents("Contents", { hyperlink: true, headingStyleRange: "1-2" }));

// ================================================================ 1
add(H1p("1. Introduction"));
add(H2("1.1 Background"));
add(P("Graph clustering finds groups of vertices that are densely linked inside and sparsely linked to the rest. A classical model is ^^Cluster Editing^^: change as few vertex pairs as possible (add or delete edges) so that the graph becomes a ^^cluster graph^^, a disjoint union of cliques {bendor,shamir}. Cluster Editing is the unweighted form of correlation clustering {bansal} and has strong exact and heuristic solvers {bocker,blasius,pace}."));
add(P("Cluster Editing has one built-in limitation: each vertex ends in exactly one cluster. In many networks this is false. Proteins belong to several complexes, words have several senses, and people belong to several communities. Forcing such a vertex into one cluster either breaks a true group or merges two groups into one. Fellows et al. {fellows} were the first to model overlap in graph-based clustering. Abu-Khzam et al. {cevs} proposed a simpler and more general device: the ^^vertex split^^."));
add(...FIGURE("fig1_split.png", "One vertex split. (a) Vertex v belongs to two groups, {a, u, v} and {v, w, b}; (u, v, w) is a conflict triple. (b) Splitting v into v₁ and v₂ yields a cluster graph with one operation. Without splitting, two edge deletions are needed and one true group loses v.", 6.0));

add(H2("1.2 Problem definition"));
add(P("Let G = (V, E) be a simple, unweighted, undirected graph with n = |V|. A ^^conflict triple^^ (u, v, w) has uv ∈ E, vw ∈ E and uw ∉ E; G is a cluster graph exactly when it has no conflict triple. Three operations are allowed, each with cost 1:"));
add(B("**Add** an edge uw, or **delete** an edge uv."));
add(B("**Split** a vertex v (exclusive split {cevs,ghcevs}): replace v by two copies v₁, v₂ whose neighbourhoods partition N(v), with N[v₁] ∩ N[v₂] = ∅, u ∈ N(v₁) and w ∈ N(v₂) for some conflict triple (u, v, w)."));
add(P("**Cluster Editing with Vertex Splitting (CEVS)** asks for the shortest sequence of operations that turns G into a cluster graph; its length is denoted k. CEVS is NP-hard and fixed-parameter tractable in k {cevs}. A key observation for this project is that any solution can be described by its final ^^cluster family^^ 𝒞, a set of vertex subsets (clusters) of V that may overlap. If vertex v lies in m_v clusters and c_uv is the number of clusters containing both u and v, the minimum number of operations that realise 𝒞 is"));
add(EQ("k(𝒞) = Σ_v (m_v − 1) + Σ_{u<v} | c_uv − e_uv |,     e_uv = [uv ∈ E]"));
add(P("The first sum counts splits (a vertex in m_v clusters needs m_v − 1 splits) and the second counts edge edits. We proved that this value is both a lower bound for every operation sequence that ends in 𝒞 and achievable by an explicit legal sequence; our implementation replays and checks this sequence for every reported solution. Equation (1) turns CEVS into a search over overlapping cluster families, which is the representation our RL agent works on."));
add(P("CEVS is one member of a family of ^^vertex-splitting problems^^ that share the same split operation but differ in the target graph class and in the allowed edits:"));
add(...TABLE("Vertex-splitting problems targeted by this project (in order of priority).",
  ["Problem", "Target class", "Allowed operations", "Published practical method"],
  [["CEVS {cevs}", "disjoint cliques", "add, delete, split", "GHCEVS (greedy) {ghcevs}"],
   ["2-club clustering with splitting {twoclub}", "disjoint 2-clubs (diameter ≤ 2)", "delete, split", "2CCEDVS (heuristic) {twoclub}"],
   ["Cluster vertex splitting (split-only) {firbas24}", "disjoint cliques", "split only", "none (complexity only)"],
   ["Planarization by splitting {nollenburg}", "planar graphs", "split only", "none for general graphs (feasibility to be checked)"]],
  [2500, 1900, 1700, 2926]));

add(H2("1.3 Significance"));
add(P("Vertex splitting is used in several areas. In overlapping clustering and community detection, it turns overlap detection into graph editing with exact objective values and interpretable operations {cevs,twoclub,bentert}; ego-splitting {epasto17} and persona embeddings {epasto19} apply the same idea at web scale. In computational biology, cluster editing was first used to cluster gene-expression data {bendor}, and protein-interaction networks are a standard test bed for overlapping 2-club clustering {twoclub,netrepo}. In graph drawing, splitting vertices removes crossings (planarization) or reduces a drawing to a simpler class {nollenburg,gronemann,eades,ahmed22,ahmed23}. In circuit design, splitting vertices of directed acyclic graphs limits path lengths in partial-scan designs {paik}."));
add(P("All these problems are NP-hard {faria,firbas24,firbassorge}, so practical use depends on heuristics. Better heuristics therefore lead directly to better overlapping clusters, cleaner drawings and fewer operations on inputs that exact methods cannot handle."));

add(H2("1.4 Motivation"));
add(P("Two observations motivate the project. First, few practical methods exist for splitting problems, and they perform poorly. For CEVS the only practical algorithm is GHCEVS {ghcevs}, a four-page conference heuristic without public code, which was never compared with optimal solutions. Our reimplementation shows that it is on average 73% above the optimum on small sparse graphs (Section 3). Second, RL has recently produced strong results on closely related graph partitioning problems: Li et al. {li} solve multicut (correlation clustering without overlap) with a bilevel graph network and dueling double DQN and beat greedy and local-search solvers, and ECO-DQN {eco} showed that an agent which improves a solution with reversible moves outperforms agents that build one. Li et al. explicitly list reversible actions and other partitioning problems as future work {li}. Vertex splitting extends this setting to partitioning with overlap. The problem addressed in this proposal is that hand-designed heuristics make poor decisions about where to split, move or edit; we develop and evaluate an RL agent that learns these decisions, with one design shared across several splitting problems."));

// ================================================================ 2
add(H1("2. Literature Review"));
add(H2("2.1 Review method"));
add(P("The review was built in two passes. The first pass started from the core papers of the project (CEVS {cevs}, GHCEVS {ghcevs}, 2CCEDVS {twoclub}, ECO-DQN {eco} and Li et al. {li}) and followed their references and citing papers (backward and forward snowballing) in DBLP, arXiv and the publishers’ digital libraries. The second pass used keyword searches combining “vertex splitting”, “cluster editing”, “overlapping clustering/correlation clustering”, “splitting number”, “planarization”, with “heuristic”, “exact”, “reinforcement learning” and “graph neural network”. A paper was kept if it (i) defines or studies an operation that replaces a vertex by copies, (ii) gives an exact method, benchmark or bound used to judge clustering-by-editing solutions, or (iii) learns heuristics for graph combinatorial optimization with RL. This produced 40 papers, grouped into four themes. A systematic Google Scholar and Scopus search with a logged query string will be carried out to confirm the novelty claim."));

add(H2("2.2 Theme 1: clustering by editing plus splitting"));
add(P("Cluster Editing was introduced for gene-expression clustering {bendor} and shown NP-hard by Shamir et al. {shamir}; correlation clustering {bansal} is its weighted and approximation-oriented form. Fellows et al. {fellows} gave the first overlap model, which bounds how many clusters a vertex may join. Bonchi et al. {bonchi} studied overlapping correlation clustering with local-search heuristics evaluated against ground truth. Abu-Khzam et al. {cevs} introduced the vertex-splitting operation and CEVS and proved it fixed-parameter tractable; the algorithm is of theoretical interest and is not meant for practice. Arrighi et al. {arrighi} studied cluster editing with overlapping communities from a parameterized view, and Bentert et al. {bentert} gave a 7-approximation for correlation clustering with ^^permissive^^ vertex splitting (copies may share neighbours), together with strong inapproximability results. Abu-Khzam et al. extended splitting to bicluster editing {bicluster}."));
add(P("Only three practical algorithms for editing with splitting or overlap exist. GHCEVS {ghcevs} first marks each edge as ^^permanent^^ or ^^forbidden^^ using common-neighbour ratios (an idea from data polishing {uno}), then repeatedly resolves a conflict triple: it splits the middle vertex if both edges are permanent and the third pair is forbidden, otherwise it applies the cheapest edge edit. It was compared only with cluster editing without splitting and with k-means. 2CCEDVS {twoclub} targets disjoint 2-clubs with deletions and splits, uses random walks to grow clusters, and is evaluated on LFR overlapping benchmarks {lfr09} and biological networks {netrepo} against ClusterONE {clusterone} and MCL {mcl}. Chagas et al. {chagas} proposed a hybrid metaheuristic for a different overlapping cluster editing model. None of these methods uses learning, none has been compared with exact optima, and each is designed for a single problem."));

add(H2("2.3 Theme 2: pure vertex splitting towards different targets"));
add(P("Vertex splitting alone, without edge edits, has a long history. The ^^splitting number^^ of a graph (the fewest splits that make it planar) is NP-complete {faria}. Firbas and Sorge {firbassorge} studied splitting towards any hereditary graph class, which is the most general framing of our project, and Firbas et al. {firbas24} studied split-only clustering (Cluster Vertex Splitting). Recent work gives hardness results for splitting into cographs, chordal graphs and other classes {gaikwad,jana}, which shows that the topic is active. In graph drawing, splitting removes crossings {nollenburg}, reaches outerplanarity {gronemann}, solves bipartite drawing problems {ahmed22} and simplifies 2-layer drawings {ahmed23}; Eades and de Mendonça {eades} added splitting to spring layouts. In circuit design, splitting limits path length in DAGs {paik}. At web scale, ego-splitting {epasto17} and Splitter embeddings {epasto19} split nodes into personas. Across this theme, every method is a complexity result, an exact or FPT algorithm, or a rule designed for one target."));

add(H2("2.4 Theme 3: exact methods, benchmarks and lower bounds"));
add(P("Judging a heuristic requires a reference. For Cluster Editing without splitting, exact ILP and branch-and-bound solvers reach graphs of about 1,000 vertices {bocker,blasius}, and the PACE 2021 challenge {pace} published exact-track instances (dense, up to a few hundred vertices) and heuristic-track instances with up to about two million vertices; KaPoCE, the heuristic-track winner, has public code {pace}. When exact solutions are out of reach, practical lower bounds {veldt} and best-known solutions {pace} are used. For overlapping clustering with ground truth, the LFR benchmark and its overlapping version {lfr08,lfr09} and the FBCubed measure {amigo} are standard; the Network Repository {netrepo} provides real networks. No exact solver, lower bound or benchmark suite exists for CEVS or any other splitting problem, which is why GHCEVS has not been evaluated against the optimum."));

add(H2("2.5 Theme 4: reinforcement learning for graph combinatorial optimization"));
add(P("Learning heuristics for combinatorial optimization is an active field {bengio,cappart}. Two families exist. ^^Construction^^ methods build a solution step by step: Dai et al. {dai} combined a structure2vec graph embedding with DQN {mnih}, and Kool et al. {kool} used attention models for routing. ^^Improvement^^ methods start from a solution and learn which local change to make: Chen and Tian {chen} learned local rewriting, Wu et al. {wu} learned improvement heuristics for routing (IEEE TNNLS), and ECO-DQN {eco} learned reversible vertex flips for Max-Cut, with rewards for new best solutions and features that let the agent explore; ECORD {ecord} made this approach scale. Closest to our problem, Li et al. {li} formulated multicut as an edge-contraction MDP, used a GNN over both the current contracted graph and the original graph (bilevel), trained it with 3-step dueling double DQN {ddqn,dueling}, and used an ensemble of ten saved policies at test time. Their greedy baselines were only 2–4% worse than optimal, and the learned method consistently closed part of this gap."));
add(P("A recurring warning is that learned solvers can lose to simple classical heuristics when compared fairly {angelini,bother}. Strong, equal-budget baselines, including the same search without learning, are therefore essential, and our design (Section 6) is built around this."));

add(H2("2.6 Comparison of the closest works"));
add(...TABLE("Closest works compared on the properties this project needs.",
  ["Work", "Problem", "Overlap / split", "Method", "Learned", "vs. optimum", "Code"],
  [["GHCEVS {ghcevs}", "CEVS", "yes", "greedy rules", "no", "no", "no"],
   ["2CCEDVS {twoclub}", "2-club + split", "yes", "random-walk heuristic", "no", "no", "no"],
   ["Bentert et al. {bentert}", "CC + permissive split", "yes", "approximation", "no", "bound only", "–"],
   ["Bonchi et al. {bonchi}", "overlapping CC", "yes", "local search", "no", "no", "–"],
   ["Böcker et al. {bocker}", "cluster editing", "no", "exact ILP / B&B", "no", "exact", "yes"],
   ["ECO-DQN {eco}", "Max-Cut", "no", "RL, improvement", "yes", "yes (small)", "yes"],
   ["Li et al. {li}", "multicut", "no", "RL, construction", "yes", "yes (CPLEX)", "yes"],
   ["This project", "CEVS, 2-club, split-only", "yes", "RL-guided local search", "yes", "yes + bounds", "yes"]],
  [1900, 1450, 950, 1700, 850, 1150, 1026], { align: [null, null, C, null, C, C, C] }));

add(H2("2.7 Literature review map"));
add(P(`${figRef()} is the literature review map. It reads from top to bottom: the topic; the four themes; sub-groups within each theme with all 40 papers, their reference numbers and, for the papers this project builds on, how each one is used; what each theme leaves open; and how these open points combine into the research gap that this study addresses. Appendix A lists the same papers with short notes.`));
add(...FIGURE("fig2_litmap_full.png", "Literature review map (40 papers in four themes). Bold with ★: core references. Orange arrows: how this project uses a paper (problem, baseline, template, test data or metric).", 6.3));

// ================================================================ 3
add(H1("3. Research Gap"));
add(P("The review yields five gaps. Each is stated together with the evidence that supports it; the quantitative evidence comes from our own preliminary experiments, in which every method was run on the same graphs and every solution was replayed and checked for legality."));
add(H2("3.1 The gaps"));
add(...TABLE("Research gaps and supporting evidence.",
  ["#", "Gap", "Evidence"],
  [["G1", "No learned method exists for any vertex-splitting problem.", "Themes 1–2 contain only complexity results, exact/FPT algorithms and hand-designed heuristics; RL work (Theme 4) targets partitioning without overlap {li,eco}. To be confirmed by a systematic search."],
   ["G2", "The practical state of the art is weak and was never measured against the optimum.", "GHCEVS {ghcevs} was evaluated only against no-split editing and k-means. Our results: 73% above optimum on average on sparse graphs, 43% on large sparse graphs, up to about 300% above best-known on dense graphs (Tables 5–6)."],
   ["G3", "On dense graphs, neither exact methods nor fast heuristics are good enough.", "The exact cover ILP solves sparse graphs up to 2,000 vertices but fails from about 40 vertices at 30% density (34 of 36 dense synthetic graphs). Local search is 4–5% above best-known after 1 s on dense random graphs (Figure 4)."],
   ["G4", "Methods are problem-specific; nothing is shared across splitting targets.", "GHCEVS, 2CCEDVS and the drawing heuristics each hard-code one target {ghcevs,twoclub,nollenburg}; Firbas and Sorge {firbassorge} show the operation is common to many targets."],
   ["G5", "RL for graph partitioning cannot represent overlaps.", "Li et al. contract edges, so the graph only shrinks and each vertex ends in one cluster {li}; splitting makes the graph grow. Li et al. list reversible actions and new problems as future work."]],
  [550, 3000, 5476]));

add(H2("3.2 Preliminary evidence"));
add(P("To test whether there is room for learning before building an agent, we implemented and tested: GHCEVS (every ambiguity of the paper resolved and recorded), a randomised best-of-N version of GHCEVS, an iterated local search {ils} over cluster families based on Equation (1), an exact cluster-cover ILP (validated against brute-force search on 227 small graphs with zero mismatches), a column-generation lower bound, and generators for planted, Erdős–Rényi (ER), Barabási–Albert (BA), Watts–Strogatz (WS) and overlapping LFR graphs, plus a loader for the PACE 2021 instances {pace}."));
add(...TABLE("Mean gap to the optimum on sparse graphs (optimum proven by the exact ILP).",
  ["Setting", "Graphs", "GHCEVS", "Best-of-10", "Best-of-50", "Local search", "Exact ILP time"],
  [["n = 20–60, 5 families", "150", "73.3% (31–170)", "25.5%", "18.6%", "0.6% (1 s), 0.4% (5 s)", "≤ 22 s"],
   ["n = 200–2,000, 5 families", "100", "42.5% (13–75)", "27.5%", "–", "3.1% (1 s), 1.3% (60 s)", "≤ 8.2 min"]],
  [1900, 750, 1350, 1050, 1050, 1800, 1126], { align: [null, C, C, C, C, C, C],
    note: "Ranges in brackets are family means. At 2,000 vertices the solver tolerance allows an error of at most one operation." }));
add(...FIGURE("fig3_greedy.png", "Gap to the optimum of GHCEVS {ghcevs}, best-of-50 GHCEVS and our local search (5 s) on 150 sparse graphs. Restarts reduce the gap of the published heuristic but do not close it; local search nearly closes it.", 6.0));
add(...TABLE("Dense graphs: mean gap to the best-known solution (no optimum available).",
  ["Family (density)", "Graphs", "Exact ILP", "GHCEVS", "LS 1 s", "LS 10 s", "LS 60 s"],
  [["ER p = 0.3 (≈30%)", "9", "2 of 9 solved", "36.8%", "4.9%", "2.4%", "1.3%"],
   ["ER p = 0.5 (≈50%)", "9", "0 of 9", "46.3%", "4.1%", "2.8%", "2.2%"],
   ["Dense LFR (15–37%)", "9", "0 of 9", "74.0%", "1.7%", "0.7%", "0.7%"],
   ["Planted dense (22–50%)", "9", "0 of 9", "303.2%", "0.0%", "0.0%", "0.0%"],
   ["PACE 2021 exact track, n ≤ 100 (median 40%)", "45", "7 of 45", "218.0%", "1.0%", "0.5%", "0.4%"]],
  [2900, 800, 1150, 1050, 1000, 1000, 1126], { align: [null, C, C, C, C, C, C],
    note: "n = 40, 60, 100 for synthetic graphs (3 seeds each). Best-known = best of three 120-s local-search runs, so gaps are lower estimates of the true gap. The largest single-graph gap after 60 s is 6.2% (ER) and 6.3% (PACE)." }));
add(...FIGURE("fig4_dense.png", "Anytime behaviour of the local search on dense graphs. On random dense graphs it needs a minute to get within 1–2% of the best-known solution; on planted groups it is exact almost at once (0%, not shown).", 5.8));

add(H2("3.3 Implications"));
add(P("The published baseline leaves a large gap (G2). Any reasonable search improves on GHCEVS, so outperforming GHCEVS alone would not be a convincing result for RL; the appropriate comparison is the same search without learning."));
add(P("On sparse and clearly structured graphs, local search is already within 0–2% of the optimum. On dense random and real graphs it remains 4–5% above the best-known solution after 1 s and 1–2% after 60 s, and up to 6% on individual graphs (G3). An improvement must therefore come from better choices of where to act, which reach good solutions in fewer steps. This is comparable to the setting of Li et al., whose greedy baselines were 2–4% from optimal {li}."));
add(P("An earlier split-only experiment with inclusive splits found greedy splitting 6–10% above the optimum (best-of-50: 4–5%) on dense random graphs with 18–26 vertices, which indicates similar room for the second problem class."));
add(P("One limitation remains. The column-generation lower bound is tight on all sparse test graphs, but on dense graphs it does not yet give a useful proven bound, although its LP value matches the best-known value. Until this is resolved, gaps on dense graphs are reported against best-known solutions, as is common practice {pace}."));

// ================================================================ 4
add(H1("4. Research Questions, Objectives and Contributions"));
add(H2("4.1 Main research question"));
add(BOX("Main research question (RQ)", [
  "Can a reinforcement-learning agent learn where to apply local moves in vertex-splitting problems, so that it finds better solutions than the same search without learning, at equal step and time budgets, and can one agent design serve several splitting problems?"]));
add(H2("4.2 Sub-questions and hypotheses"));
add(...TABLE("Sub-questions and testable hypotheses.",
  ["", "Sub-question", "Hypothesis (tested in)"],
  [["RQ1", "On dense CEVS instances with 20–40 vertices, does the learned vertex choice reach lower k than unguided and random vertex choice at the same number of steps and the same wall-clock time?", "H1: the learned policy (H = 1) gives lower k than the unguided search on a majority of instances, with a significant paired difference (E2, the go/no-go test)."],
   ["RQ2", "Does the policy trained on 20–40 vertices generalise to larger graphs (60–200), unseen graph families and real PACE instances?", "H2: the advantage of RQ1 persists at 2–5× the training size and on PACE graphs (E3)."],
   ["RQ3", "Can the same agent be applied to 2-club clustering and split-only clustering by changing only the problem plug-in, and does it beat the published heuristics there?", "H3: with retraining but no design change, the agent beats 2CCEDVS and its own unguided search on the 2-club benchmarks of {twoclub} (E5)."],
   ["RQ4", "Which design parts produce the gain: the bilevel graph, the features, the reward, the ensemble size H, and letting the agent also choose the move?", "H4: removing the same-cluster edges or the ensemble reduces the gain; H = 10 beats best-of-10 baselines at equal time (E4, E6)."]],
  [700, 4400, 3926]));

add(H2("4.3 Objectives"));
add(...TABLE("Objectives, linked to research questions and milestones.",
  ["", "Objective", "RQ", "Milestone"],
  [["O1", "Build a problem-independent improvement environment for vertex splitting (cluster families, reversible moves, plug-in costs) and verify it (incremental costs equal full recomputation; every result replays legally).", "all", "M0 (done)"],
   ["O2", "Design and train a bilevel GNN agent with n-step dueling double DQN; show that it learns on tiny graphs with known optima.", "RQ1", "M1"],
   ["O3", "Show, or refute, that learned vertex choice beats unguided search on dense CEVS graphs at equal budgets.", "RQ1", "M2 (go/no-go)"],
   ["O4", "Measure generalisation to larger sizes, unseen families and real PACE graphs.", "RQ2", "M3"],
   ["O5", "Add 2-club and split-only plug-ins (planarization if feasible) and evaluate against their baselines.", "RQ3", "Phase 3"],
   ["O6", "Run ablations, ensemble and time-quality studies with statistics; release code, data and results.", "RQ4", "Phase 4"]],
  [600, 5600, 900, 1926], { align: [null, null, C, C] }));

add(H2("4.4 Proposed contribution"));
add(P("The contribution of the paper is the RL method and the evidence that it works across problems. Exact solvers, lower bounds and the plain local search are evaluation tools and the ablation baseline; they are released but are not claimed as contributions."));
add(N("**C1. The first learned method for vertex-splitting problems.** An improvement MDP over overlapping cluster families, in which the agent chooses where a local search acts. Representing copies of a vertex as cluster memberships solves the growing-graph problem that prevents edge-contraction RL {li} from modelling overlap (G1, G5)."));
add(N("**C2. One agent design for several splitting problems.** A problem-independent core (vertices, clusters, moves) with each problem as a plug-in that only defines move costs and legality; the same network and training are evaluated on CEVS, 2-club with splitting and split-only clustering (G4)."));
add(N("**C3. A fair evaluation of learned splitting decisions.** Equal-step and equal-time comparisons against the same search without learning, random choice, best-of-N restarts and published heuristics, with exact optima where available and paired statistics; this answers the known concern that learned solvers can lose to simple heuristics {angelini,bother} (G2, G3)."));

// ================================================================ 5
add(H1("5. Methodology"));
add(H2("5.1 Research approach"));
add(P("The project follows a constructive, quantitative and experimental approach: an algorithm is designed, implemented and tested against explicit hypotheses on controlled synthetic data and on public real data. The work is organised in checkpoints with pass criteria (M0–M3), so that a negative result is detected early and the design can be revised before effort is spent on further problems. Every interpretation of an ambiguous published method is recorded in a decision log with its reason, and all experiments use fixed seeds, configuration files and CSV outputs."));
add(...FIGURE("fig6_flow.png", "Research workflow. Each checkpoint has a pass criterion; M2 is a go/no-go decision for the whole RL approach.", 6.3));

add(H2("5.2 Representation: solutions as cluster families"));
add(P("Instead of editing the graph directly, the agent edits a family 𝒞 of overlapping clusters. A vertex that lies in m clusters corresponds to m − 1 splits; Equation (1) gives the exact number of operations, and a certificate routine turns any family into a legal operation sequence of exactly that length. This has three advantages. (i) The graph does not grow: copies are just memberships, so the network always sees n vertices. (ii) Moves are reversible, which ECO-DQN {eco} showed to be important. (iii) The cost change of each move can be computed incrementally; tests compare it with a full recomputation on more than 8,000 random moves."));

add(H2("5.3 The Markov decision process"));
add(P(`The MDP follows the improvement style of ECO-DQN {eco} (${figRef()}).`));
add(B("**State** s_t: the graph G, the current family 𝒞_t, and features. Eight features per vertex: degree; number of clusters containing v; the best gain over all moves of v and per move type (add/split, move, remove); v’s contribution to the cost; steps since v was last chosen. Gains are scaled by 1 + degree and clipped. Three global features: (current − best cost)/n, steps left, best/initial cost."));
add(B("**Action** a_t (Version A): choose one vertex v. A rule then applies v’s best move from the plug-in move set: add v to a cluster (a split), move v between clusters, remove v from a cluster, merge two touching clusters, or form a pair from an uncovered edge. The move is applied even if it is uphill, so the agent can leave local optima. Vertices without a legal move are masked. **Version B** (only if A works) lets the agent also choose the move."));
add(B("**Reward**: r_t = (best cost so far − new cost)/n if a new best is reached, else 0. The rewards of an episode sum to (initial − best)/n, so the agent is paid for the best solution found, not for the final one."));
add(B("**Episode**: starts from GHCEVS’s clusters and lasts T = 2n steps; the result is the best family of the episode, cleaned and converted into a checked operation sequence."));
add(...FIGURE("fig5_method.png", "One step of the improvement MDP. The network scores every vertex; the agent picks one; the problem plug-in applies that vertex’s best move; the reward pays only for new best solutions.", 6.3));

add(H2("5.4 Network"));
add(P("The Q-network is a message-passing graph neural network {gilmer} with two edge types, the original edges E and the same-cluster links of 𝒞_t. Using both graphs is the bilevel idea of Li et al. {li}, whose ablation showed that both are needed. With input features x_v:"));
add(EQ("h_v ← ReLU( W_s h_v + W_E mean_{u∈N_E(v)} h_u + W_C mean_{u∈N_𝒞(v)} h_u )"));
add(P("with L = 2 rounds and 64 hidden units (the best setting in {li}). A dueling head {dueling} separates the value of the state from the advantage of each vertex:"));
add(EQ("Q(s, v) = V(s) + A(s, v) − mean_{u valid} A(s, u)"));
add(P("V uses the mean vertex embedding and the embedded global features; A uses h_v and the same graph summary. Several graphs are processed as one disjoint batch. Because messages are local, the same network applies to graphs of any size."));

add(H2("5.5 Learning algorithm"));
add(P("Training uses n-step dueling double DQN {mnih,ddqn,dueling,sutton}, as in Li et al. {li}. The target for a transition at time t is"));
add(EQ("y_t = Σ_{i=0}^{n−1} γ^i r_{t+i} + γ^n Q_target( s_{t+n}, argmax_v Q(s_{t+n}, v) )"));
add(P("with the Huber loss between y_t and Q(s_t, a_t). The main settings are listed below; they follow Li et al. where possible and are fixed in configuration files."));
add(...TABLE("Learning settings (checkpoint M1; later checkpoints change only graph sizes and training length).",
  ["Setting", "Value", "Setting", "Value"],
  [["n-step, discount γ", "3, 0.95", "Optimiser", "AdamW, lr 3·10⁻⁴"],
   ["Replay memory", "50,000 transitions", "Batch", "64 transitions"],
   ["Target network update", "every 1,000 learning steps", "Gradient clipping", "10"],
   ["Exploration ε", "0.3 → 0.05 (first half)", "Parallel games", "16"],
   ["Message-passing rounds", "2", "Hidden size", "64"],
   ["Training graphs", "fresh each episode", "Hardware", "NVIDIA RTX A4500 GPU"]],
  [2300, 2213, 2300, 2213]));

add(H2("5.6 Inference"));
add(P("At test time the agent acts greedily for T steps. We report a single policy (H = 1) and an ensemble of H = 10 saved policies that keeps the best solution, as in Li et al., who found a large gain from H = 1 to about 3 {li}. Ensembles are always compared with baselines that receive the same number of runs (best-of-10) and the same total time."));

add(H2("5.7 Problem plug-ins"));
add(P("A plug-in provides three things: the start solution, the cost change of each move, and which moves are legal. CEVS uses Equation (1) and the incremental cluster state of the local search. The 2-club plug-in allows only deletions and splits, and a cluster is legal if its induced diameter is at most 2; its start solution is 2CCEDVS {twoclub}, which we reimplemented from the paper. The split-only plug-in forbids edge edits; the exact split definition used by Firbas et al. {firbas24} will be checked before implementation. Planarization {nollenburg} needs a different target test and is included only if a feasibility check (code, baselines, test graphs) succeeds."));

add(H2("5.8 Reference methods used for evaluation"));
add(B("**Exact cluster-cover ILP**: picks candidate clusters with safe pruning (each member must have enough neighbours inside the cluster) and is solved with HiGHS; it is optimal on sparse graphs up to 2,000 vertices."));
add(B("**Brute force** over operation sequences for tiny graphs, used to validate the ILP."));
add(B("**Column-generation lower bound** for dense graphs (LP relaxation of the cover model over all vertex sets); repaired pricing is in progress (Section 3.3)."));
add(B("GHCEVS, best-of-N GHCEVS, our iterated local search, and 2CCEDVS for 2-club."));
add(P("Each of these was tested before use: unit tests, replay of every solution, and cross-checks between independent exact methods on 248 small graphs."));

// ================================================================ 6
add(H1("6. Experimental Design and Evaluation"));
add(H2("6.1 Datasets"));
add(...TABLE("Datasets. Validation and test graphs are generated once, saved to files and never used for training.",
  ["Dataset", "Size (vertices)", "Use", "Reference value"],
  [["Tiny ER and planted graphs", "10–15 (60 val.)", "M1 sanity check", "exact optimum"],
   ["Dense ER (p 0.3–0.6), dense planted, dense LFR", "20–40", "training (fresh), M2 validation and test", "best-known; exact where it finishes"],
   ["Same families, larger", "60, 80, 100, 200", "M3 size generalisation", "best-known, lower bound"],
   ["BA and WS graphs (not trained on)", "40–100", "M3 family generalisation", "exact or best-known"],
   ["PACE 2021 exact track {pace}", "10–100 (47 graphs)", "M3 real data", "exact (small), best-known"],
   ["Overlapping LFR {lfr09}, Network Repository bio graphs {netrepo}", "as in {twoclub}", "2-club experiments", "F-score, distances, ground truth (LFR)"],
   ["Sparse graphs of Section 3", "20–2,000", "sanity: no loss where search is already optimal", "exact optimum"]],
  [3000, 1500, 2600, 1926]));
add(P("Per (family, size) cell the test set has 50 graphs, as in Li et al. {li}. Because the LFR generator and random generators can produce different graphs on different machines, all evaluation graphs are generated once on the experiment machine and stored."));

add(H2("6.2 Baselines and ablations"));
add(...TABLE("Methods compared. All learned and unguided players run in the same environment and the same code.",
  ["Method", "Role"],
  [["GHCEVS {ghcevs} and best-of-N GHCEVS (N = 10, 50; also time-matched)", "published baseline and its restart version"],
   ["Unguided search: greedy vertex choice (largest gain, 5-step tabu) in the same game", "main ablation: identical search, no learning"],
   ["Random vertex choice in the same game", "lower reference for the choice"],
   ["Iterated local search (our implementation)", "strongest non-learned heuristic"],
   ["Exact cover ILP; lower bound; best-known solution", "reference values for gaps"],
   ["2CCEDVS {twoclub}, ClusterONE {clusterone}, MCL {mcl}", "2-club experiments"],
   ["KaPoCE {pace} (cluster editing without splitting)", "shows the value of splitting on PACE graphs"],
   ["Ablations: no same-cluster edges; fewer features; plain DQN (no dueling / double); 1-step returns; H = 1 vs 3 vs 10; Version A vs B", "RQ4"]],
  [5600, 3426]));

add(H2("6.3 Metrics"));
add(B("**Solution quality**: number of operations k (main metric); relative gap (k − k_ref)/k_ref to the optimum, the lower bound or the best-known value; number of splits."));
add(B("**Speed**: wall-clock time; steps and time until a target quality is first reached (time-to-target); anytime curves of best k over time."));
add(B("**Clustering quality** when ground truth exists: FBCubed {amigo}; within-cluster average distance; for 2-club, F-score and intra/inter-cluster distances as in {twoclub}."));
add(B("**Training cost**: GPU hours to reach the reported policy, reported separately from test-time cost."));

add(H2("6.4 Experiments"));
add(...TABLE("Planned experiments with pass criteria.",
  ["", "Experiment", "Pass criterion / output"],
  [["E1", "M1: short training run on tiny graphs from singleton start; compare with random choice on 60 graphs with known optimum.", "Learned player reaches the optimum more often and in fewer steps than random."],
   ["E2", "M2 (go/no-go): dense 20–40 vertices, start from GHCEVS; learned (H = 1) vs unguided vs random at equal steps (T = 2n) and at equal time.", "Lower k than unguided on a majority of test graphs with a significant paired test on at least 2 of 3 dense families; otherwise stop and revise (features, Version B, reward)."],
   ["E3", "M3: the M2 policies on 60–200 vertices, BA/WS (unseen) and PACE graphs; no retraining.", "Gain persists; report where it fades."],
   ["E4", "Ensemble and budgets: H = 1, 3, 10 vs best-of-N baselines and iterated local search with the same runs and time; anytime curves 1–60 s.", "Quality–time trade-off; H = 10 vs best-of-10 at equal time."],
   ["E5", "Other problems: retrain on 2-club and split-only plug-ins; compare with 2CCEDVS, ClusterONE, MCL and unguided search.", "Same design beats the problem’s own unguided search and the published heuristic."],
   ["E6", "Ablations of Section 6.2 on the M2 test set.", "Contribution of each design part."]],
  [550, 5000, 3476]));

add(H2("6.5 Fair comparison protocol"));
add(B("All methods run on the same graphs, on the same machine, single-threaded at test time, with recorded runtimes."));
add(B("Two budgets are always reported: equal steps (machine-independent) and equal wall-clock time (includes the network’s inference cost)."));
add(B("Baselines receive the same number of restarts as the ensemble (best-of-N with N = H) and the same total time."));
add(B("Hyper-parameters of the agent are tuned on the validation set only; the test set is used once per final configuration."));
add(B("Training is repeated with 5 seeds; we report the mean and spread over seeds as well as the best seed, never the best seed alone."));

add(H2("6.6 Statistical analysis"));
add(P("Comparisons are paired per instance. For each pair of methods we report the win/tie/loss count and the median paired difference in k and in gap. Significance is tested with the Wilcoxon signed-rank test {wilcoxon} and the Holm correction {holm} for the multiple comparisons within one experiment; 95% confidence intervals for mean gaps are obtained by bootstrap resampling over instances. Performance profiles {dolan} summarise results across all instances and budgets. Ties are frequent because every operation costs 1; they are reported explicitly and excluded by the Wilcoxon test as usual."));

add(H2("6.7 Threats to validity"));
add(B("**Weak reference on dense graphs.** Gaps to best-known values underestimate the true gap. Mitigation: repaired lower bound; exact optima on the smaller dense graphs; planted ground truth."));
add(B("**Time measurements depend on hardware and implementation.** Mitigation: equal-step comparisons in addition to equal time; the same code base for learned and unguided players."));
add(B("**Over-fitting to generators.** Mitigation: unseen families and real PACE and biological graphs in the test sets."));
add(B("**Interpretation of GHCEVS and 2CCEDVS.** Both are reimplemented from papers without code; every choice is documented and reported in an appendix of the paper."));

// ================================================================ 7
add(H1("7. Target Journal and Feasibility"));
add(H2("7.1 Target journal"));
add(...TABLE("Target venues (all Q1).",
  ["Journal", "Why it fits"],
  [["**IEEE Transactions on Neural Networks and Learning Systems** (primary)", "Published the RL template of this project, Li et al. {li}, and learned improvement heuristics {wu}; deep RL for combinatorial optimization is within scope; readers will know the baselines."],
   ["Computers & Operations Research (Elsevier)", "Heuristics and learning for graph optimization with an OR audience; values careful comparisons with exact methods."],
   ["INFORMS Journal on Computing", "Computational and reproducibility focus; suits the equal-budget evaluation and released code."],
   ["Neural Networks (Elsevier)", "Alternative ML venue if the paper is more method-oriented."]],
  [3600, 5426]));
add(P("Special issues on learning for combinatorial optimization in these journals will also be considered. The manuscript will follow the IEEE two-column template from the start."));

add(H2("7.2 Feasibility"));
add(P(`Most of the engineering work is already done (${tabRef()}). Every listed component has automated tests, and each interpretation choice is recorded in the decision log.`));
add(...TABLE("Status of the components.",
  ["Component", "Status"],
  [["GHCEVS, best-of-N, iterated local search, 2CCEDVS", "implemented and tested"],
   ["Exact cluster-cover ILP, brute force, slot ILP", "implemented; 0 mismatches on 227 brute-force checks"],
   ["Generators (planted, ER, BA, WS, overlapping LFR) and PACE 2021 loader", "implemented; LFR patched for Linux"],
   ["Headroom experiments (Section 3)", "completed on 331 graphs"],
   ["RL environment, Version A (M0)", "implemented and tested; incremental costs equal recomputation"],
   ["Q-network, n-step dueling double DQN, training script", "implemented and tested; first training runs (M1, M2) completed"],
   ["Version B (agent also chooses the move type)", "implemented; under evaluation"],
   ["Lower bound on dense graphs", "pricing repaired; validation run pending"]],
  [5000, 4026]));
add(P("All experiments run on a workstation with an NVIDIA RTX A4500 GPU, as resumable background jobs with logged progress. Li et al. trained on graphs of 20–60 vertices {li}, which is comparable to our training sizes."));
add(...TABLE("Main risks and mitigation.",
  ["Risk", "Likelihood", "Mitigation"],
  [["RL does not beat unguided search (M2 fails)", "medium", "Go/no-go at M2; then revise features, reward or move to Version B; ECO-DQN-style exploration features; report a well-supported negative result if it persists."],
   ["Environment too slow for long training (every step recomputes all moves)", "medium", "Incremental move updates around the changed clusters; smaller training graphs; profiling script already exists."],
   ["No proven lower bound on dense graphs", "medium", "Repaired pricing; exact optima on smaller dense graphs; best-known values from long runs."],
   ["Novelty: a learned splitting method appears", "low", "Systematic literature search; the cross-problem design remains distinct."],
   ["Planarization plug-in not feasible", "medium", "It is optional; two problems (CEVS, 2-club) plus split-only suffice for the generality claim."]],
  [3100, 1100, 4826], { align: [null, C, null] }));

add(H2("7.3 Research plan"));
add(P("The work is organised in five work packages, carried out in order. Each ends with a deliverable, and the M2 checkpoint decides whether the RL approach continues unchanged or is revised first."));
add(...TABLE("Work packages and deliverables.",
  ["WP", "Content", "Deliverable"],
  [["WP1", "Systematic literature search; novelty check; update of the map", "logged search, final map"],
   ["WP2", "RL core: M1, M2 (go/no-go), M3, Version B if needed", "trained policies, M1–M3 reports"],
   ["WP3", "Plug-ins: 2-club, split-only, planarization (if feasible)", "plug-ins, E5 results"],
   ["WP4", "Final runs, ablations, statistics, release of code and data", "E2–E6 results, repository"],
   ["WP5", "Writing and submission to IEEE TNNLS", "manuscript"]],
  [700, 5000, 3326]));

// ================================================================ 8
add(H1("8. Conclusion"));
add(P("Vertex splitting is a general operation for introducing overlap into graphs, but all practical methods for it are designed by hand for a single problem, and the main published heuristic for CEVS is far from optimal. Our preliminary results show that a good search closes most of this gap on sparse graphs, whereas on dense graphs the choice of where to act still matters and exact methods fail. The proposed method addresses this point with an RL agent that chooses where a local search acts, on a problem-independent representation of overlapping clusters. The checkpoints, the equal-budget comparison with the same search without learning, and paired statistics ensure that any gain can be attributed to learning, and the plug-in design makes the result relevant to vertex splitting in general rather than to a single problem."));

// ---------------------------------------------------------------- appendix (built before refs so numbering covers it)
const appendix = [];
const addA = (...xs) => xs.forEach((x) => (Array.isArray(x) ? appendix.push(...x) : appendix.push(x)));
addA(H1p("Appendix A. Annotated literature list (40 papers by theme)"));
addA(P("Numbers refer to the reference list. ★ marks the core references of this project."));
const themesA = [
  ["Theme 1: Clustering by editing plus splitting", "Editing combined with splitting is the most-studied setting, but only hand-designed heuristics exist, and they were never compared with the optimum.",
    [["bendor", "origin of cluster editing"], ["shamir", "NP-hardness of cluster graph modification"], ["bansal", "correlation clustering"], ["fellows", "first overlap model"], ["bonchi", "overlapping correlation clustering, local search"], ["cevs", "★ defines CEVS and the split operation; FPT"], ["arrighi", "cluster editing with overlapping communities"], ["bentert", "7-approximation with permissive splitting"], ["bicluster", "bicluster editing with splitting"], ["ghcevs", "★ GHCEVS, main baseline"], ["twoclub", "★ 2CCEDVS, 2-club with splitting"], ["chagas", "hybrid heuristic, overlapping cluster editing"], ["uno", "data polishing, used by GHCEVS"]]],
  ["Theme 2: Pure vertex splitting across targets", "Splitting alone is used in clustering, graph drawing, circuits and community detection, yet every method is theory or designed for one target.",
    [["firbas24", "split-only clustering"], ["faria", "splitting number is NP-complete"], ["firbassorge", "★ splitting towards any hereditary class"], ["gaikwad", "inclusive and exclusive splitting into graph classes"], ["jana", "hardness for cographs, chordal graphs"], ["eades", "splitting in spring layouts"], ["nollenburg", "★ planarization by splitting"], ["gronemann", "splitting to outerplanarity"], ["ahmed22", "FPT for bipartite splitting"], ["ahmed23", "splitting in 2-layer drawings"], ["paik", "splitting in DAGs for circuit design"], ["epasto17", "ego-splitting, overlapping clusters at scale"], ["epasto19", "persona embeddings (Splitter)"]]],
  ["Theme 3: Exact methods, benchmarks and lower bounds", "Exact solvers, public benchmarks and lower bounds show how good a solution is, even when the optimum is unknown.",
    [["bocker", "exact cluster editing, evaluation"], ["blasius", "branch-and-bound for cluster editing"], ["pace", "PACE 2021 benchmark and solvers"], ["veldt", "practical lower bounds for correlation clustering"], ["lfr08", "LFR benchmark"], ["lfr09", "overlapping LFR benchmark"], ["amigo", "FBCubed clustering metric"], ["netrepo", "Network Repository"]]],
  ["Theme 4: Reinforcement learning for graph combinatorial optimization", "RL works for graph partitioning and improvement search, but has never been applied to vertex splitting.",
    [["dai", "structure2vec + DQN, construction"], ["kool", "attention models for routing"], ["eco", "★ ECO-DQN, learned improvement search"], ["bengio", "survey of ML for combinatorial optimization"], ["li", "★ RL for multicut, bilevel GNN, D3QN"], ["angelini", "why strong classical baselines are needed"]]],
];
for (const [t, msg, items] of themesA) {
  addA(H2(t));
  addA(P(`^^${msg}^^`));
  for (const [k, note] of items) addA(B(`[${num(k)}] ${REF[k].split("“")[0].replace(/,\s*$/, "")}: ${note}.`));
}

// ---------------------------------------------------------------- references
const refs = [H1p("References")];
order.forEach((k, i) => refs.push(new Paragraph({
  tabStops: [{ type: TabStopType.LEFT, position: 560 }], indent: { left: 560, hanging: 560 }, spacing: { after: 80 },
  children: [new TextRun({ text: `[${i + 1}]\t`, size: 19 }), new TextRun({ text: REF[k], size: 19 })],
})));
const unused = Object.keys(REF).filter((k) => !order.includes(k));
if (unused.length) console.error("UNUSED refs:", unused.join(", "));
fs.writeFileSync(path.join(__dirname, "refnums.json"), JSON.stringify(Object.fromEntries(order.map((k, i) => [k, i + 1]))));

// ---------------------------------------------------------------- document
const doc = new Document({
  creator: "Omar Kaddoura",
  title: "Learning Where to Split: RL-Guided Local Search for Vertex Splitting",
  features: { updateFields: !process.env.PREVIEW },
  styles: {
    default: { document: { run: { font: FONT, size: 22 }, paragraph: { spacing: { line: 276 } } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 32, bold: true, color: ACCENT, font: FONT }, paragraph: { spacing: { before: 120, after: 200 }, outlineLevel: 0, keepNext: true } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 26, bold: true, color: ACCENT, font: FONT }, paragraph: { spacing: { before: 280, after: 120 }, outlineLevel: 1, keepNext: true } },
      { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 22, bold: true, color: "2E2E2E", font: FONT }, paragraph: { spacing: { before: 200, after: 80 }, outlineLevel: 2, keepNext: true } },
    ],
  },
  numbering: { config: [
    { reference: "bul", levels: [
      { level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 500, hanging: 280 } } } },
      { level: 1, format: LevelFormat.BULLET, text: "–", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 1000, hanging: 280 } } } }] },
    { reference: "num", levels: [
      { level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 500, hanging: 320 } } } }] },
  ] },
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 } }, titlePage: true },
    headers: { default: new Header({ children: [new Paragraph({ alignment: AlignmentType.RIGHT,
      children: [new TextRun({ text: "Research Proposal: Learning Where to Split", size: 17, color: "8A8984" })] })] }) },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
      children: [new TextRun({ children: [PageNumber.CURRENT], size: 18, color: "52514E" })] })] }) },
    children: [...body, ...refs, ...appendix],
  }],
});
Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(OUT, buf); console.log("wrote", OUT, "refs:", order.length, "figs:", figNo, "tables:", tabNo); });
