import json, re, time, urllib.request, urllib.parse, difflib
nums = json.load(open("/Users/kadds/Documents/VSCode/Research/RL for vertex splitting/docs/proposal_src/refnums.json"))
# key: (title, year, arxiv-id or None)
Q = {
 "bendor": ("Clustering gene expression patterns", 1999, None),
 "shamir": ("Cluster graph modification problems", 2004, None),
 "bansal": ("Correlation clustering", 2004, None),
 "bocker": ("Exact algorithms for cluster editing: evaluation and experiments", 2011, None),
 "blasius": ("A branch-and-bound algorithm for cluster editing", 2022, None),
 "pace": ("The PACE 2021 parameterized algorithms and computational experiments challenge: cluster editing", 2021, None),
 "fellows": ("Graph-based data clustering with overlaps", 2011, None),
 "cevs": ("Cluster editing with vertex splitting", 2018, None),
 "ghcevs": ("A greedy heuristic for cluster editing with vertex splitting", 2021, None),
 "twoclub": ("Correlation clustering with overlap: a heuristic graph editing approach", 2024, "2412.02704"),
 "firbas24": ("The complexity of cluster vertex splitting and company", 2024, None),
 "nollenburg": ("Planarizing graphs and their drawings by vertex splitting", 2022, None),
 "bentert": ("Correlation clustering with vertex splitting", 2024, None),
 "epasto17": ("Ego-splitting framework: from non-overlapping to overlapping clusters", 2017, None),
 "epasto19": ("Is a single embedding enough? Learning node representations that capture multiple social contexts", 2019, None),
 "netrepo": ("The network data repository with interactive graph analytics and visualization", 2015, None),
 "gronemann": ("Splitting plane graphs to outerplanarity", 2023, "2301.09440"),
 "eades": ("Vertex splitting and tension-free layout", 1995, None),
 "ahmed22": ("An FPT algorithm for bipartite vertex splitting", 2022, None),
 "ahmed23": ("Splitting vertices in 2-layer graph drawings", 2023, "2301.10872"),
 "paik": ("Vertex splitting in DAGs and applications to partial scan designs and lossy circuits", 1998, None),
 "faria": ("Splitting number is NP-complete", 2001, None),
 "firbassorge": ("On the complexity of establishing hereditary graph properties via vertex splitting", 2024, "2401.16296"),
 "li": ("Deep graph reinforcement learning for solving multicut problem", 2025, None),
 "eco": ("Exploratory combinatorial optimization with reinforcement learning", 2020, None),
 "bonchi": ("Overlapping correlation clustering", 2013, None),
 "arrighi": ("Cluster editing with overlapping communities", 2023, None),
 "bicluster": ("Bicluster editing with overlaps: a vertex splitting approach", 2025, "2505.03959"),
 "uno": ("Micro-clustering by data polishing", 2017, None),
 "lfr09": ("Benchmarks for testing community detection algorithms on directed and weighted graphs with overlapping communities", 2009, None),
 "clusterone": ("Detecting overlapping protein complexes in protein-protein interaction networks", 2012, None),
 "mcl": ("An efficient algorithm for large-scale detection of protein families", 2002, None),
 "chagas": ("A hybrid heuristic for the overlapping cluster editing problem", 2019, None),
 "gaikwad": ("Inclusive and exclusive vertex splitting into specific graph classes: NP hardness and algorithms", 2025, "2510.26938"),
 "jana": ("Hardness of vertex splitting: cographs, chordal graphs, and beyond", 2026, "2607.13517"),
 "veldt": ("Correlation clustering via strong triadic closure labeling: fast approximation algorithms and practical lower bounds", 2021, "2111.10699"),
 "lfr08": ("Benchmark graphs for testing community detection algorithms", 2008, None),
 "amigo": ("A comparison of extrinsic clustering evaluation metrics based on formal constraints", 2009, None),
 "bengio": ("Machine learning for combinatorial optimization: a methodological tour d'horizon", 2021, None),
 "cappart": ("Combinatorial optimization and reasoning with graph neural networks", 2023, "2102.09544"),
 "dai": ("Learning combinatorial optimization algorithms over graphs", 2017, "1704.01665"),
 "mnih": ("Human-level control through deep reinforcement learning", 2015, None),
 "kool": ("Attention, learn to solve routing problems!", 2019, "1803.08475"),
 "chen": ("Learning to perform local rewriting for combinatorial optimization", 2019, "1810.00337"),
 "wu": ("Learning improvement heuristics for solving routing problems", 2022, None),
 "ecord": ("Learning to solve combinatorial graph partitioning problems via efficient exploration", 2022, "2205.14105"),
 "ddqn": ("Deep reinforcement learning with double Q-learning", 2016, None),
 "dueling": ("Dueling network architectures for deep reinforcement learning", 2016, "1511.06581"),
 "angelini": ("Modern graph neural networks do worse than classical greedy algorithms in solving combinatorial optimization problems like maximum independent set", 2023, None),
 "bother": ("What's wrong with deep learning in tree search for combinatorial optimization", 2022, "2201.10494"),
}
def norm(t): return re.sub(r"[^a-z0-9 ]", "", re.sub(r"<[^>]+>", "", t.lower())).strip()
def sim(a, b): return difflib.SequenceMatcher(None, norm(a), norm(b)).ratio()
def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "lit-review-doi-check/1.0 (mailto:omaryassir@gmail.com)"})
    return json.load(urllib.request.urlopen(req, timeout=30))
out = {}
for k, (title, year, ax) in Q.items():
    assert nums[k] <= 50, k
    res = {"num": nums[k], "title": title, "year": year, "crossref": [], "arxiv": None}
    try:
        q = urllib.parse.quote(title)
        items = get(f"https://api.crossref.org/works?query.bibliographic={q}&rows=8&select=DOI,title,container-title,issued,type,author,volume,issue,page,publisher,event,short-container-title")["message"]["items"]
        for it in items:
            t = (it.get("title") or [""])[0]
            y = (it.get("issued", {}).get("date-parts") or [[None]])[0][0]
            s = sim(title, t)
            if s >= 0.85:
                res["crossref"].append({"doi": it["DOI"], "title": t, "year": y, "sim": round(s, 3), "type": it.get("type"),
                    "container": (it.get("container-title") or [""])[0], "short": (it.get("short-container-title") or [""])[0],
                    "volume": it.get("volume"), "issue": it.get("issue"), "page": it.get("page"), "publisher": it.get("publisher"),
                    "authors": [(a.get("family"), a.get("given")) for a in it.get("author", [])]})
    except Exception as e:
        res["error"] = str(e)
    if ax:
        try:
            d = get(f"https://api.datacite.org/dois/10.48550/arXiv.{ax}")["data"]["attributes"]
            t = d["titles"][0]["title"]
            res["arxiv"] = {"doi": f"10.48550/arXiv.{ax}", "title": t, "sim": round(sim(title, t), 3), "year": d.get("publicationYear"),
                            "authors": [(c.get("familyName"), c.get("givenName")) for c in d.get("creators", [])]}
        except Exception as e:
            res["arxiv"] = {"error": str(e)}
    out[k] = res
    time.sleep(0.3)
json.dump(out, open("lookup.json", "w"), indent=1, ensure_ascii=False)
for k, r in sorted(out.items(), key=lambda x: x[1]["num"]):
    cr = "; ".join(f'{c["doi"]} ({c["year"]},{c["type"]},{c["sim"]})' for c in r["crossref"][:3])
    ax = r["arxiv"]["doi"] + f' ({r["arxiv"].get("sim")})' if r["arxiv"] and "doi" in r["arxiv"] else (r["arxiv"] or "")
    print(f'[{r["num"]}] {k}: CR: {cr or "-"} | AX: {ax}')
