"""Format the 39 literature-map references in MDPI style from verified Crossref/DataCite metadata."""
import json, re
M = json.load(open("meta.json"))
FIX_AUTH = {  # metadata quirks
    "ahmed23": {("Battista", "Giuseppe Di"): ("Di Battista", "Giuseppe")},
}
def initials(given):
    parts = re.split(r"\s+", given.replace(".", ". ").strip())
    out = []
    for p in parts:
        p = p.strip(".")
        if not p: continue
        out.append("-".join(s[0].upper() + "." for s in p.split("-") if s))
    return "".join(out)
def authors(k):
    res = []
    for fam, giv in M[k]["authors"]:
        fam, giv = FIX_AUTH.get(k, {}).get((fam, giv), (fam, giv))
        if fam and fam.isupper(): fam = fam.title()
        if giv and giv.isupper(): giv = giv.title()
        res.append(f"{fam}, {initials(giv or '')}")
    return "; ".join(res)
def title(k):
    t = re.sub(r"\s+", " ", M[k]["title"]).strip()
    if t.isupper(): t = t.capitalize()
    # sentence case (MDPI uses sentence case for article titles); keep acronyms
    keep = {"CEVS","DAGs","FPT","NP","PACE","NP-complete","2-layer","DAG"}
    words = t.split(" ")
    out = [words[0]]
    for w in words[1:]:
        core = w.strip(":,?!")
        out.append(w if (core in keep or any(c.isupper() for c in core[1:]) or core.upper()==core and len(core)>1) else w.lower())
    t = " ".join(out)
    t = re.sub(r":\s+(\w)", lambda m: ": " + m.group(1), t)
    return t.rstrip(".")
def pages(p): return p.replace("-", "–") if p else None
doi = lambda k: f" https://doi.org/{M[k]['doi']}"

J = {  # key: (journal abbreviation, year, volume, pages)
 "bendor": ("J. Comput. Biol.", 1999, "6", "281–297"), "shamir": ("Discret. Appl. Math.", 2004, "144", "173–182"),
 "bansal": ("Mach. Learn.", 2004, "56", "89–113"), "bocker": ("Algorithmica", 2011, "60", "316–334"),
 "fellows": ("Discret. Optim.", 2011, "8", "2–17"), "gronemann": ("J. Graph Algorithms Appl.", 2024, "28", "31–48"),
 "ahmed23": ("IEEE Comput. Graph. Appl.", 2023, "43", "24–35"), "paik": ("Int. J. Found. Comput. Sci.", 1998, "9", "377–398"),
 "faria": ("Discret. Appl. Math.", 2001, "108", "65–83"), "li": ("IEEE Trans. Neural Netw. Learn. Syst.", 2025, "36", "12707–12720"),
 "eco": ("Proc. AAAI Conf. Artif. Intell.", 2020, "34", "3243–3250"), "bonchi": ("Knowl. Inf. Syst.", 2013, "35", "1–32"),
 "lfr09": ("Phys. Rev. E", 2009, "80", "016118"), "lfr08": ("Phys. Rev. E", 2008, "78", "046110"),
 "chagas": ("Appl. Soft Comput.", 2019, "81", "105482"), "amigo": ("Inf. Retr.", 2009, "12", "461–486"),
 "bengio": ("Eur. J. Oper. Res.", 2021, "290", "405–421"), "netrepo": ("Proc. AAAI Conf. Artif. Intell.", 2015, "29", None),
}
LIPICS = {  # key: (conference, year, volume, pages)
 "blasius": ("International Symposium on Experimental Algorithms (SEA 2022)", 2022, 233, "13:1–13:19"),
 "pace": ("International Symposium on Parameterized and Exact Computation (IPEC 2021)", 2021, 214, "26:1–26:18"),
 "arrighi": ("International Symposium on Parameterized and Exact Computation (IPEC 2023)", 2023, 285, "2:1–2:12"),
 "bentert": ("Scandinavian Symposium and Workshops on Algorithm Theory (SWAT 2024)", 2024, 294, "8:1–8:17"),
 "firbassorge": ("International Symposium on Algorithms and Computation (ISAAC 2024)", 2024, 322, "30:1–30:15"),
}
LNCS = {  # key: (book title, year, pages, publisher place)
 "cevs": ("Combinatorial Optimization (ISCO 2018)", 2018, "1–13", "Cham, Switzerland"),
 "firbas24": ("SOFSEM 2024: Theory and Practice of Computer Science", 2024, "226–239", "Cham, Switzerland"),
 "nollenburg": ("Graph Drawing and Network Visualization (GD 2022)", 2023, "232–246", "Cham, Switzerland"),
 "ahmed22": ("Graph Drawing and Network Visualization (GD 2022)", 2023, "261–268", "Cham, Switzerland"),
 "eades": ("Graph Drawing (GD 1995)", 1996, "202–211", "Berlin/Heidelberg, Germany"),
 "bicluster": ("Combinatorial Algorithms (IWOCA 2025)", 2025, "146–159", "Cham, Switzerland"),
}
PROC = {  # key: (proceedings, publisher, year, pages)
 "ghcevs": ("2021 4th International Conference on Artificial Intelligence for Industries (AI4I)", "IEEE: Piscataway, NJ, USA", 2021, "38–41"),
 "epasto17": ("23rd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD ’17)", "ACM: New York, NY, USA", 2017, "145–154"),
 "epasto19": ("World Wide Web Conference (WWW ’19)", "ACM: New York, NY, USA", 2019, "394–404"),
 "uno": ("2017 IEEE International Conference on Big Data (Big Data)", "IEEE: Piscataway, NJ, USA", 2017, "1012–1018"),
}
ML = {  # ML venues without a DOI: cite venue, add arXiv DOI
 "dai": ("Advances in Neural Information Processing Systems 30 (NeurIPS 2017)", 2017, "1704.01665"),
 "kool": ("International Conference on Learning Representations (ICLR 2019)", 2019, "1803.08475"),
}
ARX = {"twoclub": ("2412.02704", 2024), "gaikwad": ("2510.26938", 2025), "jana": ("2607.13517", 2026), "veldt": ("2111.10699", 2021)}

TITLE = {
 "faria": "Splitting number is NP-complete",
 "epasto17": "Ego-splitting framework: from non-overlapping to overlapping clusters",
 "epasto19": "Is a single embedding enough? Learning node representations that capture multiple social contexts",
 "blasius": "A branch-and-bound algorithm for cluster editing",
 "ahmed23": "Splitting vertices in 2-layer graph drawings",
 "paik": "Vertex splitting in DAGs and applications to partial scan designs and lossy circuits",
 "kool": "Attention, learn to solve routing problems!",
 "pace": "The PACE 2021 parameterized algorithms and computational experiments challenge: cluster editing",
}
AUTH = {
 "faria": "Faria, L.; de Figueiredo, C.M.H.; de Mendonça, C.F.X.",
 "eades": "Eades, P.; de Mendonça Neto, C.F.X.",
 "eco": "Barrett, T.D.; Clements, W.R.; Foerster, J.N.; Lvovsky, A.I.",
 "netrepo": "Rossi, R.A.; Ahmed, N.K.",
}
R = {}
for k in json.load(open("../refnums.json")):
    if k not in M: continue
    a, t = AUTH.get(k) or authors(k), TITLE.get(k) or title(k)
    sep = "" if t.endswith(("!", "?")) else "."
    if k in J:
        j, y, v, p = J[k]
        R[k] = f"{a} {t}{sep} ^^{j}^^ **{y}**, ^^{v}^^" + (f", {p}" if p else "") + "." + doi(k)
    elif k in LIPICS:
        c, y, v, p = LIPICS[k]
        R[k] = (f"{a} {t}{sep} In Proceedings of the {c}; Leibniz International Proceedings in Informatics (LIPIcs); "
                f"Schloss Dagstuhl–Leibniz-Zentrum für Informatik: Dagstuhl, Germany, {y}; Volume {v}, pp. {p}." + doi(k))
    elif k in LNCS:
        b, y, p, pl = LNCS[k]
        R[k] = f"{a} {t}{sep} In ^^{b}^^; Lecture Notes in Computer Science; Springer: {pl}, {y}; pp. {p}." + doi(k)
    elif k in PROC:
        c, pub, y, p = PROC[k]
        R[k] = f"{a} {t}{sep} In Proceedings of the {c}; {pub}, {y}; pp. {p}." + doi(k)
    elif k in ML:
        c, y, ax = ML[k]
        R[k] = f"{a} {t}{sep} In Proceedings of the {c}, {y}. arXiv:{ax}." + doi(k)
    elif k in ARX:
        ax, y = ARX[k]
        R[k] = f"{a} {t}{sep} ^^arXiv^^ **{y}**, arXiv:{ax}." + doi(k)
json.dump(R, open("refs_mdpi.json", "w"), indent=1, ensure_ascii=False)
MAP = ["bendor","shamir","bansal","fellows","cevs","arrighi","bentert","bicluster","ghcevs","twoclub","bonchi","chagas","uno",
       "faria","firbas24","firbassorge","gaikwad","jana","eades","nollenburg","gronemann","ahmed22","ahmed23","paik","epasto17","epasto19",
       "bocker","blasius","pace","lfr08","lfr09","netrepo","veldt","amigo","dai","kool","eco","li","bengio"]
assert len(MAP) == 39 and set(MAP) <= set(R), set(MAP) - set(R)
for k in MAP: print(R[k]); print()
