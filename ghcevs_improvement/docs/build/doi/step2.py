import json, urllib.request, urllib.parse
def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "lit-review-doi-check/1.0 (mailto:omaryassir@gmail.com)"})
    return json.load(urllib.request.urlopen(req, timeout=30))
print("== DataCite (LIPIcs) searches")
for k, t in [("pace","PACE 2021 Parameterized Algorithms and Computational Experiments Challenge: Cluster Editing"),
             ("blasius","A Branch-and-Bound Algorithm for Cluster Editing"),
             ("arrighi","Cluster Editing with Overlapping Communities"),
             ("bentert","Correlation Clustering with Vertex Splitting"),
             ("firbassorge","On the Complexity of Establishing Hereditary Graph Properties via Vertex Splitting"),
             ("nollenburg_jocg","Planarizing Graphs and their Drawings by Vertex Splitting")]:
    q = urllib.parse.quote(f'titles.title:"{t}"')
    try:
        d = get(f"https://api.datacite.org/dois?query={q}&page[size]=5")["data"]
        for it in d:
            a = it["attributes"]
            print(k, "|", it["id"], "|", a["titles"][0]["title"][:90], "|", a.get("publicationYear"), "|", a.get("publisher"))
    except Exception as e: print(k, "ERR", e)
print("== Crossref checks of known DOIs")
for k, doi in [("bendor","10.1089/106652799318274"),("bansal","10.1023/B:MACH.0000033116.57574.95"),
               ("epasto17","10.1145/3097983.3098054"),("mnih","10.1038/nature14236"),("ddqn","10.1609/aaai.v30i1.10295"),
               ("amigo_a","10.1007/s10791-008-9066-8"),("amigo_b","10.1007/s10791-009-9106-z"),
               ("angelini_a","10.1038/s42256-022-00589-y"),("angelini_b","10.1038/s42256-022-00590-5"),
               ("gron_j","10.7155/jgaa.v28i3.2970"),("gron_c","10.1007/978-3-031-27051-2_19"),
               ("bicl","10.1007/978-3-031-98740-3_11"),("fs_acm","10.1145/3831678"),("paik","10.1142/s0129054198000301"),
               ("bonchi","10.1007/s10115-012-0522-9"),("ahmed23","10.1109/mcg.2023.3264244")]:
    try:
        m = get(f"https://api.crossref.org/works/{urllib.parse.quote(doi)}")["message"]
        au = ", ".join(f'{a.get("family")}' for a in m.get("author", [])[:6])
        print(k, "|", doi, "|", (m.get("title") or [""])[0][:80], "|", (m.get("container-title") or [""])[0][:60], "|",
              m.get("volume"), m.get("issue"), m.get("page"), "|", m["issued"]["date-parts"][0], "|", au)
    except Exception as e: print(k, doi, "ERR", e)
