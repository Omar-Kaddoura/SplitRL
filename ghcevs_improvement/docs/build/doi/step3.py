import json, urllib.request, urllib.parse, time
def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "lit-review-doi-check/1.0 (mailto:omaryassir@gmail.com)"})
    return json.load(urllib.request.urlopen(req, timeout=30))
DOI = {
 "bendor":"10.1089/106652799318274","shamir":"10.1016/j.dam.2004.01.007","bansal":"10.1023/B:MACH.0000033116.57574.95",
 "bocker":"10.1007/s00453-009-9339-7","blasius":"10.4230/LIPIcs.SEA.2022.13","pace":"10.4230/LIPIcs.IPEC.2021.26",
 "fellows":"10.1016/j.disopt.2010.09.006","cevs":"10.1007/978-3-319-96151-4_1","ghcevs":"10.1109/AI4I51902.2021.00017",
 "twoclub":"10.48550/arXiv.2412.02704","firbas24":"10.1007/978-3-031-52113-3_16","nollenburg":"10.1007/978-3-031-22203-0_17",
 "bentert":"10.4230/LIPIcs.SWAT.2024.8","epasto17":"10.1145/3097983.3098054","epasto19":"10.1145/3308558.3313660",
 "netrepo":"10.1609/aaai.v29i1.9277","gronemann":"10.7155/jgaa.v28i3.2970","eades":"10.1007/BFb0021804",
 "ahmed22":"10.1007/978-3-031-22203-0_19","ahmed23":"10.1109/MCG.2023.3264244","paik":"10.1142/S0129054198000301",
 "faria":"10.1016/S0166-218X(00)00220-1","firbassorge":"10.4230/LIPIcs.ISAAC.2024.30","li":"10.1109/TNNLS.2024.3443413",
 "eco":"10.1609/aaai.v34i04.5723","bonchi":"10.1007/s10115-012-0522-9","arrighi":"10.4230/LIPIcs.IPEC.2023.2",
 "bicluster":"10.1007/978-3-031-98740-3_11","uno":"10.1109/BigData.2017.8258024","lfr09":"10.1103/PhysRevE.80.016118",
 "clusterone":"10.1038/nmeth.1938","mcl":"10.1093/nar/30.7.1575","chagas":"10.1016/j.asoc.2019.105482",
 "gaikwad":"10.48550/arXiv.2510.26938","jana":"10.48550/arXiv.2607.13517","veldt":"10.48550/arXiv.2111.10699",
 "lfr08":"10.1103/PhysRevE.78.046110","amigo":"10.1007/s10791-008-9066-8","bengio":"10.1016/j.ejor.2020.07.063",
 "cappart":"10.48550/arXiv.2102.09544","dai":"10.48550/arXiv.1704.01665","mnih":"10.1038/nature14236",
 "kool":"10.48550/arXiv.1803.08475","chen":"10.48550/arXiv.1810.00337","wu":"10.1109/TNNLS.2021.3068828",
 "ecord":"10.48550/arXiv.2205.14105","ddqn":"10.1609/aaai.v30i1.10295","dueling":"10.48550/arXiv.1511.06581",
 "angelini":"10.1038/s42256-022-00589-y","bother":"10.48550/arXiv.2201.10494"}
out = {}
for k, d in DOI.items():
    try:
        m = get(f"https://api.crossref.org/works/{urllib.parse.quote(d)}")["message"]
        out[k] = {"doi": d, "src": "crossref", "title": (m.get("title") or [""])[0], "container": m.get("container-title"),
                  "volume": m.get("volume"), "issue": m.get("issue"), "page": m.get("page"), "year": m["issued"]["date-parts"][0][0],
                  "authors": [(a.get("family"), a.get("given")) for a in m.get("author", [])], "type": m.get("type"),
                  "isbn": m.get("ISBN"), "publisher": m.get("publisher"), "article-number": m.get("article-number")}
    except Exception:
        try:
            a = get(f"https://api.datacite.org/dois/{urllib.parse.quote(d)}")["data"]["attributes"]
            out[k] = {"doi": d, "src": "datacite", "title": a["titles"][0]["title"], "year": a.get("publicationYear"),
                      "authors": [(c.get("familyName"), c.get("givenName")) for c in a.get("creators", [])],
                      "container": a.get("container"), "publisher": a.get("publisher"),
                      "related": [r for r in a.get("relatedIdentifiers", []) if r.get("relationType") in ("IsPartOf",)][:2]}
        except Exception as e:
            out[k] = {"doi": d, "error": str(e)}
    time.sleep(0.25)
json.dump(out, open("meta.json", "w"), indent=1, ensure_ascii=False)
for k, v in out.items():
    if "error" in v: print("ERROR", k, v); continue
    print(k, "|", v["src"], "|", v["year"], "|", len(v["authors"]), "authors |", str(v.get("container"))[:90], "|", v.get("volume"), v.get("issue"), v.get("page"))
