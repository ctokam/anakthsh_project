"""
clusters_views.py
Σελίδες Flask:
  /clusters        όλες οι θεματικές ομάδες (όνομα, λέξεις, κόμματα, χρονική εξέλιξη)
  /cluster/<id>    20 τυχαίες ουσιαστικές ομιλίες της ομάδας
"""
import numpy as np
import pandas as pd
from flask import abort, render_template

from cluster_names import NAMES
from search_engine import get_speech

DIR = "data/lsi"
W, H = 120, 28           # διαστάσεις του μικρού γραφήματος


def name_of(c, terms):
    """Το όνομα της ομάδας, ή οι 4 πρώτες λέξεις αν δεν έχει δοθεί όνομα."""
    return NAMES.get(c) or " · ".join(terms[:4])


def register_clusters(app, engine):
    info = pd.read_csv(f"{DIR}/clusters.csv", encoding="utf-8-sig")
    share = pd.read_csv(f"{DIR}/cluster_year_share.csv", index_col=0)
    labels = np.load(f"{DIR}/cluster_labels.npy")
    content = np.load(f"{DIR}/is_content.npy")
    meta = engine.meta
    years = list(share.index)

    def sparkline(c):
        col = share[str(c)]
        vmax = float(col.max()) or 1.0
        pts = []
        for y, v in col.items():
            x = (y - years[0]) / max(years[-1] - years[0], 1) * W
            pts.append(f"{x:.1f},{H - 2 - (H - 4) * v / vmax:.1f}")
        return " ".join(pts), int(col.idxmax())

    @app.route("/clusters")
    def clusters():
        rows = []
        for _, r in info.sort_values("n_content", ascending=False).iterrows():
            c = int(r["cluster"])
            terms = r["terms"].split()
            points, peak = sparkline(c)
            rows.append({"id": c, "name": name_of(c, terms), "terms": terms,
                         "n_content": int(r["n_content"]), "n_all": int(r["n_all"]),
                         "parties": r["top_parties"], "median_year": int(r["median_year"]),
                         "points": points, "peak": peak})
        return render_template("clusters.html", rows=rows, year_from=years[0], year_to=years[-1],
                               w=W, h=H, n_unassigned=int((labels == -1).sum()))

    @app.route("/cluster/<int:c>")
    def cluster(c):
        row = info[info["cluster"] == c]
        if row.empty:
            abort(404)
        terms = row.iloc[0]["terms"]
        idx = np.nonzero((labels == c) & content)[0]
        rng = np.random.default_rng(c)
        pick = rng.choice(idx, size=min(20, len(idx)), replace=False)
        speeches = []
        for i in pick:
            r = meta.iloc[int(i)]
            text = " ".join(get_speech(int(i)).split())
            speeches.append({"id": int(i), "member": str(r["member_name"]).title(),
                             "party": r["political_party"], "date": r["date"],
                             "snippet": text[:350]})
        return render_template("cluster.html", c=c, name=name_of(c, terms.split()),
                               terms=terms, n=int(row.iloc[0]["n_content"]), speeches=speeches)