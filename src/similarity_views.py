"""
similarity_views.py
Σελίδα Flask /similarity:
  - top-k ζεύγη βουλευτών με την υψηλότερη ομοιότητα (προαιρετικά μόνο μεταξύ διαφορετικών κομμάτων)
  - οι πιο κοντινοί βουλευτές σε έναν βουλευτή της επιλογής σου (το ίδιο φίλτρο κομμάτων ισχύει)
"""
import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
from flask import render_template, request

from text_utils import strip_accents

DIR = "data/members"


def register_similarity(app):
    X = sp.load_npz(f"{DIR}/member_tfidf.npz").tocsr()
    terms = joblib.load(f"{DIR}/terms.pkl")
    info = pd.read_csv(f"{DIR}/member_info.csv", encoding="utf-8-sig")
    n = X.shape[0]
    names = info["member"].astype(str).tolist()
    parties = info["party"].astype(str).tolist()
    norm = [strip_accents(m.lower()) for m in names]

    S = (X @ X.T).toarray().astype(np.float32)
    np.fill_diagonal(S, -1.0)
    iu = np.triu_indices(n, k=1)
    order = np.argsort(-S[iu])               # όλα τα ζεύγη, από το πιο όμοιο στο λιγότερο

    def shared(i, j, count=6):
        p = X[i].multiply(X[j]).tocoo()
        best = np.argsort(-p.data)[:count]
        return ", ".join(terms[p.col[best]])

    def person(i):
        row = info.iloc[i]
        return {"name": names[i].title(), "key": names[i], "party": parties[i],
                "years": f"{int(row['first_year'])}-{int(row['last_year'])}",
                "tokens": int(row["n_tokens"])}

    @app.route("/similarity")
    def similarity():
        args = request.args
        k_text = args.get("k", "20").strip()
        k = min(max(int(k_text), 1), 200) if k_text.isdigit() else 20
        cross = args.get("cross") == "1"
        q = args.get("member", "").strip()

        # --- top-k ζεύγη
        pairs = []
        for idx in order:
            i, j = int(iu[0][idx]), int(iu[1][idx])
            if cross and parties[i] == parties[j]:
                continue
            pairs.append({"a": person(i), "b": person(j),
                          "sim": float(S[i, j]), "shared": shared(i, j)})
            if len(pairs) >= k:
                break

        # --- γείτονες ενός βουλευτή
        target, neighbors, choices = None, [], []
        if q:
            needle = strip_accents(q.lower())
            matches = [i for i, m in enumerate(norm) if needle in m]
            exact = [i for i in matches if norm[i] == needle]
            if len(exact) == 1:
                matches = exact
            if len(matches) == 1:
                t = matches[0]
                target = person(t)
                for j in np.argsort(-S[t]):
                    j = int(j)
                    if cross and parties[j] == parties[t]:
                        continue                 # μόνο βουλευτές από άλλα κόμματα
                    neighbors.append({"p": person(j), "sim": float(S[t, j]),
                                      "shared": shared(t, j)})
                    if len(neighbors) >= 15:
                        break
            elif len(matches) > 1:
                matches.sort(key=lambda i: -int(info.iloc[i]["n_tokens"]))
                choices = [person(i) for i in matches[:20]]

        return render_template("similarity.html", k=k, cross=cross, q=q, pairs=pairs,
                               target=target, neighbors=neighbors, choices=choices,
                               n_members=n)