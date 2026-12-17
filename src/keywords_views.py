"""
keywords_views.py
Σελίδες Flask για τις λέξεις-κλειδιά:
  /keywords                       λέξεις-κλειδιά ανά κόμμα / έτος / βουλευτή / κόμμα+έτος
  /trends                         γράφημα συχνότητας λέξεων στον χρόνο
  /api/speech_keywords/<id>       λέξεις-κλειδιά μιας ομιλίας (TF-IDF)
"""
import json
import math
import re
from collections import Counter

import numpy as np
import pandas as pd
import scipy.sparse as sp
from flask import jsonify, render_template, request

from search_engine import get_speech
from text_utils import clean_text, strip_accents
from keyword_stopwords import KEYWORD_STOPWORDS

KW_DIR = "data/keywords"


def _load(name):
    df = pd.read_csv(f"{KW_DIR}/keywords_{name}.csv", encoding="utf-8-sig")
    df["group"] = df["group"].astype(str)
    return df


def _rows(df):
    """Από τον πίνακα (μία γραμμή ανά λέξη) σε λίστα: μία εγγραφή ανά ομάδα."""
    rows = []
    for group, part in df.groupby("group", sort=False):
        part = part.sort_values("rank")
        rows.append({
            "label": group,
            "n_speeches": int(part["n_speeches"].iloc[0]),
            "n_tokens": int(part["n_tokens"].iloc[0]),
            "words": list(zip(part["term"], part["count"])),
        })
    return rows


def register_keywords(app, engine):
    data = {k: _load(k) for k in ["party", "year", "member", "party_year"]}
    year_counts = sp.load_npz(f"{KW_DIR}/year_counts.npz").tocsr()
    with open(f"{KW_DIR}/year_labels.json") as fh:
        year_labels = json.load(fh)
    idf = np.load(f"{KW_DIR}/idf.npy")
    tokens_per_year = np.asarray(year_counts.sum(axis=1)).ravel()
    party_names = sorted({g.split("|")[0] for g in data["party_year"]["group"].unique()})

    @app.route("/keywords")
    def keywords():
        kind = request.args.get("kind", "party")
        if kind not in data:
            kind = "party"
        q = request.args.get("q", "").strip()
        party = request.args.get("party", "")
        df = data[kind]

        if kind == "party_year":
            if party not in party_names:
                party = party_names[0]
            df = df[df["group"].str.startswith(party + "|")].copy()
            df["group"] = df["group"].str.split("|").str[1]
        if kind == "member" and q:
            needle = strip_accents(q.lower())
            df = df[df["group"].map(lambda g: needle in strip_accents(g.lower()))]

        rows = _rows(df)
        if kind in ("year", "party_year"):
            rows.sort(key=lambda r: int(r["label"]))
        else:
            rows.sort(key=lambda r: -r["n_tokens"])
        if kind == "member":
            rows = rows[:100]
        return render_template("keywords.html", kind=kind, rows=rows, q=q,
                               party=party, parties=party_names)

    @app.route("/trends")
    def trends():
        q = request.args.get("q", "μνημόνιο, προσφυγικό, κρίση") if "q" not in request.args \
            else request.args.get("q", "")
        pieces = [p.strip() for p in re.split(r"[,;]", q) if p.strip()][:6]
        series, missing = [], []
        for p in pieces:
            tokens = clean_text(p).split()
            col = engine.vocab.get(tokens[0]) if tokens else None
            if col is None:
                missing.append(p)
                continue
            counts = year_counts[:, col].toarray().ravel()
            values = [round(float(c / t * 10000), 3) if t > 0 else None
                      for c, t in zip(counts, tokens_per_year)]
            series.append({"term": p, "values": values})
        return render_template("trends.html", q=q, years=year_labels,
                               series=series, missing=missing)

    @app.route("/api/speech_keywords/<int:speech_id>")
    def speech_keywords(speech_id):
        text = get_speech(speech_id)
        counts = Counter(t for t in clean_text(text).split() if t in engine.vocab and t not in KEYWORD_STOPWORDS)
        scored = sorted(
            ((1 + math.log(c)) * float(idf[engine.vocab[t]]), t, c)
            for t, c in counts.items()
        )[::-1][:10]
        return jsonify([{"term": t, "count": c} for _, t, c in scored])