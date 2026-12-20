"""
topics_views.py
Σελίδες Flask:
  /topics          πίνακας θεμάτων x κομμάτων (lift) με φίλτρο ετών
  /topics/trend    εξέλιξη ενός θέματος ανά έτος και κόμμα
"""
import math

import pandas as pd
from flask import render_template, request

from cluster_names import NAMES, NON_TOPIC
from topic_stats import lift_z, load_stats

MIN_CELL = 30            # ελάχιστες ομιλίες σε ένα κελί για να χρωματιστεί
Z_MIN = 3.0              # ελάχιστο |z| για χρωματισμό
MIN_PARTY_YEAR = 100     # ελάχιστες ομιλίες κόμματος σε ένα έτος για το γράφημα εξέλιξης
MIN_TREND_TOTAL = 3000   # ελάχιστες ομιλίες για να εμφανιστεί ένα κόμμα στο γράφημα εξέλιξης


def register_topics(app):
    stats = load_stats()
    counts, years = stats["counts"], stats["years"]
    parties, K = stats["parties"], stats["k"]

    info = pd.read_csv("data/lsi/clusters.csv", encoding="utf-8-sig")
    fallback = {int(r["cluster"]): " · ".join(str(r["terms"]).split()[:4]) for _, r in info.iterrows()}

    def topic_name(k):
        return NAMES.get(k) or fallback.get(k, f"Ομάδα {k}")

    def to_int(name, default):
        value = request.args.get(name, "").strip()
        return int(value) if value.isdigit() else default

    @app.route("/topics")
    def topics():
        y0 = to_int("year_from", int(years[0]))
        y1 = to_int("year_to", int(years[-1]))
        min_n = to_int("min_n", 300)
        show_all = request.args.get("all") == "1"

        mask = (years >= y0) & (years <= y1)
        C = counts[mask].sum(axis=0)                     # κόμματα x θέματα, μέσα στο εύρος ετών
        lift, z, n_p = lift_z(C)
        total = max(float(C.sum()), 1.0)

        shown = [i for i in range(len(parties)) if n_p[i] >= min_n]
        shown.sort(key=lambda i: -n_p[i])

        rows = []
        for k in range(K):
            if k in NON_TOPIC and not show_all:
                continue 
            cells = []
            for i in shown:
                n = int(C[i, k])
                share = n / max(float(n_p[i]), 1.0)
                style = ""
                if n >= MIN_CELL and abs(z[i, k]) >= Z_MIN:
                    alpha = min(abs(math.log2(max(lift[i, k], 1e-6))) / 2.0, 1.0) * 0.7
                    rgb = "209,36,47" if lift[i, k] > 1 else "11,92,173"
                    style = f"background: rgba({rgb},{alpha:.2f})"
                cells.append({
                    "text": f"{share * 100:.1f}%", "style": style,
                    "title": f"{parties[i]} · {topic_name(k)}: {n:,} ομιλίες · lift x{lift[i, k]:.2f} · z = {z[i, k]:.1f}",
                })
            rows.append({"id": k, "name": topic_name(k),
                         "share": round(float(C[:, k].sum()) / total * 100, 1), "cells": cells})
        rows.sort(key=lambda r: -r["share"])

        return render_template(
            "topics.html", rows=rows,
            parties=[{"name": parties[i], "n": int(n_p[i])} for i in shown],
            year_from=y0, year_to=y1, min_n=min_n, show_all=show_all,
            year_min=int(years[0]), year_max=int(years[-1]),
            n_total=int(total),
        )

    @app.route("/topics/trend")
    def topic_trend():
        k = min(max(to_int("topic", 15), 0), K - 1)
        totals = counts.sum(axis=(0, 2))
        order = [i for i in totals.argsort()[::-1] if totals[i] >= MIN_TREND_TOTAL][:6]

        series = []
        for i in order:
            values = []
            for yi in range(len(years)):
                n = int(counts[yi, i, :].sum())
                values.append(round(float(counts[yi, i, k]) / n * 100, 2) if n >= MIN_PARTY_YEAR else None)
            series.append({"term": parties[i], "values": values})

        return render_template(
            "topic_trend.html", topic=k, name=topic_name(k), series=series,
            years=[int(y) for y in years],
            topics=[(t, topic_name(t)) for t in range(K)],
            min_year_n=MIN_PARTY_YEAR,
        )