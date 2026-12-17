"""
search_engine.py
Μηχανή αναζήτησης BM25 πάνω στις ομιλίες της Βουλής.
Χρησιμοποιείται από τη web εφαρμογή (app.py) και από το test_search.py.
"""
import sqlite3
from contextlib import closing

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp

from text_utils import clean_text, strip_accents

INDEX_DIR = "data/index"
DB_PATH = f"{INDEX_DIR}/speeches.db"


def get_speech(speech_id: int) -> str:
    """Επιστρέφει το αρχικό κείμενο μιας ομιλίας από το id της (από την SQLite)."""
    with closing(sqlite3.connect(DB_PATH)) as con:
        row = con.execute(
            "SELECT speech FROM speeches WHERE speech_id = ?", (int(speech_id),)
        ).fetchone()
    return row[0] if row else ""


class SearchEngine:
    def __init__(self):
        self.W = sp.load_npz(f"{INDEX_DIR}/bm25_csc.npz").tocsc()   # ομιλίες x λέξεις
        self.vocab = joblib.load(f"{INDEX_DIR}/vocab.pkl")            # λέξη -> στήλη
        self.meta = pd.read_parquet(f"{INDEX_DIR}/meta.parquet")
        self.n_docs = self.W.shape[0]

        # Πίνακες numpy για γρήγορα φίλτρα
        self.year = self.meta["year"].fillna(0).astype("int32").to_numpy()
        self.is_long = self.meta["is_long"].to_numpy()
        party = self.meta["political_party"].astype("category")
        member = self.meta["member_name"].astype("category")
        self.party_cats = list(party.cat.categories)
        self.member_cats = list(member.cat.categories)
        self.party_codes = party.cat.codes.to_numpy()
        self.member_codes = member.cat.codes.to_numpy()

    @staticmethod
    def _category_mask(categories, codes, text):
        """
        True για τις ομιλίες που ταιριάζουν με το όνομα (χωρίς τόνους/πεζά).
        Αν υπάρχει κατηγορία με ΑΚΡΙΒΩΣ αυτό το όνομα, ταιριάζει μόνο αυτή.
        Αλλιώς ταιριάζουν όσες το περιέχουν (π.χ. "τσιπρας").
        """
        needle = strip_accents(text.lower().strip())
        normalized = [strip_accents(str(c).lower()) for c in categories]
        matching = [i for i, c in enumerate(normalized) if c == needle]
        if not matching:
            matching = [i for i, c in enumerate(normalized) if needle in c]
        return np.isin(codes, matching)

    def search(self, query, top_k=10, page=1, year_from=None, year_to=None,
               party=None, member=None, only_long=False):
        """
        Επιστρέφει dict με:
          total   : πόσες ομιλίες ταιριάζουν
          terms   : οι όροι του ερωτήματος μετά τον καθαρισμό
          unknown : όροι που δεν υπάρχουν στο ευρετήριο
          results : τα αποτελέσματα της σελίδας (top_k ανά σελίδα)
        """
        terms = clean_text(query).split()
        known = sorted({self.vocab[t] for t in terms if t in self.vocab})
        unknown = [t for t in terms if t not in self.vocab]
        if not known:
            return {"total": 0, "terms": terms, "unknown": unknown, "results": []}

        # Βαθμολογία = άθροισμα των στηλών των όρων (αντεστραμμένο ευρετήριο)
        scores = np.asarray(self.W[:, known].sum(axis=1)).ravel()

        # Φίλτρα
        mask = np.ones(self.n_docs, dtype=bool)
        if year_from is not None:
            mask &= self.year >= year_from
        if year_to is not None:
            mask &= self.year <= year_to
        if party:
            mask &= self._category_mask(self.party_cats, self.party_codes, party)
        if member:
            mask &= self._category_mask(self.member_cats, self.member_codes, member)
        if only_long:
            mask &= self.is_long
        scores[~mask] = 0.0

        total = int((scores > 0).sum())
        want = max(1, min(top_k * page, self.n_docs))
        top = np.argpartition(-scores, want - 1)[:want]    # τα "want" καλύτερα, γρήγορα
        top = top[np.argsort(-scores[top])]                # ταξινόμηση
        top = [int(i) for i in top if scores[i] > 0]
        top = top[(page - 1) * top_k: page * top_k]        # μόνο η ζητούμενη σελίδα

        results = []
        for i in top:
            row = self.meta.iloc[i]
            text = get_speech(i)
            results.append({
                "speech_id": i,
                "score": float(scores[i]),
                "member": row["member_name"],
                "party": row["political_party"],
                "date": row["date"],
                "n_words": int(row["n_words"]),
                "text": text,
                "snippet": " ".join(text.split())[:300],
            })
        return {"total": total, "terms": terms, "unknown": unknown, "results": results}