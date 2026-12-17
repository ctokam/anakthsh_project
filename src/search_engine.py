"""
search_engine.py
Μηχανή αναζήτησης BM25 πάνω στις ομιλίες της Βουλής.
Χρησιμοποιείται από τη web εφαρμογή (επόμενο βήμα) και από το test_search.py.
"""
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp

from text_utils import clean_text, strip_accents

INDEX_DIR = "data/index"
CLEAN_DIR = "data/clean"
CHUNK_ROWS = 50_000     # ίδιο με το CHUNK του preprocess.py (γραμμές ανά αρχείο parquet)


@lru_cache(maxsize=6)
def _load_speeches(part: int):
    """Διαβάζει τα αρχικά κείμενα ενός αρχείου. Θυμάται τα τελευταία 6 αρχεία."""
    path = f"{CLEAN_DIR}/part_{part:03d}.parquet"
    return pd.read_parquet(path, columns=["speech"])["speech"].tolist()


def get_speech(speech_id: int) -> str:
    """Επιστρέφει το αρχικό κείμενο μιας ομιλίας από το id της."""
    return _load_speeches(speech_id // CHUNK_ROWS)[speech_id % CHUNK_ROWS]


class SearchEngine:
    def __init__(self):
        self.W = sp.load_npz(f"{INDEX_DIR}/bm25_csc.npz").tocsc()   # ομιλίες x λέξεις
        self.vocab = joblib.load(f"{INDEX_DIR}/vocab.pkl")            # λέξη -> αριθμός στήλης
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
        """True για τις ομιλίες όπου το όνομα περιέχει το κείμενο (χωρίς τόνους/πεζά)."""
        needle = strip_accents(text.lower().strip())
        matching = [i for i, c in enumerate(categories)
                    if needle in strip_accents(str(c).lower())]
        return np.isin(codes, matching)

    def search(self, query, top_k=10, year_from=None, year_to=None,
               party=None, member=None, only_long=False):
        """
        Επιστρέφει dict με:
          total   : πόσες ομιλίες ταιριάζουν
          terms   : οι όροι του ερωτήματος μετά τον καθαρισμό
          unknown : όροι που δεν υπάρχουν στο ευρετήριο
          results : λίστα με τα top_k αποτελέσματα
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
        k = min(top_k, self.n_docs)
        top = np.argpartition(-scores, k - 1)[:k]       # τα k καλύτερα, γρήγορα
        top = top[np.argsort(-scores[top])]             # ταξινόμηση των k
        top = [int(i) for i in top if scores[i] > 0]

        results = []
        for i in top:
            row = self.meta.iloc[i]
            text = " ".join(get_speech(i).split())
            results.append({
                "speech_id": i,
                "score": float(scores[i]),
                "member": row["member_name"],
                "party": row["political_party"],
                "date": row["date"],
                "n_words": int(row["n_words"]),
                "snippet": text[:300],
            })
        return {"total": total, "terms": terms, "unknown": unknown, "results": results}