"""
topic_stats.py
Κοινές συναρτήσεις για τα στατιστικά θεμάτων ανά κόμμα και έτος (Βήμα 9).
"""
import json

import numpy as np

DIR = "data/topics"


def load_stats():
    """Φορτώνει τον πίνακα counts[έτος, κόμμα, θέμα] και τα metadata του."""
    counts = np.load(f"{DIR}/counts.npy")
    with open(f"{DIR}/meta.json", encoding="utf-8") as fh:
        meta = json.load(fh)
    return {"counts": counts, "years": np.array(meta["years"]),
            "parties": meta["parties"], "k": meta["k"]}


def lift_z(C):
    """
    C: πίνακας (κόμματα x θέματα) με πλήθος ομιλιών.
    Για κάθε κελί συγκρίνει το ποσοστό του κόμματος στο θέμα με το ποσοστό των ΥΠΟΛΟΙΠΩΝ κομμάτων.
    Επιστρέφει (lift, z, n_p) όπου n_p = ομιλίες κάθε κόμματος.
    """
    C = C.astype(np.float64)
    n_p = C.sum(axis=1, keepdims=True)              # ομιλίες κάθε κόμματος
    total = C.sum()
    topic_tot = C.sum(axis=0, keepdims=True)        # ομιλίες κάθε θέματος (όλα τα κόμματα)
    rest_n = total - n_p                            # ομιλίες των υπολοίπων κομμάτων
    rest_t = topic_tot - C                          # ομιλίες των υπολοίπων στο θέμα
    p0 = rest_t / np.maximum(rest_n, 1)
    ph = C / np.maximum(n_p, 1)
    lift = ph / np.maximum(p0, 1e-9)
    z = (ph - p0) / np.sqrt(np.maximum(p0 * (1 - p0), 1e-12) / np.maximum(n_p, 1))
    return lift, z, n_p.ravel()