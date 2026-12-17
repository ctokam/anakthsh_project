"""
keyword_stopwords.py
Λέξεις που ΔΕΝ θέλουμε να εμφανίζονται ως λέξεις-κλειδιά:
  1. διαδικαστικές/προφορικές λέξεις, ξενόγλωσσα αποσπάσματα, σφάλματα λημματοποίησης
  2. ονόματα βουλευτών (οι βουλευτές προσφωνούν ο ένας τον άλλον με το όνομά του)
Εφαρμόζεται μόνο στα keywords, όχι στο ευρετήριο αναζήτησης.
"""
import pandas as pd

from text_utils import strip_accents

_WORDS = """
the pdf http https www com
οποιος ακολουθος ζητει αναφορα καταθετω σελιδα κλπ δις ατα
βουλευτινα σχετικως αγαπητος εχουμε καμμια κεινος κεινους δεσποινις
λεω ξερω ερχομαι νομιζω υπαρχω θεμα γνωμη πηγαινω βλεπω
αριθμ εκατ αξιωματικος οσον ολα
"""


def _member_name_tokens():
    """Όλες οι λέξεις που εμφανίζονται σε ονόματα βουλευτών (κανονικοποιημένες)."""
    names = pd.read_parquet("data/index/meta.parquet",
                            columns=["member_name"])["member_name"].astype(str).unique()
    tokens = set()
    for name in names:
        if name == "unknown":
            continue
        for t in strip_accents(name.lower()).replace("-", " ").split():
            if len(t) >= 4:
                tokens.add(t)
    return tokens


KEYWORD_STOPWORDS = {strip_accents(w) for w in _WORDS.split()} | _member_name_tokens()