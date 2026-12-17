import time

from search_engine import SearchEngine

t0 = time.time()
engine = SearchEngine()
print(f"Φόρτωση ευρετηρίου: {time.time() - t0:.1f} sec\n")


def show(query, **filters):
    t = time.time()
    out = engine.search(query, top_k=5, **filters)
    ms = (time.time() - t) * 1000
    print("=" * 70)
    print(f"ΕΡΩΤΗΜΑ: {query!r}  ΦΙΛΤΡΑ: {filters}")
    print(f"Όροι μετά τον καθαρισμό: {out['terms']} | άγνωστοι: {out['unknown']}")
    print(f"Ομιλίες που ταιριάζουν: {out['total']:,} | χρόνος: {ms:.0f} ms")
    for r in out["results"]:
        print(f"\n  [{r['score']:.2f}] {r['member']} | {r['party']} | {r['date']} | {r['n_words']} λέξεις")
        print(f"      {r['snippet'][:200]}...")


# Αυτόματες δοκιμές
show("παιδεία")
show("μνημόνιο", year_from=2010, year_to=2015)
show("προσφυγικό", party="συνασπισμος ριζοσπαστικης αριστερας", only_long=True)

# Διαδραστική αναζήτηση: γράψε δικά σου ερωτήματα
print("\n" + "#" * 70)
while True:
    q = input("\nΕρώτημα (Enter χωρίς κείμενο για έξοδο): ").strip()
    if not q:
        break
    show(q, only_long=True)