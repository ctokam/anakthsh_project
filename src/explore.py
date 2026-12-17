import pandas as pd
from collections import Counter

FILE = "data/Greek_Parliament_Proceedings_1989_2020.csv"

CHUNK = 100_000   # διαβάζουμε 100.000 γραμμές τη φορά για να μη γεμίσει η μνήμη

n_rows = 0
nulls = Counter()
parties = Counter()
members = Counter()
years = Counter()
n_short = 0        # ομιλίες με λιγότερες από 20 λέξεις
total_words = 0
samples = []

for i, chunk in enumerate(pd.read_csv(FILE, chunksize=CHUNK, encoding="utf-8")):
    if i == 0:
        print("ΣΤΗΛΕΣ:", chunk.columns.tolist())
        print(chunk.head(3).T)

    n_rows += len(chunk)
    nulls.update(chunk.isna().sum().to_dict())
    parties.update(chunk["political_party"].fillna("NA").value_counts().to_dict())
    members.update(chunk["member_name"].fillna("NA").value_counts().to_dict())

    dates = pd.to_datetime(chunk["sitting_date"], errors="coerce", dayfirst=True)
    years.update(dates.dt.year.value_counts().to_dict())

    words = chunk["speech"].fillna("").str.split().str.len()
    total_words += words.sum()
    n_short += (words < 20).sum()

    # κρατάμε τυχαίο 5% από κάθε κομμάτι, για να φτιάξουμε δείγμα
    samples.append(chunk.sample(frac=0.05, random_state=42))
    print(f"chunk {i} ok, γραμμές μέχρι τώρα: {n_rows}")

print("\nΣΥΝΟΛΟ ΟΜΙΛΙΩΝ:", n_rows)
print("ΚΕΝΑ ΑΝΑ ΣΤΗΛΗ:", dict(nulls))
print("ΜΕΣΟ ΜΗΚΟΣ (λέξεις):", total_words / n_rows)
print("ΟΜΙΛΙΕΣ <20 ΛΕΞΕΙΣ:", n_short)
print("ΜΟΝΑΔΙΚΟΙ ΒΟΥΛΕΥΤΕΣ:", len(members))
print("ΜΟΝΑΔΙΚΑ ΚΟΜΜΑΤΑ:", len(parties))
print("TOP 15 ΚΟΜΜΑΤΑ:", parties.most_common(15))
print("TOP 10 ΒΟΥΛΕΥΤΕΣ:", members.most_common(10))
print("ΟΜΙΛΙΕΣ ΑΝΑ ΕΤΟΣ:", sorted(years.items()))

pd.concat(samples).to_csv("data/sample.csv", index=False, encoding="utf-8")
print("Αποθηκεύτηκε το δείγμα στο data/sample.csv")