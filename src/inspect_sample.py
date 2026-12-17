import pandas as pd

df = pd.read_csv("data/sample.csv", encoding="utf-8")
df["n_words"] = df["speech"].fillna("").str.split().str.len()

print("=== ΚΑΤΑΝΟΜΗ ΜΗΚΟΥΣ (λέξεις) ===")
print(df["n_words"].describe(percentiles=[0.25, 0.5, 0.75, 0.9, 0.99]))

print("\n=== 10 ΜΙΚΡΕΣ ΟΜΙΛΙΕΣ (<20 λέξεις) ===")
for s in df[df["n_words"] < 20]["speech"].sample(10, random_state=1):
    print("-", s)

print("\n=== 5 ΟΜΙΛΙΕΣ ΧΩΡΙΣ ΟΝΟΜΑ ΒΟΥΛΕΥΤΗ ===")
no_name = df[df["member_name"].isna()]
for _, r in no_name.sample(5, random_state=1).iterrows():
    print("-", r["sitting_date"], "|", str(r["speech"])[:200])

print("\n=== ΒΟΥΛΕΥΤΕΣ ΜΕ ΚΟΜΜΑ 'βουλη' ===")
print(df[df["political_party"] == "βουλη"]["member_name"].value_counts().head(5))