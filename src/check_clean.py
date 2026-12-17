import pandas as pd

df = pd.read_parquet("data/clean/part_000.parquet")
print("Στήλες:", df.columns.tolist())
print("Γραμμές στο πρώτο κομμάτι:", len(df))

long_speeches = df[df["is_long"]].head(3)
for _, r in long_speeches.iterrows():
    print("\nΒΟΥΛΕΥΤΗΣ:", r["member_name"], "| ΚΟΜΜΑ:", r["political_party"])
    print("ΑΡΧΙΚΟ :", r["speech"][:300])
    print("ΚΑΘΑΡΟ :", r["text_clean"][:300])
    print("-" * 60)