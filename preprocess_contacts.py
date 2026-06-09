import pandas as pd

# Load the raw SocioPatterns file
df = pd.read_csv("High-School_data_2013.txt", sep=" ", header=None)

# Keep only timestamp + node i + node j
df = df.iloc[:, :3]
df.columns = ["t", "u", "v"]

# Sort by time for temporal ordering
df = df.sort_values("t").reset_index(drop=True)

# Save to CSV for easy reading later
df.to_csv("highschool_contacts.csv", index=False)

print("✅ Saved cleaned dataset as 'highschool_contacts.csv'")
print(df.head())
