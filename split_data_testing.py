import pandas as pd
pip install scikit-learn


# 1. Load dataset
df = pd.read_csv("data/diagnosed_cbc_data_v4.csv")

# 2. Split 80:20 dengan stratifikasi agar seimbang
train, test = train_test_split(
    df,
    test_size=0.2,
    stratify=df['Diagnosis'],
    random_state=42
)

# 3. Cek jumlah data
print("Jumlah data total :", len(df))
print("Jumlah data training:", len(train))
print("Jumlah data testing :", len(test))

# 4. Cek distribusi kelas di training & testing
print("\nDistribusi kelas di training:")
print(train['Diagnosis'].value_counts(normalize=True))

print("\nDistribusi kelas di testing:")
print(test['Diagnosis'].value_counts(normalize=True))

# 5. Simpan ke file CSV (opsional, untuk laporan skripsi)
train.to_csv("train_data.csv", index=False)
test.to_csv("test_data.csv", index=False)
