 Python kodu
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt

# 1. CSV dosyasını oku
df = pd.read_csv("countries of the world.csv")

# 2. Boşlukları temizle
df["Country"] = df["Country"].str.strip()

# 3. Kullanılacak ülkeler
selected_countries = ["Turkey", "Algeria", "Germany", "China", "United States", "Japan"]

df_selected = df[df["Country"].isin(selected_countries)] 

# 4. Kullanılacak sütunlar
columns = [
    "Country",
    "Population",
    "GDP ($ per capita)",
    "Agriculture",
    "Industry",
    "Service"
]

df_selected = df_selected[columns]

# 5. Virgüllü sayıları düzelt
numeric_columns = [
    "Population",
    "GDP ($ per capita)",
    "Agriculture",
    "Industry",
    "Service"
]

for col in numeric_columns:
    df_selected[col] = (
        df_selected[col]
        .astype(str)
        .str.replace(",", ".", regex=False)
    )
    df_selected[col] = pd.to_numeric(df_selected[col], errors="coerce")

# 6. Eksik verileri sil
df_selected = df_selected.dropna()

print("Seçilen veri tablosu:")
print(df_selected)

# 7. Matrix oluşturma
X = df_selected[numeric_columns]

# 8. Verileri standartlaştırma
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 9. PCA uygulama
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# PCA sonucu tablo
pca_df = pd.DataFrame(
    X_pca,
    columns=["PC1", "PC2"]
)

pca_df["Country"] = df_selected["Country"].values

print("\nPCA Sonuçları:")
print(pca_df)

# 10. Cosine Similarity hesaplama
similarity_matrix = cosine_similarity(X_scaled)

similarity_df = pd.DataFrame(
    similarity_matrix,
    index=df_selected["Country"],
    columns=df_selected["Country"]
)

print("\nÜlkeler Arası Benzerlik Matrisi:")
print(similarity_df)

# 11. PCA grafiği
plt.figure(figsize=(8, 6))
plt.scatter(pca_df["PC1"], pca_df["PC2"])

for i, country in enumerate(pca_df["Country"]):
    plt.text(pca_df["PC1"][i], pca_df["PC2"][i], country)

plt.title("PCA ile Ülkelerin Ekonomik Benzerlik Analizi")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.grid(True)
plt.show()

# 12. Benzerlik matrisini kaydet
similarity_df.to_csv("similarity_results.csv", encoding="utf-8")

print("\nBenzerlik sonuçları similarity_results.csv dosyasına kaydedildi.")
