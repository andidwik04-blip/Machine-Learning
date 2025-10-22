import pandas as pd

df = pd.read_csv("kelulusan_mahasiswa.csv")
print(df.info())
print(df.head())

# --- Langkah 3: Data Cleaning ---

# 1. Cek missing value
print("\nCek Missing Value:")
print(df.isnull().sum())

# 2. Hapus duplikat
df = df.drop_duplicates()
print("\nSetelah hapus duplikat, jumlah data:", len(df))

# 3. Visualisasi outlier pakai boxplot
import seaborn as sns
import matplotlib.pyplot as plt

sns.boxplot(x=df['IPK'])
plt.title("Boxplot IPK")
plt.show()

# --- Langkah 4: Exploratory Data Analysis (EDA) ---
import seaborn as sns
import matplotlib.pyplot as plt

# 1. Statistik deskriptif
print("\nStatistik Deskriptif:")
print(df.describe())

# 2. Histogram distribusi IPK
sns.histplot(df['IPK'], bins=10, kde=True)
plt.title("Distribusi IPK Mahasiswa")
plt.xlabel("IPK")
plt.ylabel("Frekuensi")
plt.show()

# 3. Scatterplot IPK vs Waktu Belajar
sns.scatterplot(x='IPK', y='Waktu_Belajar_Jam', data=df, hue='Lulus')
plt.title("Hubungan IPK vs Waktu Belajar (warna = status kelulusan)")
plt.show()

# 4. Heatmap korelasi
sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
plt.title("Korelasi antar variabel")
plt.show()

# --- Langkah 5: Pemodelan Machine Learning ---

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Pisahkan fitur (X) dan target (y)
X = df[["IPK", "Jumlah_Absensi", "Waktu_Belajar_Jam"]]
y = df["Lulus"]

# Bagi data menjadi data latih dan data uji
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Inisialisasi model
model = LogisticRegression()

# Latih model
model.fit(X_train, y_train)

# Prediksi data uji
y_pred = model.predict(X_test)

# Evaluasi model
print("\nAkurasi Model:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nLaporan Klasifikasi:\n", classification_report(y_test, y_pred))

# --- Langkah 6: Prediksi Data Baru ---

print("\n=== Prediksi Data Baru ===")
ipk = float(input("Masukkan IPK: "))
absen = int(input("Masukkan jumlah absensi: "))
belajar = int(input("Masukkan waktu belajar per minggu (jam): "))

prediksi = model.predict([[ipk, absen, belajar]])

if prediksi[0] == 1:
    print("✅ Prediksi: Mahasiswa LULUS")
else:
    print("❌ Prediksi: Mahasiswa TIDAK LULUS")

# --- Langkah 5b: Training dan Evaluasi Model ---

# Pisahkan data latih dan data uji
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# Inisialisasi model Logistic Regression
from sklearn.linear_model import LogisticRegression
model = LogisticRegression(max_iter=1000, random_state=42)

# Latih model
model.fit(X_train, y_train)

# Prediksi data uji
y_pred = model.predict(X_test)

# Evaluasi hasil
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

print("\n=== HASIL EVALUASI MODEL ===")
print("Akurasi:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nLaporan Klasifikasi:\n", classification_report(y_test, y_pred))

# === PERTEMUAN 6: PERBANDINGAN MODEL MACHINE LEARNING ===
print("\n=== PERTEMUAN 6: PERBANDINGAN MODEL MACHINE LEARNING ===")

from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt

# Inisialisasi model
models = {
    "Logistic Regression": model,  # dari pertemuan 5
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
    "Decision Tree": DecisionTreeClassifier(random_state=42)
}

# Simpan hasil evaluasi
hasil = {}

# Loop evaluasi tiap model
for nama, m in models.items():
    m.fit(X_train, y_train)
    y_pred_model = m.predict(X_test)

    acc = accuracy_score(y_test, y_pred_model)
    f1 = f1_score(y_test, y_pred_model, average='macro')

    hasil[nama] = {"Akurasi": acc, "F1-Score": f1}

    print(f"\n=== {nama} ===")
    print(f"Akurasi: {acc:.3f}")
    print(f"F1-Score: {f1:.3f}")
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_model))
    print("Laporan Klasifikasi:\n", classification_report(y_test, y_pred_model, digits=3))

    # Visualisasi Confusion Matrix
    plt.figure(figsize=(4,3))
    sns.heatmap(confusion_matrix(y_test, y_pred_model), annot=True, fmt='d', cmap='Blues')
    plt.title(f"Confusion Matrix - {nama}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.show()

# --- Visualisasi Perbandingan Akurasi dan F1-Score ---
import pandas as pd

df_hasil = pd.DataFrame(hasil).T
print("\n=== HASIL PERBANDINGAN MODEL ===")
print(df_hasil)

# Visualisasi Akurasi
plt.figure(figsize=(8,5))
plt.bar(df_hasil.index, df_hasil["Akurasi"], color='skyblue')
plt.title("Perbandingan Akurasi Model")
plt.ylabel("Akurasi")
plt.xticks(rotation=15)
plt.tight_layout()
plt.show()

# Visualisasi F1-Score
plt.figure(figsize=(8,5))
plt.bar(df_hasil.index, df_hasil["F1-Score"], color='orange')
plt.title("Perbandingan F1-Score Model")
plt.ylabel("F1-Score")
plt.xticks(rotation=15)
plt.tight_layout()
plt.show()

# Simpan hasil ke file CSV
df_hasil.to_csv("hasil_perbandingan_model.csv", index=True)
print("\nHasil disimpan ke file: hasil_perbandingan_model.csv")

# === PERTEMUAN 7: ARTIFICIAL NEURAL NETWORK (ANN / MLP) ===
print("\n=== PERTEMUAN 7: ARTIFICIAL NEURAL NETWORK (MLP) ===")

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import time
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score, roc_curve
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# --- Langkah 1: Siapkan data ---
df = pd.read_csv("processed_kelulusan.csv")
X = df.drop("Lulus", axis=1)
y = df["Lulus"]

sc = StandardScaler()
Xs = sc.fit_transform(X)

X_train, X_temp, y_train, y_temp = train_test_split(Xs, y, test_size=0.3, stratify=y, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42)
print("Shapes:", X_train.shape, X_val.shape, X_test.shape)

# --- Langkah 2: Bangun Model ANN (pakai Adam dulu) ---
def build_mlp(optimizer="adam", dropout_rate=0.3):
    model = keras.Sequential([
        layers.Input(shape=(X_train.shape[1],)),
        layers.Dense(32, activation="relu"),
        layers.Dropout(dropout_rate),
        layers.Dense(16, activation="relu"),
        layers.Dense(1, activation="sigmoid")
    ])
    model.compile(optimizer=optimizer,
                  loss="binary_crossentropy",
                  metrics=["accuracy", keras.metrics.AUC(name="AUC")])
    return model

# --- Langkah 3: Training dengan EarlyStopping ---
es = keras.callbacks.EarlyStopping(
    monitor="val_loss", patience=10, restore_best_weights=True
)

model = build_mlp(optimizer=keras.optimizers.Adam(learning_rate=1e-3), dropout_rate=0.3)
model.summary()

start_time = time.time()
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=100, batch_size=32,
    callbacks=[es], verbose=1
)
training_time = time.time() - start_time

# --- Langkah 4: Evaluasi di Test Set ---
loss, acc, auc = model.evaluate(X_test, y_test, verbose=0)
print(f"\nTest Accuracy: {acc:.4f}, AUC: {auc:.4f}, Training Time: {training_time:.2f} detik")

y_proba = model.predict(X_test).ravel()
y_pred = (y_proba >= 0.5).astype(int)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred, digits=3))

# --- Visualisasi Confusion Matrix ---
plt.figure(figsize=(4,3))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix (MLP - Adam)")
plt.xlabel("Predicted"); plt.ylabel("Actual")
plt.tight_layout(); plt.show()

# --- ROC Curve ---
fpr, tpr, _ = roc_curve(y_test, y_proba)
plt.figure()
plt.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
plt.title("ROC Curve (MLP - Adam)")
plt.legend()
plt.tight_layout(); plt.show()

# --- Langkah 5: Visualisasi Learning Curve ---
plt.figure()
plt.plot(history.history["loss"], label="Train Loss")
plt.plot(history.history["val_loss"], label="Val Loss")
plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.legend()
plt.title("Learning Curve (MLP - Adam)")
plt.tight_layout(); plt.show()

# --- Langkah 6: Bandingkan Optimizer (SGD + Momentum) ---
print("\n=== Membandingkan Optimizer Adam vs SGD+Momentum ===")
model_sgd = build_mlp(optimizer=keras.optimizers.SGD(learning_rate=0.01, momentum=0.9), dropout_rate=0.3)

start_time_sgd = time.time()
history_sgd = model_sgd.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=100, batch_size=32,
    callbacks=[es], verbose=1
)
training_time_sgd = time.time() - start_time_sgd

loss_sgd, acc_sgd, auc_sgd = model_sgd.evaluate(X_test, y_test, verbose=0)
print(f"\nSGD Test Accuracy: {acc_sgd:.4f}, AUC: {auc_sgd:.4f}, Training Time: {training_time_sgd:.2f} detik")

# --- Perbandingan hasil ---
hasil_opt = pd.DataFrame({
    "Optimizer": ["Adam", "SGD+Momentum"],
    "Accuracy": [acc, acc_sgd],
    "AUC": [auc, auc_sgd],
    "Training Time (s)": [training_time, training_time_sgd]
})
print("\nHasil Perbandingan Optimizer:\n", hasil_opt)
hasil_opt.to_csv("hasil_optimizer_comparison.csv", index=False)