Sistem Pendukung Klasifikasi Anemia
# 🏥 Sistem Klasifikasi Anemia Berbasis Logika Fuzzy Mamdani

## 📘 Deskripsi
Aplikasi ini merupakan sistem edukasi untuk **klasifikasi jenis dan tingkat keparahan anemia** menggunakan metode **Fuzzy Mamdani**.
Dibangun dengan framework **Streamlit** agar dapat dijalankan secara interaktif melalui browser.

---

## ⚙️ Fitur Utama
- Analisis input: Hemoglobin (Hb), MCV, dan MCHC
- Klasifikasi jenis anemia: Mikrositik Hipokromik, Mikrositik Normokromik, Normositik Normokromik, Makrositik
- Penentuan tingkat keparahan: Normal, Ringan, Sedang, Berat
- Visualisasi fungsi keanggotaan fuzzy
- Radar chart dan distribusi pola anemia
- Referensi medis dari WHO & literatur hematologi

---

## 🧩 Persyaratan Sistem
- Python **3.10 atau lebih baru**
- Browser modern (Chrome, Edge, Firefox)
- Paket library terinstal melalui `requirements.txt`

---

## 🛠️ Instalasi

1. **Ekstrak file ZIP proyek ini** ke folder pilihan Anda
2. **Buka Command Prompt / Terminal**, lalu masuk ke folder tersebut:
   ```bash
   cd anemia_fuzzy
   ```
3. **Buat virtual environment (disarankan)**
   ```bash
   python -m venv venv
   ```
4. **Aktifkan environment**
   - Windows:
     ```bash
     venv\Scripts\activate
     ```
   - macOS/Linux:
     ```bash
     source venv/bin/activate
     ```
5. **Instal semua dependensi**
   ```bash
   pip install -r requirements.txt
   ```

---

## 🚀 Menjalankan Aplikasi
Setelah instalasi selesai, jalankan:
```bash
streamlit run app.py
```
Aplikasi akan terbuka di browser di alamat:
```
http://localhost:8501
```

---

## 🧭 Navigasi Aplikasi
| Menu | Fungsi |
|------|---------|
| 🔬 **Input & Klasifikasi** | Memasukkan data pasien dan melihat hasil klasifikasi |
| 📊 **Visualisasi Fuzzy** | Menampilkan bentuk fungsi keanggotaan fuzzy |
| 📈 **Analisis Distribusi** | Melihat posisi pasien dalam grafik distribusi data simulasi |
| ℹ️ **Informasi Medis** | Menampilkan nilai normal, klasifikasi anemia, dan referensi medis |

---

## 🧰 Troubleshooting
| Masalah | Solusi |
|----------|--------|
| `streamlit` tidak dikenali | Pastikan environment sudah diaktifkan |
| Error modul tidak ditemukan | Jalankan `pip install -r requirements.txt` |
| Browser tidak terbuka otomatis | Ketik manual `http://localhost:8501` di browser |

---

## 📚 Lisensi & Catatan
Proyek ini bersifat **edukatif dan simulatif**, bukan untuk diagnosis medis resmi.
Selalu konsultasikan hasil analisis dengan tenaga medis profesional.

---

© 2025 — *Sistem Klasifikasi Anemia Berbasis Logika Fuzzy Mamdani*
