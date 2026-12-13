import numpy as np
import pandas as pd

# ==============================================================================
# 1. PARAMETER ASUMSI & KONFIGURASI SIMULASI (TERPUSAT)
# ==============================================================================
SEED = 42
OUTPUT_CSV = "dataset_simulasi_drainase_malang.csv"

# Konfigurasi Waktu & Sampling
DT_DETIK = 5                    # Interval pengiriman data ESP32 (5 detik)
HORIZON_PREDIKSI_DETIK = 300    # Horizon prediksi 5 menit ke depan (300 detik)
DURASI_SKENARIO_MIN_MNT = 10    # Minimal 10 menit (agar cukup untuk horizon 5 menit)
DURASI_SKENARIO_MAX_MNT = 15    # Maksimal 15 menit per skenario
TOTAL_SKENARIO = 60             # Target >= 40 skenario untuk menghasilkan > 3.000 baris

# Rasio Pembagian Dataset (Per Skenario)
SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}

# Karakteristik Sensor Fisik
ADC_KERING = 4095               # Nilai YL-83 saat kering total
ADC_BASAH_MAKS = 400            # Nilai YL-83 saat hujan ekstrem
ADC_NOISE_STD = 45.0            # Standar deviasi noise pembacaan ADC
XKC_FLICKER_PROB = 0.035        # Probabilitas sensor XKC berkedip saat air bergolak (3.5%)
LABEL_NOISE_RATE = 0.025        # Probabilitas noise label kelas akhir (2.5%)

# Parameter Fisik Model Neraca Air Drainase (Satuan Tinggi Air Virtual: cm)
TINGGI_MAX_SALURAN_CM = 100.0   # Batas meluap drainase (100 cm)
AMBANG_XKC_CM = [25.0, 55.0, 80.0]  # Ketinggian pasang sensor XKC-1, XKC-2, XKC-3
KOEF_INFLOW = 0.032             # Konversi intensitas hujan (mm/jam) ke kenaikan air (cm/detik)
KOEF_OUTFLOW_DASAR = 0.14       # Laju pembuangan alami saluran lancar (cm/detik)

# Acuan Intensitas Hujan BMKG (mm/jam)
# Sumber: Badan Meteorologi, Klimatologi, dan Geofisika (BMKG) - Kriteria Intensitas Curah Hujan
KATEGORI_HUJAN_BMKG = {
    "tanpa_hujan": (0.0, 0.2),
    "gerimis": (0.5, 5.0),           # Hujan ringan (1 - 5 mm/jam)
    "hujan_sedang": (5.0, 10.0),     # Hujan sedang (5 - 10 mm/jam)
    "hujan_lebat": (10.0, 20.0),     # Hujan lebat (10 - 20 mm/jam)
    "sangat_lebat": (20.0, 45.0)     # Hujan sangat lebat (> 20 mm/jam)
}

# Data Acuan Curah Hujan Bulanan Kota Malang 2021-2025 (mm/bulan)
# Sumber: BPS Kota Malang / Stasiun Klimatologi BMKG Karangploso
# Catatan: Nilai 8888.00 menandakan data tidak terukur (alat rusak) -> diubah menjadi np.nan
DATA_BPS_RAW = {
    "Tahun": [2021, 2022, 2023, 2024, 2025],
    "Januari": [373.5, 216.1, 278.5, 294.1, 376.1],
    "Februari": [486.4, 352.5, 210.0, 303.1, 289.2],
    "Maret": [299.7, 348.7, 276.8, 234.3, 227.8],
    "April": [123.8, 354.6, 115.1, 184.6, 81.3],
    "Mei": [82.7, 74.6, 106.1, 18.9, 201.8],
    "Juni": [206.3, 308.2, 83.4, 16.5, 50.7],
    "Juli": [17.0, 20.3, 2.7, 0.0, 3.8],
    "Agustus": [36.9, 43.6, 0.5, 0.0, 112.5],
    "September": [107.0, 126.7, 8888.0, 67.2, 77.8],
    "Oktober": [132.8, 496.1, 3.4, 65.1, 356.7],
    "November": [367.1, 473.7, 296.8, 892.8, 476.9],
    "Desember": [214.6, 244.6, 314.6, 482.5, 251.9]
}


# ==============================================================================
# 2. PEMROSESAN & KALIBRASI DATA BPS / BMKG KARANGPLOSO
# ==============================================================================
def proses_data_bps():
    df_bps = pd.DataFrame(DATA_BPS_RAW).set_index("Tahun")
    
    # Deteksi dan ganti kode error 8888 menjadi NaN
    jumlah_kosong = (df_bps == 8888.0).sum().sum()
    df_bps_clean = df_bps.replace(8888.0, np.nan)
    
    # Imputasi nilai NaN menggunakan rata-rata bulan yang sama dari tahun lain
    df_bps_imputed = df_bps_clean.fillna(df_bps_clean.mean())
    
    # Hitung statistik bulanan (mean dan std) untuk kalibrasi bobot probabilitas musim
    statistik_bulanan = pd.DataFrame({
        "mean_mm": df_bps_imputed.mean(),
        "std_mm": df_bps_imputed.std()
    })
    
    # Normalisasi bobot pemilihan bulan agar bulan basah lebih sering disampel
    # Tambahkan baseline kecil (15 mm) agar bulan kemarau tetap memiliki peluang skenario kering/gerimis
    statistik_bulanan["bobot_sampling"] = (statistik_bulanan["mean_mm"] + 15.0) / (statistik_bulanan["mean_mm"] + 15.0).sum()
    
    print("=== LAPORAN PEMBERSIHAN DATA ACUAN BPS ===")
    print(f"Jumlah sel data hilang/rusak (kode 8888) yang diimputasi: {jumlah_kosong} sel (September 2023)")
    print(f"Nilai imputasi untuk September 2023: {df_bps_imputed.loc[2023, 'September']:.2f} mm\n")
    
    return statistik_bulanan


# ==============================================================================
# 3. GENERATOR SKENARIO & SIMULASI NERACA AIR DRAINASE
# ==============================================================================
def pilih_profil_skenario(rng, bulan, mean_hujan_bulan):
    """
    Menentukan tipe kejadian hujan berdasarkan karakteristik basah/kering bulan acuan.
    Bulan basah (> 200 mm/bulan) memiliki probabilitas jauh lebih tinggi mengalami hujan lebat/ekstrem.
    """
    if mean_hujan_bulan >= 250.0:      # Puncak musim hujan (Nov - Mar)
        opsi = ["gerimis", "hujan_sedang", "hujan_lebat", "hujan_singkat_deras", "hujan_lama", "tersumbat_lebat"]
        prob = [0.10, 0.20, 0.25, 0.15, 0.15, 0.15]
    elif mean_hujan_bulan >= 100.0:    # Musim peralihan / pancaroba (Apr, Jun, Sep, Okt)
        opsi = ["tanpa_hujan", "gerimis", "hujan_sedang", "hujan_lebat", "hujan_singkat_deras", "tersumbat_sedang"]
        prob = [0.15, 0.25, 0.25, 0.15, 0.10, 0.10]
    else:                              # Musim kemarau (Mei, Jul, Agu)
        opsi = ["tanpa_hujan", "gerimis", "hujan_sedang", "hujan_singkat_deras"]
        prob = [0.50, 0.30, 0.15, 0.05]
        
    return rng.choice(opsi, p=prob)


def simulasi_satu_skenario(rng, scenario_id, bulan, mean_hujan_bulan, split_label):
    tipe = pilih_profil_skenario(rng, bulan, mean_hujan_bulan)
    
    # Tentukan durasi total simulasi (10 sampai 15 menit)
    durasi_total_detik = rng.integers(DURASI_SKENARIO_MIN_MNT * 60, DURASI_SKENARIO_MAX_MNT * 60 + 1)
    durasi_total_detik = (durasi_total_detik // DT_DETIK) * DT_DETIK
    waktu_arr = np.arange(0, durasi_total_detik + DT_DETIK, DT_DETIK)
    n_steps = len(waktu_arr)
    
    # Inisialisasi profil intensitas hujan (mm/jam) & faktor sumbatan (0.0 = lancar, 0.85 = sangat tersumbat)
    intensitas_arr = np.zeros(n_steps)
    faktor_sumbatan = rng.uniform(0.0, 0.25)  # Sumbatan ringan alami
    h_air_cm = rng.uniform(2.0, 12.0)         # Ketinggian air dasar saluran
    
    if tipe == "tanpa_hujan":
        intensitas_arr[:] = rng.uniform(*KATEGORI_HUJAN_BMKG["tanpa_hujan"], size=n_steps)
        
    elif tipe == "gerimis":
        mulai = rng.integers(30, 120)
        selesai = rng.integers(int(durasi_total_detik * 0.6), durasi_total_detik)
        mask = (waktu_arr >= mulai) & (waktu_arr <= selesai)
        intensitas_arr[mask] = rng.uniform(*KATEGORI_HUJAN_BMKG["gerimis"], size=mask.sum())
        
    elif tipe == "hujan_sedang":
        mulai = rng.integers(20, 90)
        selesai = rng.integers(int(durasi_total_detik * 0.7), durasi_total_detik)
        mask = (waktu_arr >= mulai) & (waktu_arr <= selesai)
        intensitas_arr[mask] = rng.uniform(*KATEGORI_HUJAN_BMKG["hujan_sedang"], size=mask.sum())
        
    elif tipe == "hujan_lebat":
        mulai = rng.integers(15, 60)
        selesai = rng.integers(int(durasi_total_detik * 0.75), durasi_total_detik)
        mask = (waktu_arr >= mulai) & (waktu_arr <= selesai)
        intensitas_arr[mask] = rng.uniform(*KATEGORI_HUJAN_BMKG["hujan_lebat"], size=mask.sum())
        
    elif tipe == "hujan_singkat_deras":
        # Cloudburst singkat 3-6 menit dengan intensitas sangat lebat
        mulai = rng.integers(30, 120)
        durasi_deras = rng.integers(180, 360)
        mask = (waktu_arr >= mulai) & (waktu_arr <= mulai + durasi_deras)
        intensitas_arr[mask] = rng.uniform(*KATEGORI_HUJAN_BMKG["sangat_lebat"], size=mask.sum())
        
    elif tipe == "hujan_lama":
        # Hujan sedang hingga lebat sepanjang hampir seluruh durasi
        mulai = rng.integers(0, 30)
        mask = waktu_arr >= mulai
        intensitas_arr[mask] = rng.uniform(8.0, 22.0, size=mask.sum())
        
    elif tipe == "tersumbat_sedang":
        faktor_sumbatan = rng.uniform(0.55, 0.75)
        mulai = rng.integers(15, 60)
        mask = waktu_arr >= mulai
        intensitas_arr[mask] = rng.uniform(*KATEGORI_HUJAN_BMKG["hujan_sedang"], size=mask.sum())
        
    elif tipe == "tersumbat_lebat":
        faktor_sumbatan = rng.uniform(0.65, 0.88)
        mulai = rng.integers(10, 45)
        mask = waktu_arr >= mulai
        intensitas_arr[mask] = rng.uniform(*KATEGORI_HUJAN_BMKG["hujan_lebat"], size=mask.sum())

    # Simulasi Fisik Dinamika Tinggi Air (Neraca Air: dH/dt = Inflow - Outflow)
    h_history = np.zeros(n_steps)
    rain_adc_arr = np.zeros(n_steps, dtype=int)
    xkc1_arr = np.zeros(n_steps, dtype=int)
    xkc2_arr = np.zeros(n_steps, dtype=int)
    xkc3_arr = np.zeros(n_steps, dtype=int)
    level_arr = np.zeros(n_steps, dtype=int)
    durasi_hujan_arr = np.zeros(n_steps, dtype=int)
    akumulasi_hujan_arr = np.zeros(n_steps)
    
    durasi_hujan_berjalan = 0
    akumulasi_mm = 0.0
    
    for i in range(n_steps):
        intensitas = intensitas_arr[i]
        
        # Hitung akumulasi hujan (mm) dan durasi hujan aktif (detik)
        if intensitas > 0.5:
            durasi_hujan_berjalan += DT_DETIK
        else:
            durasi_hujan_berjalan = max(0, durasi_hujan_berjalan - DT_DETIK)
            
        akumulasi_mm += (intensitas / 3600.0) * DT_DETIK
        durasi_hujan_arr[i] = durasi_hujan_berjalan
        akumulasi_hujan_arr[i] = round(akumulasi_mm, 4)
        
        # Neraca air: Inflow proporsional dengan intensitas hujan
        # Outflow proporsional dengan akar ketinggian air (hukum Torricelli sederhana) dikurangi hambatan sumbatan
        inflow = KOEF_INFLOW * intensitas * DT_DETIK
        outflow = KOEF_OUTFLOW_DASAR * np.sqrt(max(h_air_cm, 0.0) / 25.0) * (1.0 - faktor_sumbatan) * DT_DETIK
        
        # Tambahkan fluktuasi turbulensi kecil pada permukaan air
        turbulensi = rng.normal(0.0, 0.15) if intensitas > 2.0 else rng.normal(0.0, 0.03)
        h_air_cm = np.clip(h_air_cm + inflow - outflow + turbulensi, 0.0, TINGGI_MAX_SALURAN_CM)
        h_history[i] = h_air_cm
        
        # Simulasi Pembacaan Sensor Hujan YL-83 (Non-linear decay + ADC Noise)
        # Semakin basah, resistansi turun -> nilai ADC turun mendekati ADC_BASAH_MAKS
        wetness_factor = 1.0 - np.exp(-0.085 * intensitas)
        adc_ideal = ADC_KERING - (ADC_KERING - ADC_BASAH_MAKS) * wetness_factor
        adc_noisy = int(np.clip(rng.normal(adc_ideal, ADC_NOISE_STD), 0, 4095))
        rain_adc_arr[i] = adc_noisy
        
        # Simulasi Pembacaan 3 Sensor Non-Kontak XKC-Y25-V + Efek Flicker Riak Air
        s1 = int(h_air_cm >= AMBANG_XKC_CM[0])
        s2 = int(h_air_cm >= AMBANG_XKC_CM[1])
        s3 = int(h_air_cm >= AMBANG_XKC_CM[2])
        
        # Sensor berkedip jika permukaan air berada dekat ambang batas sensor (+/- 3 cm)
        if abs(h_air_cm - AMBANG_XKC_CM[0]) < 3.0 and rng.random() < XKC_FLICKER_PROB:
            s1 = 1 - s1
        if abs(h_air_cm - AMBANG_XKC_CM[1]) < 3.0 and rng.random() < XKC_FLICKER_PROB:
            s2 = 1 - s2
        if abs(h_air_cm - AMBANG_XKC_CM[2]) < 3.0 and rng.random() < XKC_FLICKER_PROB:
            s3 = 1 - s3
            
        xkc1_arr[i], xkc2_arr[i], xkc3_arr[i] = s1, s2, s3
        level_arr[i] = s1 + s2 + s3

    # Hitung fitur turunan: laju_naik_level (per 60 detik = 12 langkah)
    langkah_60d = int(60 / DT_DETIK)
    laju_naik_arr = np.zeros(n_steps)
    for i in range(n_steps):
        idx_lalu = max(0, i - langkah_60d)
        selisih_waktu_menit = max((i - idx_lalu) * DT_DETIK / 60.0, 1e-5)
        laju_naik_arr[i] = round((level_arr[i] - level_arr[idx_lalu]) / selisih_waktu_menit, 3)

    # Penentuan Label Prediktif (Horizon 5 Menit = 60 langkah ke depan)
    # Hanya menyertakan baris yang memiliki masa depan penuh 5 menit agar target valid
    langkah_horizon = int(HORIZON_PREDIKSI_DETIK / DT_DETIK)
    batas_valid = n_steps - langkah_horizon
    
    rows = []
    kelas_list = ["Aman", "Waspada", "Bahaya"]
    
    for i in range(batas_valid):
        # Level maksimal yang benar-benar tercapai dalam jendela t+5s hingga t+300s
        max_level_depan = np.max(level_arr[i + 1 : i + langkah_horizon + 1])
        
        if max_level_depan >= 3:
            label = "Bahaya"
        elif max_level_depan == 2:
            label = "Waspada"
        else:
            label = "Aman"
            
        # Tambahkan noise label realistis (~2.5%) untuk mensimulasikan anomali lapangan
        if rng.random() < LABEL_NOISE_RATE:
            kandidat = [k for k in kelas_list if k != label]
            label = rng.choice(kandidat)
            
        rows.append({
            "scenario_id": f"SCN_{scenario_id:03d}",
            "sumber": "simulasi",
            "bulan": bulan,
            "t_detik": int(waktu_arr[i]),
            "rain_adc": int(rain_adc_arr[i]),
            "xkc1": int(xkc1_arr[i]),
            "xkc2": int(xkc2_arr[i]),
            "xkc3": int(xkc3_arr[i]),
            "level": int(level_arr[i]),
            "laju_naik_level": float(laju_naik_arr[i]),
            "durasi_hujan_detik": int(durasi_hujan_arr[i]),
            "akumulasi_hujan": float(akumulasi_hujan_arr[i]),
            "label": label,
            "split": split_label
        })
        
    return rows


# ==============================================================================
# 4. EKSEKUSI UTAMA & RINGKASAN STATISTIK
# ==============================================================================
def main():
    rng = np.random.default_rng(SEED)
    statistik_bulanan = proses_data_bps()
    
    # Pembagian split dilakukan per skenario (70% train, 15% val, 15% test)
    n_train = int(TOTAL_SKENARIO * SPLIT_RATIOS["train"])
    n_val = int(TOTAL_SKENARIO * SPLIT_RATIOS["val"])
    n_test = TOTAL_SKENARIO - n_train - n_val
    
    daftar_split = (["train"] * n_train) + (["val"] * n_val) + (["test"] * n_test)
    rng.shuffle(daftar_split)
    
    # Pilih bulan untuk masing-masing skenario sesuai bobot curah hujan BPS
    daftar_bulan = rng.choice(
        statistik_bulanan.index.values,
        size=TOTAL_SKENARIO,
        p=statistik_bulanan["bobot_sampling"].values
    )
    
    semua_baris = []
    for idx in range(TOTAL_SKENARIO):
        bulan_terpilih = daftar_bulan[idx]
        mean_mm = statistik_bulanan.loc[bulan_terpilih, "mean_mm"]
        split_terpilih = daftar_split[idx]
        
        baris_skenario = simulasi_satu_skenario(
            rng=rng,
            scenario_id=idx + 1,
            bulan=bulan_terpilih,
            mean_hujan_bulan=mean_mm,
            split_label=split_terpilih
        )
        semua_baris.extend(baris_skenario)
        
    df_final = pd.DataFrame(semua_baris)
    df_final.to_csv(OUTPUT_CSV, index=False)
    
    # Laporan Hasil Generasi Dataset
    print("=== RINGKASAN DATASET SIMULASI ===")
    print(f"File tersimpan          : {OUTPUT_CSV}")
    print(f"Total skenario          : {TOTAL_SKENARIO} skenario")
    print(f"Total baris valid       : {len(df_final):,} baris\n")
    
    print("--- Distribusi Kelas Keseluruhan ---")
    dist_kelas = df_final["label"].value_counts()
    persen_kelas = df_final["label"].value_counts(normalize=True) * 100
    for k in ["Aman", "Waspada", "Bahaya"]:
        jml = dist_kelas.get(k, 0)
        pct = persen_kelas.get(k, 0.0)
        print(f"{k:<10} : {jml:>5} baris ({pct:5.2f}%)")
        
    print("\n--- Distribusi Baris & Kelas per Split ---")
    ringkasan_split = pd.crosstab(df_final["split"], df_final["label"], margins=True, margins_name="Total")
    print(ringkasan_split[["Aman", "Waspada", "Bahaya", "Total"]])


if __name__ == "__main__":
    main()