# Catatan Audit Mode `Photo` — `14430370.jpg`

**Tanggal:** 30 Desember 2026  
**Fixture Uji:** `14430370.jpg` (1086×1448, **1,57 MP**, JPEG berat: `jpeg_block_score = 2.067`)  
**Basis Kode:** `main` (`4f7b531`)

---

## 1. Ringkasan Metrik Terukur

| Metrik | `auto` (`logo-aa`) | `--mode photo` (`Med`) | Catatan |
| :--- | ---: | ---: | :--- |
| `elapsed_ms` | 1.026,4 ms | 968,7 ms | Tier 2 denoise aktif (`denoise_applied = true`) |
| `palette_size` / cap | **17** / 32 | **18** / 64 | Tertahan jauh di bawah batas 64 |
| `region_count` | 551 | 566 | — |
| `micro_island_count` / `speckle_count` | 0 / 0 | 0 / 0 | Cleanup bekerja bersih |
| `gradient_count` | 7 | 4 | — |
| `oklab_de_mean` | `0.01121` | **`0.01098`** | ~3×–4× lebih tinggi dari logo |
| `interior_de_mean` | `0.01086` | `0.01071` | Mayoritas error berasal dari interior |
| `boundary_de_mean` | `0.01710` | **`0.01543`** | Membaik tipis di `photo` |
| `oklab_de_p95` | `0.02233` | `0.02372` | Ekor error didominasi area bibir |
| `ssim_luma` | `0.99752` | `0.99748` | — |

---

## 2. Mengapa Palet Tertahan di 18 (Padahal Cap `Photo Med` = 64)?

Dalam `quantize_from_srgb_histogram` (`crates/kurva-color/src/quantize_kmeans.rs`), setelah Wu seeding & K-Means menghasilkan kandidat warna hingga 64, **empat tahap agresif berturut-turut** memangkas palet secara drastis — dan semuanya masih memakai aturan bergaya *logo* pada mode `Photo`:

### A. `merge_close_palette_entries_bins` terlalu agresif
- Preset `(Photo, Med)` di `crates/kurva-color/src/config.rs` menetapkan **`merge_delta_e = 0.035`** (bahkan lebih besar dari `LogoAa Med = 0.034`).
- Pada foto, gradasi kulit, baju putih, dan bayangan hijau saling berjarak ~`0.015–0.035` Oklab dE, sehingga banyak klaster langsung digabung.
- Ditambah syarat *near-black linear merge* (`ld < 0.015^2`) yang ikut melebur detail gelap rambut/alis/mata.

### B. `prune_halo_entries_from_bins` membuang warna fitur kecil
- Aturan saat ini (`crates/kurva-color/src/palette_prune.rs`): warna apa pun yang populasinya **`< 0.6%`** (`tiny_cap = total_opaque * 0.006`, ≈ **9.400 px** pada gambar 1,57 MP) **dan** berjarak **`< merge_de * 2.8`** (`0.035 * 2.8 = 0.098` Oklab dE) dari warna dominan langsung **dibuang sebagai halo JPEG**.
- Pada foto potret, fitur penting seperti **bibir merah muda**, rona pipi, lipatan kelopak mata, dan bayangan hidung masing-masing menempati `< 0.6%` piksel — sehingga terhapus seluruhnya.

### C. `prune_collinear_non_core_entries_from_bins` ikut memangkas nada transisi
- Di `crates/kurva-color/src/quantize_kmeans.rs`, fungsi ini **tetap dijalankan tanpa mengecek mode `Photo`** (`max_linear_off_line = 0.035`, `tiny_core_cap = 0.25%`).
- Nada antara di kulit, leher, atau bayangan hijau yang berada dekat garis lurus antara dua warna dominan otomatis dihapus.

### D. `promote_rare_accents_bins` terlalu ketat & salah urutan
- Preset `(Photo, Med)` memiliki **`rare_accent_de = 0.15`** — lebih tinggi daripada `LogoAa Med` (`0.11`). Akibatnya warna bibir (yang jaraknya ~`0.07–0.12` dari warna kulit) tidak memenuhi syarat promosi.
- Selain itu, promosi dipanggil **sebelum** `merge` dan `prune`, sehingga kalaupun sebuah warna dipromosikan, ia tetap rentan dihapus oleh `prune_halo_entries_from_bins`.

---

## 3. Mengapa `ERROR DE` Tinggi (Khususnya Area Bibir)?

1. **Error lokal ekstrem di bibir (terlihat kuning-hijau terang di panel `ERROR DE`):**  
   Warna merah muda bibir menyatu ke warna kulit netral akibat kombinasi poin 2B (`tiny_cap = 0.6%`, radius `0.098`) dan poin 2D (`rare_accent_de = 0.15`). Karena rasio areanya kecil, rata-rata global terlihat cukup bagus (`dE_mean = 0.011`), tetapi secara perseptual error pada fitur wajah sangat mencolok.
2. **Error interior (`interior_de_mean = 0.01071`, ~97% dari `oklab_de_mean`):**  
   Disebabkan oleh dua hal sekaligus:
   - **Posterisasi/banding** pada background hijau ber-vignette dan gradien kulit karena palet menyusut ke 18 warna.
   - **Tier 2 denoising** (`jpeg_block_score = 2.067`) yang ikut meratakan gradasi halus pada foto sebelum kuantisasi (dan juga menjadi alasan gambar 1,57 MP ini memakan ~969–1.026 ms, lebih lambat dari gambar 4 MP tanpa denoise).
3. **Salah klasifikasi Auto-Mode (`detected_mode = "logo-aa"`):**  
   `classify_mode` (`crates/kurva-color/src/diagnostics.rs`) hanya mengandalkan `unique_color_ratio >= 0.36`. Karena background hijau dan baju putih sangat luas & datar, foto potret ini hanya menghasilkan `unique_color_ratio = 0.078` sehingga diperlakukan sebagai logo pada mode `auto`.

---

## 4. Rekomendasi Perbaikan (Terisolasi Khusus `ColorMode::Photo`)

Agar hasil **`Logo` dan `LogoAa` tetap 100% *bit-identical*** terhadap `crates/kurva-color/tests/golden_parity.rs`, seluruh penyesuaian berikut sebaiknya di-gate khusus `ColorMode::Photo`:

1. **Lewati atau longgarkan `prune_halo_entries_from_bins` pada `Photo`** (mis. `tiny_cap = 0.001` dan radius `close = merge_de * 1.4`, bukan `2.8`).
2. **Lewati `prune_collinear_non_core_entries_from_bins` pada `Photo`** (nada transisi adalah bagian alami foto, bukan artefak AA logo).
3. **Turunkan `merge_delta_e` dan `rare_accent_de` di `config.rs` untuk `Photo`** (mis. `(Photo, Med)`: `merge_delta_e ≈ 0.018–0.022`, `rare_accent_de ≈ 0.075–0.09`).
4. **Perbaiki heuristik `classify_mode` untuk foto dengan background polos** (mis. tambahkan sinyal variasi warna lokal/kontinu pada area non-background, bukan hanya `unique_color_ratio` global).
5. **Optimasi & kalibrasi Tier 2 denoise pada `Photo`:** kurangi kekuatan flattening TV/bilateral pada `Photo` agar tekstur & gradasi lembut tidak rata dan waktu eksekusi turun.
