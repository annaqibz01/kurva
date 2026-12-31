# Temuan Diagnostik Detail Wajah `ColorMode::Photo` — `14430370.jpg`

**Basis Kode:** `main` @ `29688b1` (`feat/photo-palette-tuning` + `feat/photo-classify-and-denoise`)  
**Fixture Uji:** `14430370.jpg` (1086×1448 / 1,57 MP, `--mode photo`, `Med`, tidak di-commit ke repo)  
**Menggantikan:** `docs/photo-mode-audit-14430370.md` (selesai pada `29688b1`)

---

## 1. Jumlah Warna per Tahap (`quantize_from_srgb_histogram`)

| Kondisi | Bins (`core` / `all` sesudah preflatten) | Wu → K-Means | `merge_close` (`0.020`) | `prune_halo` (`0.00015`) | `promote_rare_accents` | Final |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Denoise ON (`denoise_applied = true`) | `3.564` / `9.288` | `64` → `64` | **`36`** (`-28`) | `36` (`-0`) | **`36` (`+0`)** | `36` |
| Denoise OFF (`denoise_applied = false`) | `2.193` / `12.077` | `64` → `64` | **`32`** (`-32`) | `32` (`-0`) | **`44` (`+12`)** | `44` |

Catatan: diagnostik tahap di atas direkam sebelum reset dari `2f78083` (`feat/photo-detail-accents`).

---

## 2. Perbandingan A/B Denoise & Level `High`

| Metrik | `Med` (Denoise ON) | `Med` (Denoise OFF) | `High` (Denoise ON) |
| :--- | ---: | ---: | ---: |
| `palette_size` | `36` | **`40`** | `70` |
| `oklab_de_mean` | `0.00932` | **`0.00787`** | `0.00786` |
| `interior_de_mean` | `0.00918` | **`0.00779`** | `0.00782` |
| `boundary_de_mean` | `0.01071` | **`0.00864`** | `0.00813` |
| `oklab_de_p95` | `0.01758` | `0.01804` | **`0.01443`** |
| `ssim_luma` | `0.99839` | `0.99701` | **`0.99869`** |
| `elapsed_ms` | `1.822 ms` | **`766 ms`** | `2.001 ms` |

---

## 3. Sampel Piksel Error Tertinggi (`dE > 0.08`: 3.448 px)

Rentang lightness palet final sudah penuh (`L = [0.210, 0.976]`): warna putih `(247, 247, 248)` dan gelap `(31, 22, 17)` sudah tersedia di palet.

| Koordinat | Fitur | `dE` | `original` sRGB | `after denoise` sRGB | `recon` sRGB |
| :--- | :--- | ---: | :--- | :--- | :--- |
| `(651, 512)` | *Catchlight* mata kanan | **`0.7897`** | `(254, 255, 255)` | `(253, 253, 254)` | `(31, 22, 17)` |
| `(448, 507)` | *Catchlight* mata kiri | **`0.7703`** | `(247, 248, 253)` | `(243, 245, 249)` | `(31, 22, 17)` |
| `(519, 638)` | Lubang hidung | **`0.4730`** | `(50, 0, 0)` | `(59, 4, 0)` | `(191, 135, 101)` |

---

## 4. Akar Masalah yang Terkonfirmasi

1. **Penyerapan spasial titik kecil kontras tinggi:**  
   Rentang palet sudah penuh (`L = [0.210, 0.976]`) dan denoise hanya menggeser *catchlight* 1–2 level sRGB. Titik kecil kontras tinggi (seperti *catchlight* mata dan lubang hidung) terserap ke warna tetangga di `cleanup_micro_islands_with_ws` (`crates/kurva-color/src/island_cleanup.rs`) — yang *contrast guard*-nya saat ini hanya aktif bila `is_stroke && area >= 4 && distinct_neighbors == 1` — atau pada tahap `relax_labels_mrf` / `apply_convex_gate`.
2. **Bug *early* `break;` di `promote_rare_accents_bins` (`crates/kurva-color/src/quantize_bins.rs:120-125`):**  
   Loop promosi langsung berhenti (`break;`) begitu kandidat `worst_err` pertama memiliki `support < 3`, menyebabkan `+0` promosi saat `denoise_applied = true` (padahal saat denoise mati berhasil menambah `+12` warna).
3. **Pemangkasan `merge_close_palette_entries_bins` (`merge_delta_e = 0.020`):**  
   Memangkas palet dari `64` menjadi `36` pada `(Photo, Med)`, sehingga sisa 28 slot kosong belum dimanfaatkan optimal.
