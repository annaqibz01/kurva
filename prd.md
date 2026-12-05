# Product Requirement Document (PRD)

## Proyek: `kurva` (High-Performance Raster-to-Vector Engine)

* **Versi Dokumen**: 1.3.0
* **Status**: Production Release (v1.0.0)
* **Target Rilis**: v1.0.0 (Next Milestone: v1.1.0+)
* **Arsitektur Stack**: Rust (Cargo Workspace Monorepo)

---

## 1. Ringkasan Eksekutif & Visi Produk

`kurva` adalah engine konversi *raster-to-vector* (vectorizer) open-source berbasis Rust yang dirancang untuk menghasilkan kurva vektor SVG presisi tinggi dengan sudut tajam (*sharp cusps*), segmentasi warna bebas halo anti-aliasing, dukungan transparansi penuh, dan topologi bebas celah (*gapless*).

Produk ini memecahkan kelemahan utama engine open-source tradisional (seperti Potrace standar) yang kerap menghasilkan garis bergelombang (*jittery*), sudut tumpul pada grafis maskot, warna halo abu-abu di tepi anti-aliasing, dan celah antar-bidang warna, tanpa mengharuskan pengguna bergantung pada layanan komersial berbayar.

---

## 2. Problem Statement & Value Proposition

### Permasalahan

* **Corner Blunting**: Algoritma trace umum menghaluskan sudut tajam sehingga paruh maskot, cakar, atau tipografi geometris kehilangan ketajamannya.
* **Anti-Aliasing Halos & Matte Bleeding**: Piksel anti-aliasing dan alpha premultiplied pada PNG memicu warna ketiga semu atau membekukan noise tepi ke dalam kurva vektor.
* **Jittery Curves & Circle Fragmentation**: Noise tangga piksel dan aproksimasi poligonal memicu ledakan node atau memecah lingkaran mulus menjadi potongan segmen kasar.
* **Boundary Gaps**: Penelusuran bidang warna secara terpisah menimbulkan celah tipis (*conflation seams*) saat SVG dirender ulang.

### Value Proposition

* **Vector Magic-Style Auto Mode**: Klasifikasi gambar otomatis (`CrispLogoText`, `NoisyJpegLogo`, `DetailedIllustration`, `PixelSharp`) dengan penemuan jumlah palet alami (Auto-K) dan penalaan parameter otomatis.
* **Perceptual Oklab + Linear-Light AA Unmixing**: Menghilangkan halo transisi 1–3 px dan menjaga transparansi PNG (`TRANSPARENT_INDEX`), garis tipis, dan celah huruf kecil.
* **Acyclic Modularity + Bounded Closed-Loop Feedback**: Crate tetap asiklik dan dapat diuji terisolasi lewat JSON fixture, sementara orchestrator menghubungkan telemetri dan *narrow-band raster refinement* untuk menyempurnakan kurva langsung terhadap piksel asli.

---

## 3. Target Pengguna & Kasus Penggunaan

### Target Pengguna

1. **Desainer Grafis & Apparel/Merchandise Specialist**: Membutuhkan vektorisasi bersih dari logo, maskot, atau tipografi PNG/JPG menjadi SVG siap cetak/cutting plotter.
2. **Pengembang Aplikasi Web & Sistem**: Membutuhkan library atau CLI native Rust yang ringan, deterministik, dan portabel tanpa runtime Python/C++.

### Kasus Penggunaan Utama

* Konversi logo, ikon, emblem maskot, dan tipografi dari PNG (transparan/solid) dan JPEG terkompresi menjadi SVG bersih dengan Auto Mode.
* Vektorisasi line art dan ilustrasi bergaya *flat/cel-shaded* multi-warna (hingga 256 warna).

---

## 4. Batasan Ruang Lingkup (Scope Boundaries)

### Dalam Cakupan (v1.0.0)

* Input berkas: PNG dan JPEG (RGB/RGBA dengan dukungan penuh alpha channel dan de-matting).
* Kuantisasi warna perseptual Oklab hingga 256 warna (`1..=255` saat transparan) dengan Auto-K discovery dan pruning halo kolinear.
* Denoising JPEG 8x8 kondisional, proteksi thin-stroke/tipografi, dan multi-pass linear-light AA unmixing.
* Ekstraksi kontur watertight cell complex KARST-v2 (`f64` subpixel RGB & alpha localization).
* Simplifikasi kurva-preserving AEGIS-v2 dengan spatial-hash clearance $O(n)$ dan triple-junction locking.
* Fitting kurva variasional ORPHEUS-v2 (kombinasi segmen lurus, primitif lingkaran/busur aljabar, kubik Bezier G1/G0, dan narrow-band raster refinement).
* Serialisasi SVG ALTO-v3 fixed-point bebas celah dengan signed-area layer sorting dan kontrol underlay transparan.
* Antarmuka CLI one-shot dengan Auto Mode default, manual preset (`logo`, `illustration`, `fast`), serta bounded critic feedback.

### Di Luar Cakupan (Ditunda ke v1.1.0+)

* Dukungan SVG gradient mesh / linear & radial `<linearGradient>` otomatis.
* Differentiable vector rasterization berbasis GPU/ML.
* Antarmuka GUI desktop atau plugin Figma/Inkscape.

---

## 5. Spesifikasi Kebutuhan Fungsional

```text
[Raw Bitmap (PNG/JPG RGBA)]
    ↓ (kurva-color: Oklab, AA unmix, Alpha, Auto-Tuning)
[IndexedRaster + Diagnostics]
    ↓ (kurva-contour: KARST-v2 watertight subpixel)
[RawContourList]
    ↓ (kurva-poly: AEGIS-v2 curvature & cusp anchors)
[SimplifiedPolyline]
    ↓ (kurva-fit: ORPHEUS-v2 straight + circle + Bezier + narrow-band raster refine)
[VectorPathList + FitQualityReport] ──(bounded critic feedback via kurva-cli)──┐
    ↓ (kurva-svg: ALTO-v3 gapless serializer)                                  │
[Clean SVG Output] ◀──────────────────────────────────────────────────────────┘
```

* **`kurva-types`**: Mendefinisikan IR bersama (`Point2D<T>`, `ColorRgb`, `IndexedRaster`, `RawContour`, `SimplifiedPolyline`, `BezierSegment`, `VectorPath`, dan `FitQualityReport`) tanpa dependensi internal.
* **`kurva-color`**: Menyediakan `quantize_rgb`, `quantize_rgba`, `load_and_quantize_rgba` beserta `ImageDiagnostics` dan `AutoTuning`.
* **`kurva-contour`**: Menyediakan `extract_contours`, `extract_contours_with_rgb`, dan `extract_contours_with_rgba`.
* **`kurva-poly`**: Menyediakan `simplify_contours` dengan proteksi sampel kurva mulus, jangkar sudut `Cusp`, dan triple-junction locking.
* **`kurva-fit`**: Menyediakan `fit_polylines` / `fit_polylines_with_report` serta `refine_paths_against_raster` untuk penyempurnaan batas sub-piksel pada pita sempit `±1.5 px`.
* **`kurva-svg`**: Menyediakan `render_svg_with_options` dan `write_svg_with_options` dengan kontrol underlay untuk transparansi.
* **`kurva-cli`**: Menyediakan CLI one-shot dengan Auto Mode sebagai default (`--preset auto`), preset manual, override flag per parameter, dan bounded critic loop.

---

## 6. Spesifikasi Kebutuhan Non-Fungsional (Non-Functional Requirements)

| Kategori | Parameter Kebutuhan |
| --- | --- |
| **Performa (Logo / Fast-Path)** | Memproses grafis logo resolusi $2048 \times 2048$ piksel ($\le 8$ warna) dalam waktu $\le 150\text{ ms}$ pada CPU multi-core modern (`--release`). |
| **Performa (Closed-Loop Precision)** | Memproses grafis ilustrasi kompleks $2048 \times 2048$ dengan refinement sub-piksel dalam waktu $\le 400\text{ ms}$ (`--release`). |
| **Konsumsi Memori** | Alokasi memori puncak (*peak RSS*) tidak melebihi $120\text{ MB}$ pada beban $2048 \times 2048$ (dan $\le 150\text{ MB}$ untuk ukuran hingga 4K). |
| **Efisiensi Vektor** | Lingkaran mulus direpresentasikan dengan $\le 4\text{--}8$ segmen kubik dan jumlah node jauh lebih hemat dibanding trace poligonal/Potrace default. |
| **Portabilitas & Safety** | Pure native Rust (zero `unsafe`, zero C/C++ bindings eksternal), deterministik di Linux, Windows, dan macOS. |
| **Code Quality** | Nol warning pada `cargo clippy --workspace --all-targets -- -D warnings` dan `cargo fmt --all -- --check`. |

---

## 7. Struktur Repositori & Verifikasi

* Setiap crate stage diuji terisolasi menggunakan unit test serta fixture JSON deterministik di `fixtures/` (`sample_indexed.json`, `sample_raw_contours.json`, `sample_polylines.json`).
* Seluruh perubahan wajib lolos `cargo fmt --all -- --check`, `cargo check --workspace --all-targets`, `cargo clippy --workspace --all-targets -- -D warnings`, dan `cargo test --workspace`.
