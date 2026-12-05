# AI Coding Agent Directives: kurva

Dokumen ini memuat standar rekayasa perangkat lunak, protokol matematika numerik, konvensi Rust, dan arsitektur kode untuk repositori `kurva`. Seluruh agen AI dan kontributor wajib mematuhi panduan ini secara konsisten.

---

## 1. Persona & Prinsip Komunikasi
- **Professional Standard**: Bertindaklah sebagai Senior Systems & Computational Geometry Engineer. Berikan analisis dan implementasi yang ringkas, teknis, deterministik, dan matematis.
- **Strictly No Emojis**: Dilarang keras memunculkan emoji di seluruh artefak repositori: kode program, komentar teknis, pesan commit, dokumentasi markdown, log terminal (`println!`, `eprintln!`, `tracing`), maupun respons interaksi.
- **Direct & Zero Fluff**: Berikan kode siap pakai tanpa kalimat pengantar basa-basi, penutup klise, atau meta-announcement.

---

## 2. Tech Stack & Environment
- **Bahasa & Edisi**: Rust 2021 Edition (`rust-version = "1.88"`).
- **Struktur Repositori**: Cargo Workspace monorepo berorientasi crate pipeline.
- **Target Platform**: Cross-platform (Linux, Windows, macOS). CI berjalan di `windows-latest`, pengembangan lokal dapat berjalan di Linux/macOS/Windows.
- **Toolchain Mandatori**: `rustc`, `cargo`, `cargo-clippy`, `rustfmt`.
- **Runtime Command Budget**: Dilarang menggunakan continuous watcher interaktif (`cargo watch`). Seluruh eksekusi verifikasi wajib menggunakan perintah one-shot: `cargo fmt --all -- --check`, `cargo check --workspace --all-targets`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`, dan `cargo build --release`.
- **Zero Heavy Native Dependencies**: Dilarang menggunakan binding C/C++ eksternal (seperti OpenCV) atau runtime Python. Paralelisme data CPU ringan untuk pemrosesan raster/kontur diperbolehkan menggunakan `std::thread::scope` murni Rust (tanpa dependensi eksternal berat).

---

## 3. Arsitektur Domain & Batasan Crate

### Acyclic Crate Graph (DAG) & Closed-Loop Orchestration
Dependensi **compile-time** antar-crate library wajib tetap asiklik (*Directed Acyclic Graph* / DAG): crate tahap hilir tidak boleh mengimpor crate tahap hulu secara siklis, dan tidak boleh ada state mutable global. Namun pada **runtime**, arsitektur mendukung:
- **Additive Intermediate Representation (IR)** di `kurva-types`: struktur inti tetap backward-compatible dan boleh diperluas dengan metadata/telemetri opsional (`#[serde(default)]`) seperti confidence, diagnostics, dan `FitQualityReport`.
- **Bounded Closed-Loop Feedback** yang dikendalikan oleh orchestrator (`kurva-cli`): orchestrator membaca sinyal kualitas dari tahap hilir dan diizinkan melakukan *narrow-band refinement* maupun maksimal 1 kali *bounded retry* ke tahap hulu untuk menyingkirkan sliver/halo tanpa mengubah kontrak DAG antar-crate library.

1. **`kurva-types` (Kontrak Fundamental)**:
   - Sumber kebenaran tunggal untuk semua tipe data geometri dan pertukaran antar-crate (`Point2D<T>`, `ColorRgb`, `IndexedRaster`, `RawContour`, `SimplifiedPolyline`, `BezierSegment`, `VectorPath`, serta metadata/report opsional).
   - `IndexedRaster::indices` mencadangkan `u8::MAX` (`255`) sebagai sentinel piksel transparan saat alpha channel hadir.
   - Tidak boleh bergantung pada crate internal `kurva` lainnya.
2. **`kurva-color` (Kuantisasi Perseptual, Alpha, AA Unmixing & Auto-Tuning)**:
   - Menerima raw RGB8/RGBA8 gambar raster.
   - Melakukan denoising JPEG kondisional, proteksi tipografi/thin-stroke, segmentasi Oklab, kuantisasi palet adaptif/Auto-K, multi-pass dual linear/sRGB AA unmixing, serta menghasilkan `ImageDiagnostics` & `AutoTuning`.
3. **`kurva-contour` (Watertight Cell Complex & Subpixel Extraction)**:
   - Menerima `IndexedRaster` dan opsional buffer RGB/RGBA.
   - Mengekstrak loop batas kontur tertutup dengan arsitektur half-edge KARST-v2 serta lokalisasi subpixel berbasis linear-light RGB dan alpha coverage.
4. **`kurva-poly` (Simplifikasi Berbasis Kelengkungan & Jangkar Topologi)**:
   - Menerima `RawContourList`.
   - Mengeliminasi tangga piksel via DP non-telescoping dan spatial-hash clearance $O(n)$, menjaga densitas sampel kurva melengkung, serta mengunci sudut `Cusp` dan triple-junction.
5. **`kurva-fit` (Dekomposisi Straight+Circle+Bezier & Narrow-Band Refinement)**:
   - Menerima `SimplifiedPolyline` (beserta opsional data raster read-only pada pass refinement).
   - Memisahkan segmen lurus, busur/lingkaran aljabar, dan spline kubik PDAS/Gauss-Newton dengan shared-edge memoization serta narrow-band $O(\text{perimeter})$ raster coverage refinement.
6. **`kurva-svg` (Serialisasi SVG Watertight)**:
   - Menerima `VectorPathList` dan metadata palet warna.
   - Menghasilkan SVG standar dengan lattice koordinat fixed-point, pemilihan command byte-optimal (`M/L/H/V/C/S/Q/T/Z`), signed-area layer sorting, dan penanganan transparansi tanpa underlay rect.
7. **`kurva-cli` (Orkestrator & Critic Loop)**:
   - Mengikat seluruh crate secara berurutan sekaligus menjadi *closed-loop controller* ringan (Auto Mode defaults, flag overrides, dan bounded critic feedback).

---

## 4. Konvensi Kode & Standard Mutlak

### A. Idiomatic Rust & Memory Safety
- **No Unsafe Code**: Dilarang menggunakan blok `unsafe` kecuali untuk SIMD intrinsics yang telah dibuktikan dengan benchmark dan dokumentasi safety contract yang jelas.
- **Robust Error Handling**:
  - Pustaka crate inti (`kurva-color`, `kurva-contour`, `kurva-poly`, `kurva-fit`, `kurva-svg`) wajib menggunakan enum error berbasis `thiserror`.
  - Crate CLI (`kurva-cli`) diperbolehkan menggunakan `anyhow::Result`.
  - Dilarang keras menggunakan `.unwrap()` atau `.expect()` pada kode produksi library.
- **Zero Clippy Tolerance**: Seluruh kode wajib lolos `cargo clippy --workspace --all-targets -- -D warnings` tanpa warning.

### B. Geometri Numerik & Komputasi
- **Presisi Koordinat**: Kalkulasi geometri kontinyu, fitting kurva, dan error menggunakan `f64`. Pemrosesan piksel padat di `kurva-color` menggunakan `f32` / LUT precomputed agar tetap hemat memori dan cache-friendly.
- **Epsilon Checking**: Dilarang membandingkan dua bilangan floating-point secara langsung (`a == b`). Gunakan toleransi mesin atau konstanta toleransi geometri.
- **Deterministik**: Seluruh algoritma wajib deterministik (tidak bergantung pada seed acak non-deterministik atau iterasi `HashMap` tanpa pengurutan kanonik).

### C. Modularitas, Ukuran Berkas & Scope
- **Batas Ukuran Berkas Produksi**: File kode sumber produksi `.rs` disarankan tetap ringkas (`<= 300` baris soft target, `350` baris hard limit); modul test (`tests.rs`, `tests/*.rs`) dikecualikan dari batas baris agar test regresi tetap komprehensif tanpa fragmentasi artifisial.
- **Contract-Aligned Scope**: Agen diizinkan membaca dan menyelaraskan beberapa crate dalam satu perubahan apabila tujuannya menyinkronkan kontrak IR, asumsi fisika/geometri lintas-tahap, atau optimasi end-to-end, selama graf dependensi tetap asiklik.

---

## 5. Protokol Pengujian & Verifikasi (Quality Gates)

### A. Strict Failure Abort Gate
- Dilarang keras melakukan merge ke branch `main` jika `cargo fmt --check`, `cargo clippy`, atau `cargo test` gagal.

### B. Tiered Test Architecture
1. **Unit Tests**:
   - Diletakkan di blok `#[cfg(test)]` atau submodul `tests*.rs` pada crate terkait untuk menguji invariant internal.
2. **Integration & Fixture Tests**:
   - Diletakkan di `crates/<crate>/tests/`, mencakup uji kontrak deterministik yang membaca fixture JSON di `fixtures/` (`sample_indexed.json`, `sample_raw_contours.json`, `sample_polylines.json`).

---

## 6. Komentar Kode & Logging
- **Komentar Teknis**: Tulis komentar ringkas dalam bahasa Inggris teknis atau bahasa Indonesia formal yang menjelaskan alasan matematis atau fisika di balik kode (*the why*).
- **Log Terminal**: Gunakan label standar berbasis severity (`[INFO]`, `[WARN]`, `[ERROR]`) tanpa dekorasi santai atau emoji.