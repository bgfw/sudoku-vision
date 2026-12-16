# Sudoku Vision — Project Report

**Course:** Fundamentals of Image Processing  
**Language & Stack:** Rust (Edition 2024), Axum 0.8 + Tokio, `image` 0.25 (PNG/JPEG codecs only), Tailwind CSS v4 + Vanilla JS  

---

## 1. Problem Statement & Course Constraints

Sudoku Vision takes an uploaded photograph of a printed 9×9 Sudoku puzzle, locates the grid despite perspective distortion, uneven lighting, thick borders, or broken lines, reads the clue digits, solves the puzzle, and projects the missing solution digits back onto the original photo.

Following the course's **from-scratch constraint**, every image-processing and solving algorithm is written directly in Rust (`src/ops/`, `src/vision/`, `src/sudoku/`). External crates are restricted strictly to PNG/JPEG codec I/O (`image` with `default-features = false`), HTTP serving (`axum`, `tokio`, `tower-http`), JSON serialization (`serde`, `serde_json`), seeded randomness (`rand`), and error types (`thiserror`, `anyhow`).

The pipeline models the classical image degradation equation $g = h * f + n$ alongside geometric perspective warp and structural line breaks: the synthetic generator (`src/vision/render.rs`) applies controlled degradations with known ground truth, and the vision pipeline (`src/pipeline.rs`) inverts them stage by stage.

---

## 2. System Architecture

1. **Image Buffer & Spatial Filtering (`src/image_buf.rs`, `src/ops/`):**
   - Decodes PNG/JPEG bytes with magic-byte validation and allocation limits (`16384` max input side, `512 MiB` max decode allocation), downscaling uploads above `MAX_SIDE = 2048` via box filtering into planar `f32` `FloatImage` buffers (`0.0..=255.0`).
   - Implements true 2D discrete convolution (180° kernel flip), separable 1D convolution, four border handlers (`Zero`, `Replicate`, `Reflect`, `Wrap`), box/Gaussian kernels, and mean/median filters.
2. **Adaptive Binarization (`src/vision/binarize.rs`):**
   - Converts RGB to BT.601 luminance ($Y = 0.299R + 0.587G + 0.114B$) and applies Bradley/Wellner adaptive thresholding (`window = 15`, `tolerance = 0.12`) using `mean_filter(..., Border::Reflect)`.
3. **Dual Grid Detection & Validation (`src/vision/grid.rs`):**
   - *Primary path:* Iterative 4-connected BFS finds the largest ink component and recovers TL/TR/BR/BL corners via diagonal extrema ($\min/\max(x \pm y)$).
   - *Fallback path:* When broken outer borders fragment the grid into multiple components, a two-pass Sobel + Hough detector finds dominant near-vertical and near-horizontal angles (72 coarse 5° bins), votes onto sharp 1D $\rho$ histograms, and intersects outermost border lines.
   - *Validation & Snapping:* Candidates are warped to `450×450` and scored via run-length line band detection (`line_band_positions`, requiring $\ge \text{size}/4$ consecutive ink runs), regularity across 10 bands per axis, and edge-touch checks, with outward single-cell snapping (`snap_grid`).
4. **Perspective Homography & Inverse Warp (`src/vision/warp.rs`):**
   - Solves the 8-DOF projective homography from 4 point pairs via hand-written Gaussian elimination with partial pivoting and performs hole-free inverse mapping (`dest_to_source`).
5. **Cell Extraction (`src/vision/cells.rs`):**
   - Crops all 81 cells with a 6% inset, thresholds each crop with plateau-midpoint Otsu thresholding + a `MIN_CONTRAST = 40.0` noise guard, drops grid-line fragments via 4-connected BFS border-touch elimination, and rejects speckles ($< 2\%$ inner area or $< 0.04$ bounding-box fill ratio).
6. **Hybrid Template Matching (`src/vision/digits.rs`, `templates/*.png`):**
   - Normalizes each extracted digit mask to `40×40` preserving aspect ratio, then computes Normalized Cross-Correlation (`ncc_mask`) against **117 templates**: 36 Bresenham stroke-drawn glyphs (`thickness = 2, 3, 4, 5`) plus 81 embedded `40×40` tiles rendered offline from 9 Windows TrueType fonts (`Arial`, `Arial Bold`, `Segoe UI`, `Segoe UI Bold`, `Calibri`, `Times New Roman`, `Georgia`, `Consolas`, `Verdana`).
   - Best NCC scores per digit pass through a temperature-scaled softmax (`temperature = 0.05`).
7. **Bit-Mask Solver & Constraint-Guided Interpretation (`src/sudoku/engine.rs`, `src/pipeline.rs`):**
   - Uses `u16` row/column/box bit-masks, naked-single constraint propagation, and MRV cell selection to solve puzzles and verify uniqueness (`count_solutions(2) == 1`).
   - Classifies raw readings as `Clean`, `Repaired { dropped }` (testing 1-, 2-, and 3-cell drops ordered by ascending confidence until a uniquely solvable board emerges), `Ambiguous`, or `Inconsistent`.
8. **Stage Diagnostics, Overlay, & Web Interface (`src/vision/stages.rs`, `src/vision/overlay.rs`, `src/api.rs`, `web/`):**
   - Generates per-stage PNGs (`Binary`, `Lines`, `Grid`, `Cells`, `Solution` overlay) and serves a dark Tailwind v4 UI with live random-sample generation (`GET /api/random-sample`), multipart solving (`POST /api/solve`), and draggable manual corner override.

---

## 3. Verification & Evaluation Results

All tests were executed after the final code changes (`cargo test`, `cargo clippy --all-targets`, and the Milestone 8 evaluation harness):

- **Unit & Integration Tests (`cargo test`):** **97 tests passed, 0 failed** (76 library unit tests, 12 API router tests in `tests/api.rs` including multipart `/api/solve` and `/api/random-sample`, 4 pipeline integration tests in `tests/pipeline_tests.rs`, and 5 end-to-end grid/warp vision tests in `tests/vision_tests.rs`).
- **Evaluation Harness (`cargo test --test pipeline_tests eval_harness -- --ignored --nocapture`):**
  Evaluated across 18 generated puzzles (3 random seeds × 6 degradation presets at `540×540`):

| Preset | Trials | Clues Matched | Full Grid Solved | Representative Stage Timings (debug opt-1) |
| --- | --- | --- | --- | --- |
| `clean` | 3 | 102 / 102 | 3 / 3 | detect ~303–334 ms, warp ~2.6 ms, rec ~21–25 ms |
| `tilted` | 3 | 102 / 102 | 3 / 3 | detect ~318–333 ms, warp ~2.6 ms, rec ~21–22 ms |
| `thick_border` | 3 | 102 / 102 | 3 / 3 | detect ~295–313 ms, warp ~2.6 ms, rec ~21–22 ms |
| `broken_lines` | 3 | 102 / 102 | 3 / 3 | detect ~293–295 ms, warp ~2.6 ms, rec ~21–22 ms |
| `broken_outer` | 3 | 102 / 102 | 3 / 3 | detect ~298–319 ms, warp ~2.6 ms, rec ~21–22 ms |
| `noisy` | 3 | 102 / 102 | 3 / 3 | detect ~296–325 ms, warp ~2.6 ms, rec ~21–22 ms |
| **Total** | **18** | **612 / 612 (100.0%)** | **18 / 18 (100.0%)** | **100.0% unique solution recovery** |

---

## 4. Limitations & Future Work

- **Printed Digits Only:** Recognition targets printed/typeface digits via NCC templates and is not intended for handwritten digits.
- **Real-World Lighting & Severe Occlusion:** While TrueType font templates (`templates/*.png`) and Bradley/Wellner adaptive thresholding cover common printed fonts and uneven illumination, extreme shadows, heavy motion blur, or non-rectangular page curvature remain challenging without manual corner adjustment (`Adjust Corners` in the Scan UI).
