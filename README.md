# Sudoku Vision

A local Rust web application for **Fundamentals of Image Processing**: upload a photograph of a printed 9×9 Sudoku puzzle (or generate a random degraded sample photo), inspect every computer-vision stage (`Photo › Binary › Lines › Grid › Cells › Solution`), and view the solved puzzle projected back onto the photo in perspective.

Every image-processing algorithm and the Sudoku solver are implemented **from scratch in Rust** without OpenCV, OCR engines, font rasterizers, or machine-learning libraries.

---

## Features

### Classroom materials

- [Classroom report](docs/Sudoku_Vision_Classroom_Report.pdf) with ten illustrated pages and a worked solution
- [Updated presentation](docs/Sudoku_Vision_Classroom_Updated.pdf) with the newspaper case study
- [Speaking guide](docs/Sudoku_Vision_Speaking_Guide.pdf) with slide-by-slide explanations and code references
- [Technical report](docs/Sudoku_Vision_Technical_Report.pdf) covering design, development history, evaluation and limitations
- [Original classroom slides](docs/Sudoku_Vision_Classroom.pdf)
- Project presentation in [PDF](Sudoku_Vision_Presentation.pdf), [HTML](Sudoku_Vision_Presentation.html) and [Markdown](PRESENTATION.md)
- [Project report in Markdown](REPORT.md)

The controlled benchmark matched 18 of 18 generated solutions. None of the seven included newspaper photos yielded an automatic solution in the local trial. In the worked example, manually aligning photo 90 recovered 16 of 34 clues. The final solve uses the published transcription.

### Software

- **From-Scratch Vision Pipeline:**
  - BT.601 luminance conversion & Bradley/Wellner adaptive thresholding (`src/vision/binarize.rs`)
  - Dual grid detection: 4-connected BFS largest component + diagonal extrema, with a two-pass Sobel + Hough fallback for broken outer borders, run-length 10-band projection validation, and greedy border snapping (`src/vision/grid.rs`)
  - 3×3 projective homography solved via 8×8 Gaussian elimination with partial pivoting & inverse-mapped square warp (`src/vision/warp.rs`)
  - 81-cell extraction using 6% border insets, plateau-midpoint Otsu thresholding with a contrast guard, BFS border-component removal, and speckle rejection (`src/vision/cells.rs`)
  - Normalized Cross-Correlation (NCC) digit matching against both stroke-drawn glyphs (`thickness = 2, 3, 4, 5`) and offline-rendered TrueType font templates (`templates/*.png`, 117 templates total) (`src/vision/digits.rs`)
  - Constraint-guided interpretation (Clean, Repaired by dropping least-confident misreads, Ambiguous, Inconsistent) (`src/pipeline.rs`)
  - Inverse-perspective solution overlay in green + amber grid outline (`src/vision/overlay.rs`)
- **Bit-Mask Backtracking Solver & Puzzle Generator:**
  - `u16` row/column/box candidate bit-masks, naked-single propagation, MRV cell ordering, `count_solutions(2)` uniqueness checking, and random unique-puzzle generation (`src/sudoku/engine.rs`)
- **Interactive Dark Web UI (`http://localhost:3000`):**
  - **Scan tab:** drag-and-drop photo upload, one-click **Random Example** photo generator (`Clean`, `Tilted`, `Thick Border`, `Broken Lines`, `Broken Outer`, `Noisy`, or `Random`), stage-strip viewer (`Photo › Binary › Lines › Grid › Cells › Solution`), editable recognized clues, and draggable manual corner handles (`corners_override`)
  - **Type tab:** 9×9 keyboard-navigable puzzle grid with **Solve**, **Random**, **Example**, and **Clear**

---

## Quick Start

### Worked example
Open [Case study](http://localhost:3000/#case-study) with the server running.
The app scans a [newspaper photograph by Baptiste Wicht](https://github.com/wichtounet/sudoku_dataset/blob/master/images/image90.jpg)
twice, first with automatic detection and then with four hand-marked corners.
It compares both readings with the [published clues](https://github.com/wichtounet/sudoku_dataset/blob/master/images/image90.dat)
and solves the verified transcription. The example runs locally. The photo and clues are
from the Sudoku Dataset, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

### Run the Web App
```powershell
cargo run --release
```
Then open **http://localhost:3000** (binds to `127.0.0.1:3000`).

> Compiled Tailwind CSS (`web/output.css`) is committed in the repository, so Node.js is not required at runtime. If you edit `web/index.html`, `web/app.js`, or `web/input.css`, rebuild the stylesheet with `npm run build:css`.

### Generate Random Sample Photos & Solutions
```powershell
cargo run --example make_samples
```
Writes 6 degraded puzzle photos (`01_clean.png` through `06_noisy.png`) plus `samples/manifest.json` and `samples/solutions.txt` containing every puzzle and verified solution. Pass `-- --fixed-seeds` for deterministic seeds.

### Regenerate Offline TrueType Font Templates (Windows)
```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\make_font_templates.ps1
```

### Tests, Evaluation, and Linting
```powershell
cargo test
cargo test --test pipeline_tests eval_harness -- --ignored --nocapture
cargo fmt --check
cargo clippy --all-targets
```

---

## Project Layout

| Path | Purpose |
| --- | --- |
| `src/image_buf.rs` | `FloatImage`, PNG/JPEG magic-byte sniffing, decoded size/memory limits, box downscaling |
| `src/ops/` | Hand-written 2D/separable convolution, 4 border modes, box/Gaussian kernels, mean/median filters |
| `src/vision/binarize.rs` | BT.601 grayscale & Bradley/Wellner adaptive thresholding |
| `src/vision/grid.rs` | Connected-component & two-pass Hough grid detection, 10-band projection validation, snapping |
| `src/vision/warp.rs` | 8×8 Gaussian elimination homography, inverse square warp, `dest_to_source` |
| `src/vision/cells.rs` | 81-cell cropping, plateau-midpoint Otsu, BFS border removal, speckle filtering |
| `src/vision/digits.rs` | Bresenham stroke glyphs, embedded TrueType font sheets, 40×40 normalization, NCC |
| `src/vision/stages.rs` | Diagnostic stage images (`Binary`, `Lines`, `Cells`) |
| `src/vision/overlay.rs` | Inverse-perspective solution & amber outline rendering |
| `src/vision/render.rs` | Synthetic puzzle-photo renderer (`RenderOptions`) with exact ground truth |
| `src/sudoku/engine.rs` | Bit-mask solver, uniqueness checker, and random puzzle generator |
| `src/pipeline.rs` | End-to-end timed pipeline and constraint-guided repair |
| `src/api.rs` | Axum router (`/api/health`, `/api/random-sample`, `/api/solve-text`, `/api/solve`) |
| `web/` | Tailwind v4 frontend (`index.html`, `app.js`, `input.css`, `output.css`) |
| `templates/` | Offline-rendered 360×40 TrueType digit template sheets |
| `examples/make_samples.rs` | Generates random sample photos and solution manifests into `samples/` |
