# Sudoku Vision — Presentation Deck (12 Slides)

---

## Slide 1 — Title
# **Sudoku Vision**
### From Raw Puzzle Photograph to Perspective-Corrected Solution in Pure Rust

- **Course:** Fundamentals of Image Processing
- **Goal:** Detect a Sudoku grid in a photo, recognize its clues, solve the puzzle, and project the answer back onto the photo
- **Core Rule:** 100% from-scratch vision & solver algorithms (zero OpenCV, OCR, or ML libraries)

---

## Slide 2 — Problem & Course Model
### Why This Is Harder Than "Just Solve Sudoku"

- **Physical & Camera Degradations ($g = h * f + n$):**
  - Uneven page illumination and shadows
  - Perspective tilt and skewed aspect ratios
  - Broken interior or outer grid lines and additive noise
- **Compounding Recognition Error:**
  - Even at **99% per-cell accuracy**, getting all 81 cells right occurs only **$0.99^{81} \approx 44\%$** of the time
  - A single misread digit breaks the puzzle unless Sudoku constraints repair it

---

## Slide 3 — Tech Stack & Strict Crate Boundary
### Minimal Dependencies, Maximum Transparency

- **Backend:** Rust (Edition 2024), `axum` 0.8 (`multipart`), `tokio`, `tower-http`
- **Image I/O Only:** `image` 0.25 (`png` & `jpeg` codecs only — zero image-processing calls)
- **Utilities:** `serde`/`serde_json`, `rand` 0.9, `thiserror`/`anyhow`, `base64`
- **Frontend:** Dark Tailwind CSS v4 UI + Vanilla JS (`Scan`, `Type`, and `About` modes)
- **Offline Assets:** Windows TrueType font sheets generated via `System.Drawing` (`templates/*.png`)

---

## Slide 4 — Pipeline Architecture
### Six Visual Stages Exposed in the UI

`Photo` ➔ `Binary` ➔ `Lines` ➔ `Grid (450×450)` ➔ `Cells (81)` ➔ `Solution Overlay`

- Every stage emits an inspectable `FloatImage` (`f32` planar `0..255`)
- Per-stage microsecond/millisecond timers (`StageTimings`) track `detect`, `warp`, `cells`, `recognize`, and `interpret`

---

## Slide 5 — Stage 1: Spatial Filtering & Adaptive Binarization
### Handling Uneven Illumination (`src/ops/`, `src/vision/binarize.rs`)

- **Hand-Written Convolution:** Separable 1D box/Gaussian kernels + 4 border modes (`Zero`, `Replicate`, `Reflect`, `Wrap`)
- **BT.601 Luminance:** $Y = 0.299R + 0.587G + 0.114B$
- **Bradley/Wellner Thresholding:**
  - $\text{ink}(x,y) = \text{gray}(x,y) < \mu_{15\times 15}(x,y)\cdot(1 - 0.12)$
  - Separates dark ink from shadowed or unevenly lit paper

---

## Slide 6 — Stage 2: Dual Grid Detection
### Connected Components + Two-Pass Hough Fallback (`src/vision/grid.rs`)

1. **Primary Detector:** Largest 4-connected BFS ink component + diagonal extrema ($\min/\max(x \pm y)$)
2. **Two-Pass Hough Fallback** (for broken outer borders):
   - *Pass 1:* Sobel gradients vote into 72 coarse 5° orientation bins to isolate horizontal & vertical line families
   - *Pass 2:* Edges vote onto 1D $\rho$ histograms at each family's dominant angle, intersecting outermost lines
3. **Validation & Snapping:** 10 evenly spaced run-length line bands per axis touching the warped square edges

---

## Slide 7 — Stage 3: Perspective Homography & Inverse Warp
### Rectifying Tilted Grids (`src/vision/warp.rs`)

- Solves the 8-unknown 3×3 projective matrix $H$ ($h_{22} = 1$) from 4 corner pairs using **hand-written Gaussian elimination with partial pivoting**
- Maps destination pixels backward through $H^{-1}$ into a `450×450` square (`50×50` per cell) so no holes appear
- Reuses `dest_to_source` later to stamp solved digits back onto the tilted photo

---

## Slide 8 — Stage 4: Cell Extraction
### Clean Digit Isolation Without Eroding Strokes (`src/vision/cells.rs`)

- Crops 81 cells with a **6% margin inset**
- **Plateau-Midpoint Otsu:** Takes the midpoint of the between-class variance plateau + `MIN_CONTRAST = 40.0` guard so empty cells do not fabricate noise blobs
- **BFS Border Removal:** Drops any connected component touching the crop border (eliminating leftover grid lines cleanly) and rejects speckles ($< 2\%$ area or $< 0.04$ fill ratio)

---

## Slide 9 — Stage 5: Hybrid Template Digit Recognition
### Normalized Cross-Correlation (`src/vision/digits.rs`)

- Tight cell ink mask is aspect-ratio scaled & centered onto `40×40`
- Compared via **Normalized Cross-Correlation (NCC)** against **117 templates**:
  - 36 Bresenham stroke glyphs (`thickness = 2..=5`)
  - 81 TrueType font tiles (`Arial`, `Segoe UI`, `Calibri`, `Times New Roman`, `Georgia`, `Consolas`, `Verdana`)
- Temperature-scaled softmax (`T = 0.05`) produces per-cell confidence scores

---

## Slide 10 — Stage 6: Bit-Mask Solver & Constraint Repair
### Turning Noisy Readings Into Exact Solutions (`src/sudoku/engine.rs`, `src/pipeline.rs`)

- **Solver:** `u16` row/column/box bit-masks + naked-single propagation + MRV branching + `count_solutions(2)` uniqueness check
- **Constraint-Guided Interpretation:**
  - `Clean`: valid & uniquely solvable as-is
  - `Repaired { dropped }`: sorts clues by ascending confidence and drops the smallest 1-, 2-, or 3-cell subset that restores unique solvability
  - `Ambiguous` / `Inconsistent`: reported honestly with manual corner override in the UI

---

## Slide 11 — Evaluation & Verification Results
### Verified End-to-End Across 6 Degradation Modes

- **Suite Status:** **97 unit & integration tests passing** (`cargo test`), zero Clippy warnings
- **Evaluation Harness (`18` random generated puzzles across 6 presets):**
  - `clean`, `tilted`, `thick_border`, `broken_lines`, `broken_outer`, `noisy`
  - **Clue Accuracy:** **612 / 612 (100.0%)**
  - **Full-Grid Solve Rate:** **18 / 18 (100.0%)**
- **Live Demo Tools:** One-click **Random Example** generator in Scan & Type modes + CLI sample suite (`examples/make_samples.rs`)

---

## Slide 12 — Demo Walkthrough & Key Takeaways
### What Works & What Comes Next

- **Live Demo Flow:**
  1. Click **Generate & Solve** (or drop a photo) in the **Scan** tab
  2. Step across `Photo › Binary › Lines › Grid › Cells › Solution`
  3. Inspect repaired/low-confidence cells, edit clues or drag corners, or switch to **Type** mode
- **Takeaways:**
  - Classical vision + domain constraints (`count_solutions(2)`) beat raw per-cell classification alone
  - Strict from-scratch engineering delivers fast, transparent, dependency-light software
