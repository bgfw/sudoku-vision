# HANDOFF — Sudoku Vision (give this file + the repo folder to the next AI)

Read this first. It explains what we are building, the exact current state,
and what is left. Everything stated here was verified against the code on
2026-11-30.

---

## 1. What we are building

**Sudoku Vision** — a local web app, written in Rust, for a university course
("Fundamentals of Image Processing"). The user uploads a **photo of a sudoku
puzzle**; the app finds the grid in the photo, reads the digits, solves the
puzzle, and draws the solution back onto the photo. It also has a Type tab
(type a puzzle with the keyboard, solve it instantly).

**The course rule (non-negotiable):** every image-processing algorithm is
written from scratch — adaptive thresholding, connected components, Hough
voting, perspective warp, template matching, the sudoku solver. External
crates are allowed ONLY for: decoding/encoding images (`image`), the web
server (`axum`/`tokio`/`tower-http`), seeded random numbers (`rand`),
serialization (`serde`), errors (`thiserror`/`anyhow`). Do NOT add OpenCV,
APIs to vision libraries, font rasterizers, or ML crates.

**Scope decisions the user made:** printed digits only (no handwriting); no
ML — template matching with stroke-drawn glyphs; dark Tailwind v4 UI with a
**stage strip** as the main navigation (Photo › Binary › Lines › Grid ›
Cells › Solution) because the user wants to show each processing step in a
demo. The user found the previous UI "plain and generic" with "weak image
display" — the design intent is: dark theme, amber accent, big imagery.

**The degradation model taught in the course** and reflected in the pipeline:
`g = h ∗ f + n` — the app simulates degradations (blur, noise, broken lines)
to generate test photos with ground truth, then inverts them.

## 2. Where things are

- Repo: `C:\Users\x0a\.zcode\workspace\default\sudoku-vision` (git `main`).
- Commits: `8a5ec39` = Milestones 5-6 (last green state, 80 tests passing).
- **Uncommitted work in the working tree** = Milestone 7, which is
  **half-finished: `cargo build` currently fails with 11 errors, all in
  `src/api.rs`** (details in §5). Nothing else is broken.
- Old previous project: `../restore-lab` — unrelated, do not touch.
- Run the app: `cargo run --release` then open http://localhost:3000
  (binds to 127.0.0.1 only).
- Tests: `cargo test` · Lint: `cargo clippy --all-targets` · Format:
  `cargo fmt`.
- Tailwind: edit `web/input.css` / classes in `web/index.html` + `web/app.js`,
  then `npm run build:css` (output `web/output.css` is committed, so
  `cargo run` alone serves the app; `node_modules/` is git-ignored).

## 3. Module map (what each file does)

| File | Lines | What it is | State |
| --- | --- | --- | --- |
| `src/sudoku/engine.rs` | 634 | Board, backtracking solver with bit-mask candidates + naked-single propagation, solution counting (uniqueness), puzzle generator | ✅ done, tested |
| `src/image_buf.rs` | 377 | `FloatImage` (planes of f32, 0-255 scale), PNG/JPEG decode+encode, Otsu-agnostic downscale | ✅ done |
| `src/ops/convolve.rs` | 328 | True convolution (kernel flipped 180°), separable convolution, 4 border modes (Zero/Replicate/Reflect/Wrap) | ✅ done |
| `src/ops/kernels.rs` | 151 | box, Gaussian kernels (1D/2D) | ✅ done |
| `src/ops/spatial.rs` | 156 | mean/Gaussian/median filters | ✅ done |
| `src/vision/binarize.rs` | 148 | Adaptive thresholding (Bradley/Wellner): ink = darker than local mean × (1−t); `to_gray` | ✅ done |
| `src/vision/grid.rs` | 681 | Grid detection: largest connected component + diagonal-extreme corners, scored; **two-pass Hough fallback** (coarse 5° vote, then sharp 1-D rho histogram at the family's dominant angle); validation by projection peaks (10 line bands per axis, evenly spaced, touching the edges); greedy border snap (`snap_grid`) | ✅ done |
| `src/vision/warp.rs` | 271 | Perspective warp: homography from 4 point pairs (Gaussian elimination), inverse-mapped sampling; `dest_to_source` map used by the overlay; `draw_line_quad` | ✅ done |
| `src/vision/cells.rs` | 395 | 81 cells with 6% inset, per-cell Otsu (plateau-midpoint fix), connected-component labelling drops border-touching fragments, speckle rejection (≥2% of cell area), Otsu contrast check rejects noise-only cells | ✅ done |
| `src/vision/digits.rs` | 424 | Stroke-based digit glyphs 1-9 (Bresenham), template rendering, NCC (`ncc`, `ncc_mask`), normalize (tight cell mask → 40×40 grid), `recognize` | ⚠️ works, but only tested against its own glyphs (see §6) |
| `src/vision/render.rs` | 316 | Synthetic puzzle-photo generator with exact ground truth: tilt, border thickness, gap-only broken lines, noise, digits drawn via the glyphs; `RenderOptions` builder | ✅ done |
| `src/vision/overlay.rs` | 188 | Solution overlay: amber grid outline + green solved digits stamped through the perspective | ✅ written, untested |
| `src/vision/stages.rs` | 136 | Stage-strip images: `binary_stage`, `lines_stage` (amber lines), `cells_stage` (green/amber cell frames); `fill_rect`, `frame_rect`, `as_rgb` | ✅ written, tested |
| `src/pipeline.rs` | 547 | The pipeline: `run(photo, corners_override) -> Result<PipelineOutput, RunError>`; recognition score vectors (softmax over NCC); constraint-guided interpretation; unit tests for the interpretation | ✅ rewritten, compiles |
| `src/vision/overlay.rs` test + `stages.rs` tests | — | unit tests | ✅ |
| **`src/api.rs`** | 337 | axum router + handlers. **BROKEN** — see §5 | ❌ fix first |
| **`tests/pipeline_tests.rs`** | 348 | Integration tests for the pipeline. **BROKEN** — uses the old `run(&image)` signature and old field names | ❌ fix second |
| `tests/api.rs` | 232 | Router tests (health, page, solve-text) | ✅ |
| `tests/vision_tests.rs` | 183 | End-to-end vision: clean/tilted/thick/broken-outer photos resolve to 10 line bands | ✅ |
| `web/` | — | Tailwind v4 UI: dark theme, Type tab works; **Scan tab is a placeholder** | ⚠️ M7 |

`Cargo.toml` deps: axum 0.8 (multipart), tokio, tower-http (trace), image 0.25
(jpeg+png only), serde/serde_json, thiserror, anyhow, rand 0.9, base64.

## 4. The pipeline (how a photo becomes a solution)

```
photo (grayscale)
  │ adaptive threshold (window 15, tolerance 0.12)      [binarize.rs]
  ▼
ink mask ── largest connected component ── diagonal-extreme corners
  │            └─ fallback: two-pass Hough (36 phi bins → 1-D rho at the
  │               dominant angle per family) + greedy border snap
  ▼
quad corners (validated: 10 line bands per axis, evenly spaced, touching
  │            the square edges — score arbitrates candidates)
  ▼
warp to 450×450 top-down square                      [warp.rs]
  │ split into 81 cells, 6% inset, per-cell Otsu,
  │  components drop border-touching fragments,
  │  speckle rejected (<2% of cell area),
  │  contrast check rejects noise-only cells
  ▼
digit masks ── normalize to 40×40 ── NCC vs stroke-glyph templates
  │                                    (thicknesses 2,3,4,5)
  ▼
score vector per cell (softmax over best NCC per digit)
  │
  ▼
interpretation [pipeline.rs]:
  1. raw argmax reading valid + unique?  → Clean, solve
  2. else drop the 1 / 2 / 3 least-confident readings (combinations of the
     least-confident pool), each drop must yield a unique-solution sudoku
  3. else → Ambiguous (clues valid but several solutions) or Inconsistent
  ▼
solution → overlay drawn back onto the photo (green solved digits,
  amber outline) through the inverse perspective
```

Key constants (grid.rs): `BINARIZE_WINDOW = 15`, `BINARIZE_TOLERANCE = 0.12`,
`WARPED_SIZE = 450`.

## 5. Exact current state and the immediate next steps

`cargo build` fails with **11 errors, all in `src/api.rs`**: the
`/api/solve` handler (lines ~200-267) was written against the OLD pipeline
API. Meanwhile `src/pipeline.rs` was rewritten and now exposes:

```rust
pub fn run(photo: &FloatImage, corners_override: Option<GridQuad>)
    -> Result<PipelineOutput, RunError>;
// RunError::NoGrid — "no sudoku grid was found in the photo"
// PipelineOutput fields: photo, corners: GridQuad, grid_score, binary,
//   lines, warped, cells_view, recognized: [u8;81], clue_board: [u8;81],
//   confidences: [f32;81], interpretation: Interpretation (serde-tagged),
//   solution: Option<Board>, overlay_image: FloatImage (RGB), timing
```

### Step 1 — fix `src/api.rs` (this makes everything compile)

The `solve` handler (lines ~200-267) must be rewritten:

- `decode_upload` returns `image::RgbImage` — convert with
  `FloatImage::from_rgb8(&rgb)` before calling the pipeline (the pipeline
  works on `FloatImage`; `use crate::image_buf::FloatImage;` exists).
- Call `crate::pipeline::run(&image, None)` and unwrap the `Result`
  (`RunError::NoGrid` → 422 Unprocessable Entity with a JSON error body).
- Encode `output.overlay_image` as RGB PNG (3 planes) and
  `output.warped` as grayscale PNG (plane 0). There are working `to_rgb` /
  `to_gray` closures in the handler already; the gray one needs
  `*gray.get_pixel_mut(x, y) = image::Luma([...])` (assignment deref).
- `ApiError` is missing the `internal` constructor — add it
  (`StatusCode::INTERNAL_SERVER_ERROR`), it is used by the handler.
- Response JSON (already defined as `SolveResponse`): `overlay` (base64),
  `warped` (base64), `recognized` + `board` + `solution` in 81-char
  notation, `confidences` (81 floats), `interpretation` (Debug string of
  the enum), `timing` (StageTimings, Clone+Serialize), `time_ms`.
- `MultipartError` is imported (`extract::multipart::MultipartRejection` ✓);
  `multipart_error` helper exists at the bottom of the file.

Also: `use crate::pipeline;` at the top is currently unused — the rewrite
uses it.

### Step 2 — fix `tests/pipeline_tests.rs`

Update to the new API: `pipeline::run(&rendered.image, None)?` and the
renamed fields (`board` → `clue_board` for the pre-solve reading; the
solution lives in `output.solution: Option<Board>`; `interpretation` is now
an enum with `Clean / Repaired { dropped } / Ambiguous / Inconsistent`).
There is a debug helper `debug_hough_families` and `#[ignore]` helpers in
`tests/pipeline_tests.rs` and `src/vision/grid.rs` — keep or delete, they
are not part of the suite. Also delete the temporary `eprintln!`
diagnostics in `tests/vision_tests.rs` (search "recognized grid").

Add one router-level test: POST a rendered puzzle PNG to `/api/solve`
(multipart, field name `image`), assert 200 + the solution string parses as
a valid solved sudoku.

### Step 3 — wire the Scan tab in the web UI

`web/index.html` has the Scan panel as a placeholder (stage strip chips,
dimmed) and `web/app.js` has `setMode` with three tabs (Scan locked, Type
working, About). Implement:

1. Drop zone in the Scan panel accepts the photo (drag-drop + click, like
   the old restore-lab app.js did) and POSTs it to `/api/solve` as
   multipart `image`.
2. Render the response: `overlay` as the main image; the stage strip
   switches the big viewer between `photo` (the original), `binary`,
   `lines`, `warped` (Grid), `cells_view` (Cells), `overlay` (Solution).
   Store the photo separately: the response has no original — use the
   local object URL of the uploaded file.
3. Show `recognized` and `board` as editable 9×9 grids (reuse the Type
   tab's grid renderer), the solution badges (unique / repaired-N /
   inconsistent), and the timing line.
4. If `interpretation` is inconsistent, show the message and offer manual
   corner adjustment: draw the 4 detected `corners` on the photo as
   draggable handles; on release, re-POST with `corners` as JSON
   `[[x,y],[x,y],[x,y],[x,y]]` in **original photo pixels** (the pipeline's
   `corners_override`). Keep this minimal — draggable handles with plain
   absolutely-positioned divs over the image.
5. `npm run build:css`, then verify in the browser: drop
   `samples/`-style photo → stages → solution.

### Step 4 — sample photos + verification

Add `examples/make_samples.rs`: renders 4-6 synthetic puzzle photos with
`vision::render` (clean, tilted, thick border, broken lines, broken outer
border, noisy) using puzzles from `Board::generate_puzzle`, writes them to
`samples/`, and prints the ground-truth grids. Then verify the whole flow in
the browser with those photos.

### Step 5 — Milestone 8

- Eval harness: run the pipeline over the samples, print clue accuracy,
  grid accuracy, timings (an `#[ignore]` test with `--nocapture` is fine).
- README.md (current README is from milestone 1 and stale), REPORT.md.
- Presentation: ~12 slides per the plan (the old restore-lab REPORT.md
  shows the expected format).

## 6. Known gap to be honest about

Digit recognition has only been tested against the project's own
stroke-drawn glyphs. The approved plan wanted templates rendered from
**fonts installed on the PC** (PowerShell + System.Drawing, committed as
PNGs) so real newspaper/printout digits match. That was never done. Until
it is, real photos may read poorly. Options, in order of effort:
(a) render the existing stroke glyphs at more thicknesses/scales/noise,
(b) generate templates from installed TrueType fonts offline,
(c) accept the limitation and document it. Do (b) if there is time — the
matcher (`ncc_mask`) already works, only the template set changes.

## 7. Conventions and gotchas (learned the hard way — respect them)

- **From-scratch rule**: no vision/OCR/ML crates. Only image I/O, web
  server, rand, serde, errors.
- **Windows exe lock**: stop the running server (`taskkill //F //IM
  sudoku_vision-*.exe` also kills stray hung test executables) before
  `cargo build`/`test`, or you get "Access is denied (os error 5)".
- **Bash heredocs corrupt large patch scripts** in this environment. Write
  patch scripts to a file with the Write tool and run them
  (`python script.py`), or use the Edit tool.
- `#[cfg(test)]` code in `src/` is NOT compiled for integration tests
  (tests/ compile the lib without `cfg(test)`). Debug `eprintln!` in lib
  code must be unconditional to show up in integration-test runs.
- The tests module in `grid.rs` needs `use super::*;` (it was accidentally
  deleted once by a patch and restored).
- `Board::to_string()` (Display) prints row newlines; the 81-char constants
  in tests are single-line — compare after stripping `\n`, or use
  `Board::parse`.
- Otsu on a strictly bimodal crop has a constant between-class variance
  across the whole valley: the argmax plateau spans both modes, so take the
  plateau MIDPOINT, not its edge (an edge threshold sits ON a mode).
- Blank cells must be forced to 0 in the recognized board. Never argmax an
  all-zero score vector — with equal scores `max_by` returns the last
  digit, which manufactured phantom 9s in every empty cell.
- The solver's uniqueness counting (`count_solutions(2)`) needs
  naked-single propagation; without it, near-minimal puzzles hang the
  search for minutes. It is implemented — do not remove it.
- A "deadly pattern" test fixture (2×2 rectangle `a,b / b,a`) yields
  exactly 2 solutions only if its four cells live in exactly two boxes;
  spread over four boxes every cell is forced and the puzzle stays unique.
- The renderer's broken borders are gap-only (two half segments). Fully
  missing outer borders make the grid undetectable by position
  extrapolation; gapped ones break the ring (forcing the Hough fallback)
  while staying visible — the realistic case.
- cargo clippy is part of the workflow: after every milestone,
  `cargo fmt && cargo clippy --all-targets` must be clean, then commit.
  The repo-local git identity is a placeholder
  (`sudoku-vision` / `sudoku-vision@local`) — the user sets their real one
  before publishing to GitHub.
- The user wants progress explained in plain language: say what was built,
  what concept it demonstrates, and what was verified — no jargon dumps.

## 8. Done-criteria already met (for the report)

- Median-style milestone checks from the plan: grid detection resolves
  clean, tilted-noisy, thick-border broken-line, and broken-outer-border
  photos to exactly 10 line bands per axis (5 tests in
  `tests/vision_tests.rs`).
- Solver: reference puzzle solved exactly; uniqueness counting verified
  (deadly pattern → exactly 2 solutions).
- Cells: a drawn block is extracted from exactly the right cell of 81.
- Recognition: all 9 glyphs recognized through the full path; digit 5 with
  thickness 5 matches thickness-3 templates (robustness).
- Interpretation unit tests: clean reading solved as-is; 1 and 2 misread
  digits repaired (the solver recovers the true digits); ambiguous and
  hopeless readings reported honestly.
- Pipeline: ≥95% cell accuracy on a clean sample, ≥90% clue accuracy on
  tilted noisy samples (3 seeds), plus the interpretation result.
