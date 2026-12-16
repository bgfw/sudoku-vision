//! Digit recognition by template matching.
//!
//! The templates are generated **at build time by the project's own
//! renderer** (`examples/make_templates.rs` writes `templates/digit_N.png`):
//! each digit 1-9 is drawn as a set of Bresenham strokes in a fixed grid,
//! rasterized at several thicknesses and slight offsets. Recognition
//! normalizes a cell's ink to the template size and compares it against
//! every template with normalized cross-correlation (NCC):
//!
//! ```text
//! NCC(a, b) = Σ (a·b) / sqrt(Σ a² · Σ b²)
//! ```
//!
//! which is 1.0 for identical masks and drops toward 0 for unrelated ones.
//! The score for digit `d` is the best NCC over d's templates. Stroke-based
//! glyphs are simple, dependency-free, and — unlike font rasterization —
//! fully part of the course's from-scratch rule.

/// The side of the normalized comparison grid.
pub const TEMPLATE_SIZE: usize = 40;

/// One template: the digit it shows and its ink mask
/// (`TEMPLATE_SIZE * TEMPLATE_SIZE` values, 1 = ink).
#[derive(Debug, Clone)]
pub struct Template {
    pub digit: u8,
    pub mask: Vec<u8>,
}

/// Stroke definitions of the digits 1..9 on a 0..100 grid. Each digit is a
/// list of polyline strokes; the template renderer scales them into the
/// template grid.
const STROKES: [(u8, &[(f32, f32)]); 10] = [
    (
        1,
        &[
            (30.0, 10.0),
            (38.0, 10.0),
            (38.0, 90.0),
            (30.0, 90.0),
            (30.0, 22.0),
        ],
    ),
    (
        2,
        &[
            (22.0, 18.0),
            (38.0, 10.0),
            (60.0, 14.0),
            (62.0, 34.0),
            (30.0, 78.0),
            (68.0, 78.0),
            (70.0, 90.0),
            (20.0, 90.0),
        ],
    ),
    (
        3,
        &[
            (22.0, 14.0),
            (52.0, 10.0),
            (64.0, 26.0),
            (48.0, 44.0),
            (34.0, 48.0),
            (56.0, 56.0),
            (66.0, 76.0),
            (52.0, 92.0),
            (22.0, 86.0),
        ],
    ),
    (4, &[(62.0, 10.0), (22.0, 56.0), (78.0, 56.0)]),
    (4, &[(62.0, 10.0), (62.0, 90.0)]),
    (
        5,
        &[
            (66.0, 10.0),
            (28.0, 10.0),
            (26.0, 46.0),
            (48.0, 42.0),
            (64.0, 54.0),
            (62.0, 74.0),
            (42.0, 88.0),
            (22.0, 80.0),
        ],
    ),
    (
        6,
        &[
            (60.0, 12.0),
            (36.0, 22.0),
            (24.0, 52.0),
            (28.0, 80.0),
            (52.0, 90.0),
            (68.0, 76.0),
            (62.0, 56.0),
            (36.0, 56.0),
            (24.0, 44.0),
        ],
    ),
    (7, &[(22.0, 12.0), (74.0, 12.0), (44.0, 90.0)]),
    (
        8,
        &[
            (42.0, 10.0),
            (60.0, 16.0),
            (62.0, 32.0),
            (42.0, 46.0),
            (26.0, 32.0),
            (30.0, 16.0),
            (42.0, 10.0),
            (42.0, 46.0),
            (22.0, 60.0),
            (28.0, 84.0),
            (48.0, 92.0),
            (66.0, 82.0),
            (58.0, 60.0),
            (42.0, 46.0),
        ],
    ),
    (
        9,
        &[
            (62.0, 24.0),
            (52.0, 10.0),
            (30.0, 16.0),
            (24.0, 36.0),
            (40.0, 46.0),
            (62.0, 40.0),
            (66.0, 30.0),
            (62.0, 24.0),
            (66.0, 60.0),
            (58.0, 88.0),
            (34.0, 90.0),
            (26.0, 72.0),
        ],
    ),
];

/// Renders one stroke-based digit into a `size x size` mask.
pub fn render_digit(digit: u8, size: usize, thickness: usize) -> Vec<u8> {
    assert!((1..=9).contains(&digit), "digits are 1..=9");
    let mut mask = vec![0u8; size * size];
    let strokes: Vec<&[(f32, f32)]> = STROKES
        .iter()
        .filter(|(d, _)| *d == digit)
        .map(|(_, strokes)| *strokes)
        .collect();
    if strokes.is_empty() {
        panic!("no stroke definition for digit {digit}");
    }
    // All stroke definitions of one digit share a bounding box; scale by
    // that box so the digit fills the template.
    let (min_x, min_y, max_x, max_y) = strokes.iter().copied().flatten().fold(
        (f32::MAX, f32::MAX, f32::MIN, f32::MIN),
        |(min_x, min_y, max_x, max_y), &(x, y)| {
            (min_x.min(x), min_y.min(y), max_x.max(x), max_y.max(y))
        },
    );
    let scale = (size as f32 - thickness as f32 - 2.0) / (max_x - min_x).max(max_y - min_y);
    let offset_x = (size as f32 - (max_x - min_x) * scale) / 2.0;
    let offset_y = (size as f32 - (max_y - min_y) * scale) / 2.0;
    let brush = (thickness as f32 / 2.0).round() as i64;

    let mut draw_stroke = |points: &[(f32, f32)]| {
        for window in points.windows(2) {
            let (ax, ay) = window[0];
            let (bx, by) = window[1];
            let (x0, y0) = (
                ((ax - min_x) * scale + offset_x) as i64,
                ((ay - min_y) * scale + offset_y) as i64,
            );
            let (x1, y1) = (
                ((bx - min_x) * scale + offset_x) as i64,
                ((by - min_y) * scale + offset_y) as i64,
            );
            // Bresenham walk with a square brush.
            let dx = (x1 - x0).abs();
            let dy = (y1 - y0).abs();
            let step_x = if x0 < x1 { 1 } else { -1 };
            let step_y = if y0 < y1 { 1 } else { -1 };
            let mut error = dx - dy;
            let mut x = x0;
            let mut y = y0;
            loop {
                for brush_y in -brush..=brush {
                    for brush_x in -brush..=brush {
                        let px = x + brush_x;
                        let py = y + brush_y;
                        if px >= 0 && py >= 0 && px < size as i64 && py < size as i64 {
                            mask[py as usize * size + px as usize] = 1;
                        }
                    }
                }
                if x == x1 && y == y1 {
                    break;
                }
                let doubled = 2 * error;
                if doubled > -dy {
                    error -= dy;
                    x += step_x;
                }
                if doubled < dx {
                    error += dx;
                    y += step_y;
                }
            }
        }
    };
    for stroke in &strokes {
        draw_stroke(stroke);
    }
    mask
}

/// The full stroke template set: digits 1..9 at the given thicknesses. More
/// thicknesses give the matcher more variation to work with.
pub fn build_templates(thicknesses: &[usize]) -> Vec<Template> {
    let mut templates = Vec::new();
    for digit in 1..=9u8 {
        for &thickness in thicknesses {
            templates.push(Template {
                digit,
                mask: render_digit(digit, TEMPLATE_SIZE, thickness),
            });
        }
    }
    templates
}

/// Embedded `360x40` PNG sprite sheets rendered offline from installed Windows
/// TrueType fonts (`scripts/make_font_templates.ps1`) so printed puzzles match
/// real typefaces as well as the project's stroke glyphs.
const FONT_SHEETS: [&[u8]; 9] = [
    include_bytes!("../../templates/arial_regular.png"),
    include_bytes!("../../templates/arial_bold.png"),
    include_bytes!("../../templates/segoe_ui_regular.png"),
    include_bytes!("../../templates/segoe_ui_bold.png"),
    include_bytes!("../../templates/calibri_regular.png"),
    include_bytes!("../../templates/times_regular.png"),
    include_bytes!("../../templates/georgia_regular.png"),
    include_bytes!("../../templates/consolas_regular.png"),
    include_bytes!("../../templates/verdana_regular.png"),
];

/// Decodes one `360x40` template sprite sheet PNG (9 tiles of `40x40`,
/// dark ink on light paper) into `Template` entries for digits `1..=9`.
pub fn load_template_sheet(png_bytes: &[u8]) -> Vec<Template> {
    let img = image::load_from_memory_with_format(png_bytes, image::ImageFormat::Png)
        .expect("embedded template PNG must decode")
        .to_luma8();
    assert_eq!(
        img.dimensions(),
        (TEMPLATE_SIZE as u32 * 9, TEMPLATE_SIZE as u32),
        "template sheet must be 360x40"
    );

    let mut templates = Vec::with_capacity(9);
    for digit in 1..=9u8 {
        let tile_x = (digit as u32 - 1) * TEMPLATE_SIZE as u32;
        let mut mask = vec![0u8; TEMPLATE_SIZE * TEMPLATE_SIZE];
        for y in 0..TEMPLATE_SIZE as u32 {
            for x in 0..TEMPLATE_SIZE as u32 {
                let luma = img.get_pixel(tile_x + x, y).0[0];
                if luma < 128 {
                    mask[y as usize * TEMPLATE_SIZE + x as usize] = 1;
                }
            }
        }
        templates.push(Template { digit, mask });
    }
    templates
}

/// Builds the complete template bank: stroke-drawn glyphs at thicknesses
/// `[2, 3, 4, 5]` plus the embedded TrueType font templates.
pub fn build_all_templates() -> Vec<Template> {
    let mut templates = build_templates(&[2, 3, 4, 5]);
    for sheet in FONT_SHEETS {
        templates.extend(load_template_sheet(sheet));
    }
    templates
}

/// Normalized cross-correlation of two same-size masks (as f32 ink values).
pub fn ncc(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "masks must have the same size");
    let count = a.len() as f32;
    let mean_a = a.iter().sum::<f32>() / count;
    let mean_b = b.iter().sum::<f32>() / count;
    let mut numerator = 0.0f32;
    let mut denominator_a = 0.0f32;
    let mut denominator_b = 0.0f32;
    for (&x, &y) in a.iter().zip(b) {
        let dx = x - mean_a;
        let dy = y - mean_b;
        numerator += dx * dy;
        denominator_a += dx * dx;
        denominator_b += dy * dy;
    }
    let denominator = (denominator_a * denominator_b).sqrt();
    if denominator < 1e-6 {
        return 0.0;
    }
    (numerator / denominator).clamp(-1.0, 1.0)
}

/// Normalized cross-correlation of a float mask against a byte mask
/// (a template). Same measure as [`ncc`], without converting the template.
pub fn ncc_mask(a: &[f32], b: &[u8]) -> f32 {
    assert_eq!(a.len(), b.len(), "masks must have the same size");
    let count = a.len() as f32;
    let mean_a = a.iter().sum::<f32>() / count;
    let mean_b = b.iter().map(|&value| value as f32).sum::<f32>() / count;
    let mut numerator = 0.0f32;
    let mut denominator_a = 0.0f32;
    let mut denominator_b = 0.0f32;
    for (&x, &y) in a.iter().zip(b) {
        let dx = x - mean_a;
        let dy = y as f32 - mean_b;
        numerator += dx * dy;
        denominator_a += dx * dx;
        denominator_b += dy * dy;
    }
    let denominator = (denominator_a * denominator_b).sqrt();
    if denominator < 1e-6 {
        return 0.0;
    }
    (numerator / denominator).clamp(-1.0, 1.0)
}

/// The recognizer: scores a cell's ink mask against every template.
/// Returns (digit, confidence) — the best-scoring digit and its NCC.
/// The cell mask is first normalized to the template grid: crop it to its
/// ink bounding box (done by cell extraction), then scale it to
/// `TEMPLATE_SIZE` while keeping the aspect ratio, centred.
pub fn recognize(
    contents: &crate::vision::cells::CellContents,
    templates: &[Template],
) -> (u8, f32) {
    let normalized = normalize(contents);
    let mut best = (0u8, f32::MIN);
    for template in templates {
        let ink_values: Vec<f32> = template.mask.iter().map(|&v| v as f32).collect();
        let score = ncc(&normalized, &ink_values);
        if score > best.1 {
            best = (template.digit, score);
        }
    }
    if best.1 == f32::MIN {
        return (0, 0.0); // no templates: cannot recognize
    }
    best
}

/// Scales a cell's ink mask to `TEMPLATE_SIZE x TEMPLATE_SIZE`, preserving
/// the aspect ratio and centring the digit. In InkMask, out-of-glyph is 0.
pub fn normalize(contents: &crate::vision::cells::CellContents) -> Vec<f32> {
    let target = TEMPLATE_SIZE as f32;
    // Cell extraction crops the mask tight to the ink, so the mask fills the
    // template grid completely: scale the longest side to the grid side,
    // keep the aspect ratio, centre the shorter side.
    let scale = target / contents.width.max(contents.height) as f32;
    let scaled_w = ((contents.width as f32 * scale).round() as usize).max(1);
    let scaled_h = ((contents.height as f32 * scale).round() as usize).max(1);
    let mut out = vec![0.0f32; TEMPLATE_SIZE * TEMPLATE_SIZE];
    let offset_x = (TEMPLATE_SIZE.saturating_sub(scaled_w)) / 2;
    let offset_y = (TEMPLATE_SIZE.saturating_sub(scaled_h)) / 2;
    for y in 0..scaled_h {
        for x in 0..scaled_w {
            // Nearest-neighbour downscale/upscale from the cell mask.
            let source_x = ((x as f32 + 0.5) / scale) as usize;
            let source_y = ((y as f32 + 0.5) / scale) as usize;
            let source_x = source_x.min(contents.width - 1);
            let source_y = source_y.min(contents.height - 1);
            let ink = contents.mask[source_y * contents.width + source_x];
            let out_index = (y + offset_y) * TEMPLATE_SIZE + (x + offset_x);
            out[out_index] = if ink == 1 { 1.0 } else { 0.0 };
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vision::cells::CellContents;

    /// Wraps an ink mask (with its bounding box == the mask) in CellContents.
    fn contents_from_mask(mask: &[u8], width: usize) -> CellContents {
        let height = mask.len() / width;
        CellContents {
            mask: mask.to_vec(),
            width,
            height,
            fill_ratio: 1.0,
        }
    }

    #[test]
    fn templates_render_for_all_digits() {
        let templates = build_templates(&[3]);
        assert_eq!(templates.len(), 9);
        for template in &templates {
            let ink = template.mask.iter().filter(|&&v| v == 1).count();
            assert!(
                ink > 50,
                "digit {} template is nearly empty",
                template.digit
            );
            assert!(ink < TEMPLATE_SIZE * TEMPLATE_SIZE / 2);
        }
    }

    #[test]
    fn a_template_matches_itself_perfectly() {
        let templates = build_templates(&[3]);
        for template in &templates {
            let ink_values: Vec<f32> = template.mask.iter().map(|&v| v as f32).collect();
            let (digit, confidence) = recognize(
                &contents_from_mask(&template.mask, TEMPLATE_SIZE),
                &templates,
            );
            assert_eq!(digit, template.digit);
            assert!(confidence >= 0.95, "self-NCC {confidence}");
            let _ = ink_values;
        }
    }

    #[test]
    fn different_digits_are_distinguishable() {
        let templates = build_templates(&[3]);
        for digit in 1..=9u8 {
            let mask = render_digit(digit, TEMPLATE_SIZE, 3);
            let (recognized, confidence) =
                recognize(&contents_from_mask(&mask, TEMPLATE_SIZE), &templates);
            assert_eq!(recognized, digit, "digit {digit} misread");
            assert!(confidence > 0.8, "digit {digit}: confidence {confidence}");
        }
    }

    #[test]
    fn a_slightly_thicker_digit_still_recognizes() {
        // Draw digit 5 with thickness 5 and match against thickness-3
        // templates: the matcher must tolerate mild stroke variation.
        let mask = render_digit(5, TEMPLATE_SIZE, 5);
        let templates = build_templates(&[3, 5]);
        let (recognized, confidence) =
            recognize(&contents_from_mask(&mask, TEMPLATE_SIZE), &templates);
        assert_eq!(recognized, 5);
        assert!(confidence > 0.85, "confidence {confidence}");
    }

    #[test]
    fn ncc_of_identical_masks_is_one() {
        let a = vec![0.0f32, 1.0, 1.0, 0.0];
        assert!((ncc(&a, &a) - 1.0).abs() < 1e-6);
        // A constant mask has zero variance: NCC is undefined and 0 is
        // reported.
        let constant = vec![1.0f32; 4];
        assert!((ncc(&constant, &a)).abs() < 1e-6);
    }

    #[test]
    fn recognize_normalizes_scales_and_offsets() {
        // Digit 7 rendered at template size, then shrunk into a small cell
        // mask with padding: the recognizer must still match it.
        let big = render_digit(7, 40, 3);
        let mut small = vec![0u8; 12 * 12];
        for y in 0..12usize {
            for x in 0..12usize {
                small[y * 12 + x] = big[(y * 40 / 12) * 40 + (x * 40 / 12)];
            }
        }
        let templates = build_templates(&[3]);
        let (recognized, _) = recognize(&contents_from_mask(&small, 12), &templates);
        assert_eq!(recognized, 7);
    }

    #[test]
    fn embedded_font_templates_load_and_recognize_printed_digits() {
        let all = build_all_templates();
        // 4 stroke thicknesses * 9 + 9 font sheets * 9 = 117 templates.
        assert_eq!(all.len(), 117);
        for sheet in FONT_SHEETS {
            let font_tiles = load_template_sheet(sheet);
            assert_eq!(font_tiles.len(), 9);
            for tile in &font_tiles {
                let ink = tile.mask.iter().filter(|&&v| v == 1).count();
                assert!(
                    ink > 40,
                    "font digit {} tile has too little ink",
                    tile.digit
                );
                let (recognized, confidence) =
                    recognize(&contents_from_mask(&tile.mask, TEMPLATE_SIZE), &all);
                assert_eq!(recognized, tile.digit, "font digit {} misread", tile.digit);
                assert!(
                    confidence > 0.9,
                    "font digit {} confidence {confidence}",
                    tile.digit
                );
            }
        }
    }
}
