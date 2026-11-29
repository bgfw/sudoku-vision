//! Renders synthetic sudoku-puzzle photos with **known ground truth**.
//!
//! Real benchmarks of sudoku photos with per-cell labels do not exist, so the
//! project generates its own: a puzzle grid drawn onto a page, optionally
//! tilted with a perspective transform, on a textured background, with thick
//! or broken borders. Because the renderer draws the grid itself, the true
//! corner positions are known exactly, and the vision stages can be scored
//! against them in tests.
//!
//! Drawing primitives (lines with thickness, Bresenham's line algorithm) are
//! hand-written — no drawing library.

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use crate::image_buf::FloatImage;
use crate::vision::warp::Quad;

/// Draws a line from `start` to `end` with the given half-thickness, ink on
/// the given plane. Bresenham's integer walk for the spine, plus a square
/// brush for the thickness.
pub fn draw_line(image: &mut FloatImage, start: (f32, f32), end: (f32, f32), thickness: f32) {
    let (x0, y0) = (start.0.round() as i64, start.1.round() as i64);
    let (x1, y1) = (end.0.round() as i64, end.1.round() as i64);
    let brush = (thickness / 2.0).round() as i64;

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
                if px >= 0 && py >= 0 && px < image.width() as i64 && py < image.height() as i64 {
                    image.set(px as u32, py as u32, 0, 0.0); // ink is black
                }
            }
        }
        if x == x1 && y == y1 {
            break;
        }
        let doubled_error = 2 * error;
        if doubled_error > -dy {
            error -= dy;
            x += step_x;
        }
        if doubled_error < dx {
            error += dx;
            y += step_y;
        }
    }
}

/// A drawn puzzle: the photo and the true corners of its grid.
pub struct RenderedPuzzle {
    pub image: FloatImage,
    /// The grid's four corners in the photo, TL/TR/BR/BL.
    pub corners: Quad,
}

/// Knobs of the synthetic photo generator. Defaults produce a clean frontal
/// photo with a thin intact grid and no noise.
#[derive(Debug, Clone)]
pub struct RenderOptions {
    /// How strongly the grid quad is pushed out of square (0 = frontal).
    pub tilt: f32,
    /// Half-thickness of the interior grid lines; the outer border is 2x.
    pub border_thickness: f32,
    /// Probability that an interior line segment is dropped or gapped.
    pub broken_lines: f32,
    /// Probability that a segment of the OUTER border is dropped. With a
    /// broken outer border the grid is no longer one connected component,
    /// which is what forces the Hough fallback.
    pub broken_outer: f32,
    /// Additive Gaussian noise on the photo.
    pub noise_sigma: f32,
    /// Seed for the reproducible random generator.
    pub seed: u64,
    /// Digits to draw into the grid: (row 0-8, column 0-8, digit 1-9), drawn
    /// as the project's stroke-based glyphs for the recognition stage.
    pub digits: Vec<(usize, usize, u8)>,
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self {
            tilt: 0.0,
            border_thickness: 1.5,
            broken_lines: 0.0,
            broken_outer: 0.0,
            noise_sigma: 0.0,
            seed: 1,
            digits: Vec::new(),
        }
    }
}

impl RenderOptions {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn tilt(mut self, tilt: f32) -> Self {
        self.tilt = tilt;
        self
    }

    pub fn border_thickness(mut self, thickness: f32) -> Self {
        self.border_thickness = thickness;
        self
    }

    pub fn broken_lines(mut self, probability: f32) -> Self {
        self.broken_lines = probability;
        self
    }

    pub fn broken_outer(mut self, probability: f32) -> Self {
        self.broken_outer = probability;
        self
    }

    pub fn noise_sigma(mut self, sigma: f32) -> Self {
        self.noise_sigma = sigma;
        self
    }

    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    pub fn digits(mut self, digits: Vec<(usize, usize, u8)>) -> Self {
        self.digits = digits;
        self
    }
}

/// Renders one puzzle photo with the given options.
pub fn render_puzzle(width: u32, height: u32, options: &RenderOptions) -> RenderedPuzzle {
    // The page: a bright rectangle with a mild vertical gradient, on a darker
    // textured background.
    let mut image = FloatImage::new(width, height, 1);
    let page_left = width / 8;
    let page_right = width * 7 / 8;
    let page_top = height / 8;
    let page_bottom = height * 7 / 8;
    for y in 0..height {
        for x in 0..width {
            let on_page = x >= page_left && x < page_right && y >= page_top && y < page_bottom;
            let value = if on_page {
                235.0 - 20.0 * (y - page_top) as f32 / (page_bottom - page_top) as f32
            } else {
                95.0 + 12.0 * ((x + y) % 7) as f32 // textured background
            };
            image.set(x, y, 0, value);
        }
    }

    // The grid: a square of grid pixels centred on the page, corners pushed
    // around by `tilt` (the renderer draws straight lines between the corners,
    // so the ground truth stays exact).
    let margin = width / 16;
    let grid_left = page_left + margin;
    let grid_right = page_right - margin;
    let grid_top = page_top + margin;
    let grid_bottom = page_bottom - margin;
    let centre = (
        (grid_left + grid_right) as f32 / 2.0,
        (grid_top + grid_bottom) as f32 / 2.0,
    );
    let half_width = (grid_right - grid_left) as f32 / 2.0;
    let half_height = (grid_bottom - grid_top) as f32 / 2.0;
    let mut corners: Quad = [
        (centre.0 - half_width, centre.1 - half_height), // TL
        (centre.0 + half_width, centre.1 - half_height), // TR
        (centre.0 + half_width, centre.1 + half_height), // BR
        (centre.0 - half_width, centre.1 + half_height), // BL
    ];
    for corner in &mut corners {
        corner.0 = centre.0 + (corner.0 - centre.0) * (1.0 + options.tilt);
        corner.1 = centre.1 + (corner.1 - centre.1) * (1.0 + options.tilt * 0.6);
    }

    // Grid lines: 10 horizontal, 10 vertical (the outer border 2x thicker).
    let mut rng = StdRng::seed_from_u64(options.seed);
    let broken_inner = options.broken_lines;
    let broken_outer = options.broken_outer;

    let draw_segment = |image: &mut FloatImage,
                        start: (f32, f32),
                        end: (f32, f32),
                        outer: bool,
                        rng: &mut StdRng| {
        let broken_probability = if outer { broken_outer } else { broken_inner };
        // Broken segments become GAPPED (two half segments) — interior and
        // outer alike. A fully missing segment would not be a realistic
        // degradation (faint photocopies still show the line), and keeping
        // the line visible is what lets the projection validate the grid.
        let thickness = if outer {
            options.border_thickness * 2.0
        } else {
            options.border_thickness.max(1.0)
        };
        if broken_probability > 0.0 && rng.random::<f32>() < broken_probability * 2.0 {
            // A gap in the middle third of the segment.
            let mid = ((start.0 + end.0) / 2.0, (start.1 + end.1) / 2.0);
            let third = ((end.0 - start.0) / 6.0, (end.1 - start.1) / 6.0);
            draw_line(image, start, (mid.0 - third.0, mid.1 - third.1), thickness);
            draw_line(image, (mid.0 + third.0, mid.1 + third.1), end, thickness);
            return;
        }
        draw_line(image, start, end, thickness);
    };

    for index in 0..10 {
        let fraction = index as f32 / 9.0;
        let outer = index == 0 || index == 9;
        // Vertical line `index`: from the top edge to the bottom edge.
        let x = corners[0].0 + (corners[1].0 - corners[0].0) * fraction;
        let x_end = corners[3].0 + (corners[2].0 - corners[3].0) * fraction;
        let y_top = corners[0].1 + (corners[1].1 - corners[0].1) * fraction;
        let y_bottom = corners[3].1 + (corners[2].1 - corners[3].1) * fraction;
        draw_segment(&mut image, (x, y_top), (x_end, y_bottom), outer, &mut rng);

        // Horizontal line `index`: from the left edge to the right edge.
        let y = corners[0].1 + (corners[3].1 - corners[0].1) * fraction;
        let y_end = corners[1].1 + (corners[2].1 - corners[1].1) * fraction;
        let x_left = corners[0].0 + (corners[3].0 - corners[0].0) * fraction;
        let x_right = corners[1].0 + (corners[2].0 - corners[1].0) * fraction;
        draw_segment(&mut image, (x_left, y), (x_right, y_end), outer, &mut rng);
    }

    // Additive Gaussian noise (Box-Muller, from the seeded generator).
    if options.noise_sigma > 0.0 {
        let mut noise_rng = StdRng::seed_from_u64(options.seed ^ 0xFFFF);
        let mut standard_normal = || {
            let u1 = noise_rng.random::<f32>().max(f32::EPSILON);
            let u2 = noise_rng.random::<f32>();
            (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
        };
        for index in 0..(width * height) as usize {
            let value =
                (image.plane(0)[index] + options.noise_sigma * standard_normal()).clamp(0.0, 255.0);
            image.plane_mut(0)[index] = value;
        }
    }

    // Digits: drawn via the stroke-based glyph renderer, dark ink, centred
    // in each cell. Glyphs come from vision::digits::render_digit.
    if !options.digits.is_empty() {
        let grid_left = corners[0].0;
        let grid_top = corners[0].1;
        let cell_width = ((corners[1].0 - corners[0].0) + (corners[2].0 - corners[3].0)) / 18.0;
        let cell_height = ((corners[3].1 - corners[0].1) + (corners[2].1 - corners[1].1)) / 18.0;
        for &(row, column, digit) in &options.digits {
            let glyph = crate::vision::digits::render_digit(digit, 40, 3);
            // Centre the glyph in the cell: start at the centre minus 35%
            // of the cell (the glyph is scaled to 70% of the cell), so it
            // stays fully inside the cell and never spills into a neighbour.
            let centre_x = grid_left + cell_width * (column as f32 + 0.5);
            let centre_y = grid_top + cell_height * (row as f32 + 0.5);
            let base_x = centre_x - cell_width * 0.35;
            let base_y = centre_y - cell_height * 0.35;
            #[allow(clippy::needless_range_loop)]
            for glyph_index in 0..(40 * 40) {
                if glyph[glyph_index] == 1 {
                    let glyph_x = glyph_index % 40;
                    let glyph_y = glyph_index / 40;
                    let target_x = (base_x + glyph_x as f32 * cell_width * 0.7 / 40.0) as u32;
                    let target_y = (base_y + glyph_y as f32 * cell_height * 0.7 / 40.0) as u32;
                    if target_x < width && target_y < height {
                        image.set(target_x, target_y, 0, 25.0);
                    }
                }
            }
        }
    }

    RenderedPuzzle { image, corners }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rendered_puzzle_has_ink_where_the_border_is() {
        let rendered = render_puzzle(320, 320, &RenderOptions::new().seed(1));
        let corner = rendered.corners[0];
        let (column, row) = (corner.0.round() as u32, corner.1.round() as u32);
        assert!(
            rendered.image.get(column, row, 0) < 100.0,
            "corner pixel is not ink: {}",
            rendered.image.get(column, row, 0)
        );
        // The page background is bright.
        assert!(
            rendered.image.get(160, 40, 0) > 150.0,
            "page background too dark"
        );
    }

    #[test]
    fn options_follow_the_builders() {
        let options = RenderOptions::new().tilt(0.2).border_thickness(3.0).seed(5);
        assert_eq!(options.tilt, 0.2);
        assert_eq!(options.border_thickness, 3.0);
        assert_eq!(options.seed, 5);
    }
}
