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
    pub corners: crate::vision::warp::Quad,
}

/// Renders one puzzle photo.
///
/// - `tilt`: how strongly the page is tilted (0 = perfectly frontal). The
///   grid corners are pushed inward/outward by this factor around the centre.
/// - `border_thickness`: the outer border's half-thickness (2-3 = thick).
/// - `broken_lines`: probability (0-1) that an interior line segment is
///   dropped or has a gap.
/// - `noise_sigma`: additive Gaussian noise on the photo.
pub fn render_puzzle(
    width: u32,
    height: u32,
    tilt: f32,
    border_thickness: f32,
    broken_lines: f32,
    noise_sigma: f32,
    seed: u64,
) -> RenderedPuzzle {
    assert!(
        (0.0..=1.0).contains(&broken_lines),
        "broken_lines must be 0..1"
    );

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

    // The grid: a square of `grid_size` px centred on the page, corners
    // pushed around by `tilt` (a simple perspective-like distortion of the
    // four corners; the renderer draws straight lines between them, so the
    // ground truth stays exact).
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
    let mut corners: [(f32, f32); 4] = [
        (centre.0 - half_width, centre.1 - half_height), // TL
        (centre.0 + half_width, centre.1 - half_height), // TR
        (centre.0 + half_width, centre.1 + half_height), // BR
        (centre.0 - half_width, centre.1 + half_height), // BL
    ];
    for corner in &mut corners {
        corner.0 = centre.0 + (corner.0 - centre.0) * (1.0 + tilt);
        corner.1 = centre.1 + (corner.1 - centre.1) * (1.0 + tilt * 0.6);
    }

    // Grid lines: 10 horizontal, 10 vertical (the outer border 2-3x thicker).
    let mut rng = StdRng::seed_from_u64(seed);
    let mut draw_segment =
        |image: &mut FloatImage, start: (f32, f32), end: (f32, f32), outer: bool| {
            if !outer && rng.random::<f32>() < broken_lines {
                return; // a broken line: the whole interior segment is missing
            }
            let thickness = if outer {
                border_thickness * 2.0
            } else {
                border_thickness.max(1.0)
            };
            if !outer && broken_lines > 0.0 && rng.random::<f32>() < broken_lines * 2.0 {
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
        let x = corners[0].0 + (corners[1].0 - corners[0].0) * fraction;
        let x_end = corners[3].0 + (corners[2].0 - corners[3].0) * fraction;
        let y_top = corners[0].1 + (corners[1].1 - corners[0].1) * fraction;
        let y_bottom = corners[3].1 + (corners[2].1 - corners[3].1) * fraction;
        let outer = index == 0 || index == 9;
        draw_segment(&mut image, (x, y_top), (x_end, y_bottom), outer);

        let y = corners[0].1 + (corners[3].1 - corners[0].1) * fraction;
        let y_end = corners[1].1 + (corners[2].1 - corners[1].1) * fraction;
        let x_left = corners[0].0 + (corners[3].0 - corners[0].0) * fraction;
        let x_right = corners[1].0 + (corners[2].0 - corners[1].0) * fraction;
        let outer = index == 0 || index == 9;
        draw_segment(&mut image, (x_left, y), (x_right, y_end), outer);
    }

    // Additive Gaussian noise (Box-Muller, as in the degradation module).
    if noise_sigma > 0.0 {
        let mut noise_rng = StdRng::seed_from_u64(seed ^ 0xFFFF);
        let mut standard_normal = || {
            let u1 = noise_rng.random::<f32>().max(f32::EPSILON);
            let u2 = noise_rng.random::<f32>();
            (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
        };
        for index in 0..(width * height) as usize {
            let value = (image.plane(0)[index] + noise_sigma * standard_normal()).clamp(0.0, 255.0);
            image.plane_mut(0)[index] = value;
        }
    }

    RenderedPuzzle {
        image,
        corners: [
            (corners[0].0, corners[0].1),
            (corners[1].0, corners[1].1),
            (corners[2].0, corners[2].1),
            (corners[3].0, corners[3].1),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rendered_puzzle_has_ink_where_the_border_is() {
        let rendered = render_puzzle(320, 320, 0.0, 1.0, 0.0, 0.0, 1);
        let (row, column) = (
            rendered.corners[0].1.round() as u32,
            rendered.corners[0].0.round() as u32,
        );
        // The top-left corner itself is ink (black).
        assert!(
            rendered.image.get(column, row, 0) < 100.0,
            "corner pixel is not ink: {}",
            rendered.image.get(column, row, 0)
        );
        // The page background is bright.
        assert!(
            rendered.image.get(page_centre(320), 40, 0) > 150.0,
            "page background too dark"
        );
    }

    fn page_centre(width: u32) -> u32 {
        width / 2
    }
}
