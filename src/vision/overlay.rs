//! Draws the solution back onto the photo: the detected grid outline in
//! amber, and the solved digits stamped into the cells the solver filled
//! (clues stay as printed), in green.
//!
//! The overlay digits are the same stroke glyphs as the templates. Each is
//! laid out in warped space (where cells are exact squares) and mapped back
//! through the perspective, so it lands inside its cell on the photo.

use crate::image_buf::FloatImage;
use crate::vision::digits::render_digit;
use crate::vision::grid::GridQuad;
use crate::vision::warp::{dest_to_source, draw_line_quad};

/// Glyph grid the templates are rendered at.
const GLYPH_SIZE: usize = 40;
/// Fraction of a cell the glyph covers.
const GLYPH_FILL: f32 = 0.7;

/// What to draw: the solved cells, as (row, column, digit).
pub struct Overlay {
    pub solved_cells: Vec<(usize, usize, u8)>,
}

/// Draws the overlay onto a copy of the photo (RGB) and returns it.
///
/// - `corners`: the detected grid quad (TL/TR/BR/BL) in photo pixels.
/// - `warped_size`: the side of the square the pipeline warped to.
/// - `clue_board`: the clues (0 = empty); cells with a clue are left alone.
pub fn draw_overlay(
    photo: &FloatImage,
    corners: &GridQuad,
    warped_size: u32,
    overlay: &Overlay,
    clue_board: &[u8; 81],
) -> FloatImage {
    assert_eq!(photo.channel_count(), 3, "the overlay photo must be RGB");
    let mut image = photo.clone();
    let to_source = dest_to_source(corners, warped_size);

    // Grid outline: the quad's four edges, amber.
    for index in 0..4 {
        draw_line_quad(
            &mut image,
            corners[index],
            corners[(index + 1) % 4],
            2.0,
            (255.0, 180.0, 0.0),
        );
    }

    // Photo pixels per warped pixel: the grid's mean edge length in the
    // photo over the warped side.
    let edge = |a: (f32, f32), b: (f32, f32)| ((a.0 - b.0).powi(2) + (a.1 - b.1).powi(2)).sqrt();
    let perimeter = edge(corners[0], corners[1])
        + edge(corners[1], corners[2])
        + edge(corners[2], corners[3])
        + edge(corners[3], corners[0]);
    let pixels_per_warped = perimeter / (4.0 * warped_size as f32);

    // Solved digits, green.
    let cell = warped_size as f32 / 9.0;
    let glyph_span = cell * GLYPH_FILL;
    // One glyph pixel covers this many photo pixels; the stamp is a square
    // of that side so neighbouring stamps always touch.
    let stamp_side = (glyph_span / GLYPH_SIZE as f32 * pixels_per_warped)
        .ceil()
        .max(1.0) as i64;
    let inset = (cell - glyph_span) / 2.0;
    for &(row, column, digit) in &overlay.solved_cells {
        if clue_board[row * 9 + column] != 0 {
            continue; // a clue: the photo already shows the digit
        }
        let glyph = render_digit(digit, GLYPH_SIZE, 3);
        let scale = glyph_span / GLYPH_SIZE as f32;
        for (glyph_index, &ink) in glyph.iter().enumerate() {
            if ink != 1 {
                continue;
            }
            let warped_x = column as f32 * cell + inset + (glyph_index % GLYPH_SIZE) as f32 * scale;
            let warped_y = row as f32 * cell + inset + (glyph_index / GLYPH_SIZE) as f32 * scale;
            let (source_x, source_y) = to_source(warped_x as f64, warped_y as f64);
            stamp(
                &mut image,
                source_x,
                source_y,
                stamp_side,
                (40.0, 200.0, 80.0),
            );
        }
    }
    image
}

/// Stamps a `side x side` square centred on (x, y), clipped to the image.
fn stamp(image: &mut FloatImage, x: f64, y: f64, side: i64, colour: (f32, f32, f32)) {
    let half = side / 2;
    let (cx, cy) = (x.round() as i64, y.round() as i64);
    let (width, height) = (image.width() as i64, image.height() as i64);
    for dy in -half..=(side - 1 - half) {
        let py = cy + dy;
        if py < 0 || py >= height {
            continue;
        }
        for dx in -half..=(side - 1 - half) {
            let px = cx + dx;
            if px < 0 || px >= width {
                continue;
            }
            let (px, py) = (px as u32, py as u32);
            image.set(px, py, 0, colour.0);
            image.set(px, py, 1, colour.1);
            image.set(px, py, 2, colour.2);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vision::render::{RenderOptions, render_puzzle};
    use crate::vision::stages::as_rgb;

    /// An RGB photo of a frontal grid (300 px wide, at 90..390).
    fn photo() -> (FloatImage, GridQuad) {
        let rendered = render_puzzle(480, 480, &RenderOptions::new().seed(5));
        (as_rgb(&rendered.image), rendered.corners)
    }

    #[test]
    fn the_outline_is_drawn_along_the_grid_edges() {
        let (photo, corners) = photo();
        let overlay = Overlay {
            solved_cells: Vec::new(),
        };
        let result = draw_overlay(&photo, &corners, 450, &overlay, &[0u8; 81]);
        // The middle of the top edge is amber now.
        let (x, y) = (
            ((corners[0].0 + corners[1].0) / 2.0).round() as u32,
            corners[0].1.round() as u32,
        );
        assert_eq!(
            (
                result.get(x, y, 0),
                result.get(x, y, 1),
                result.get(x, y, 2)
            ),
            (255.0, 180.0, 0.0)
        );
    }

    #[test]
    fn solved_digits_land_inside_their_cells_and_clues_are_left_alone() {
        let (photo, corners) = photo();
        let mut clue_board = [0u8; 81];
        clue_board[0] = 5;
        let overlay = Overlay {
            solved_cells: vec![(4, 4, 3), (0, 0, 7)],
        };
        let result = draw_overlay(&photo, &corners, 450, &overlay, &clue_board);

        // The grid is 300 px (90..390) for 9 cells (~33.3 px each), so cell
        // (4, 4) starts at 90 + 4 * 33.3 = 223, and (4, 3) at (190, 223).
        let green_in = |x0: u32, y0: u32| {
            let mut count = 0;
            for y in y0 + 2..y0 + 31 {
                for x in x0 + 2..x0 + 31 {
                    if result.get(x, y, 1) > 150.0 && result.get(x, y, 0) < 100.0 {
                        count += 1;
                    }
                }
            }
            count
        };
        assert!(
            green_in(223, 223) > 30,
            "the solved digit must be drawn in its cell"
        );
        assert_eq!(
            green_in(190, 223),
            0,
            "nothing may spill into the next cell"
        );

        // (0, 0) is a clue cell: nothing is drawn for it there.
        assert_eq!(green_in(92, 92), 0, "clue cells stay untouched");
    }

    #[test]
    #[should_panic(expected = "RGB")]
    fn a_grayscale_photo_is_rejected() {
        let (photo, corners) = photo();
        let mut gray = FloatImage::new(photo.width(), photo.height(), 1);
        gray.plane_mut(0).copy_from_slice(photo.plane(0));
        let _ = draw_overlay(
            &gray,
            &corners,
            450,
            &Overlay {
                solved_cells: Vec::new(),
            },
            &[0; 81],
        );
    }
}
