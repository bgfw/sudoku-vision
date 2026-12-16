//! Perspective correction: maps the four corners of the puzzle in the photo
//! to a square top-down view.
//!
//! Given four point pairs, the mapping is a 3x3 homography `H` with
//! `(x', y', w') ~ H · (x, y, 1)`. The eight unknowns are solved once from
//! the four correspondences with hand-written Gaussian elimination, then
//! every destination pixel is mapped **backwards** through `H⁻¹` and sampled
//! from the source — the standard inverse-warp, which cannot leave holes.

/// Four points, in the order: top-left, top-right, bottom-right, bottom-left.
pub type Quad = [(f32, f32); 4];

use crate::image_buf::FloatImage;

/// A 3x3 row-major matrix.
type Matrix3x3 = [[f64; 3]; 3];

/// Solves `H` (row-major, 9 entries, h22 = 1 fixed) from four point pairs
/// `(source -> destination)` with Gaussian elimination and partial pivoting.
/// Returns `None` when the quad is degenerate (coincident or collinear points).
fn try_homography_from_quad(source: &Quad, destination: &Quad) -> Option<Matrix3x3> {
    if source.iter().any(|p| !p.0.is_finite() || !p.1.is_finite())
        || destination
            .iter()
            .any(|p| !p.0.is_finite() || !p.1.is_finite())
    {
        return None;
    }
    let mut a = [[0.0f64; 8]; 8];
    let mut b = [0.0f64; 8];
    for (index, (&source_x, &destination)) in source.iter().zip(destination.iter()).enumerate() {
        let (x, y) = (source_x.0 as f64, source_x.1 as f64);
        let (u, v) = (destination.0 as f64, destination.1 as f64);
        a[2 * index] = [x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y];
        b[2 * index] = u;
        a[2 * index + 1] = [0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y];
        b[2 * index + 1] = v;
    }
    let h = solve_linear_system(&a, &b)?;
    Some([[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1.0]])
}

/// Solves `H` (row-major, 9 entries, h22 = 1 fixed) from four point pairs
/// `(source -> destination)` with Gaussian elimination and partial pivoting.
fn homography_from_quad(source: &Quad, destination: &Quad) -> Matrix3x3 {
    try_homography_from_quad(source, destination)
        .expect("degenerate quad: the four source points must not coincide")
}

/// Returns `true` when `corners` has finite coordinates, spans positive area,
/// and defines a well-conditioned homography in both directions.
pub fn is_valid_quad(corners: &Quad) -> bool {
    let square: Quad = [(0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0)];
    let mut area = 0.0f64;
    for i in 0..4 {
        let a = corners[i];
        let b = corners[(i + 1) % 4];
        if !a.0.is_finite() || !a.1.is_finite() {
            return false;
        }
        area += (a.0 as f64) * (b.1 as f64) - (b.0 as f64) * (a.1 as f64);
    }
    if area.abs() * 0.5 < 1.0 {
        return false;
    }
    try_homography_from_quad(&square, corners).is_some()
        && try_homography_from_quad(corners, &square).is_some()
}

/// Gaussian elimination with partial pivoting on an 8x8 system.
fn solve_linear_system(a: &[[f64; 8]; 8], b: &[f64; 8]) -> Option<[f64; 8]> {
    let mut a = *a;
    let mut b = *b;
    for column in 0..8 {
        // Pivot: the largest absolute value in this column, at or below `column`.
        let pivot_row = (column..8)
            .into_iter()
            .max_by(|&i, &j| a[i][column].abs().total_cmp(&a[j][column].abs()))
            .unwrap();
        if a[pivot_row][column].abs() < 1e-10 {
            return None; // singular
        }
        a.swap(column, pivot_row);
        b.swap(column, pivot_row);
        for row in (column + 1)..8 {
            let factor = a[row][column] / a[column][column];
            for k in column..8 {
                a[row][k] -= factor * a[column][k];
            }
            b[row] -= factor * b[column];
        }
    }
    // Back substitution.
    let mut h = [0.0f64; 8];
    for row in (0..8).rev() {
        let mut sum = b[row];
        for k in (row + 1)..8 {
            sum -= a[row][k] * h[k];
        }
        h[row] = sum / a[row][row];
    }
    Some(h)
}

/// Applies `H` to a point.
fn apply(matrix: &Matrix3x3, x: f64, y: f64) -> (f64, f64) {
    let w = matrix[2][0] * x + matrix[2][1] * y + matrix[2][2];
    (
        (matrix[0][0] * x + matrix[0][1] * y + matrix[0][2]) / w,
        (matrix[1][0] * x + matrix[1][1] * y + matrix[1][2]) / w,
    )
}

/// Draws a line between two photo points with the given thickness and
/// colour (RGB for 3-channel images; the first channel only for grayscale).
pub fn draw_line_quad(
    image: &mut FloatImage,
    start: (f32, f32),
    end: (f32, f32),
    thickness: f32,
    colour: (f32, f32, f32),
) {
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
                    let index = (py as u32 * image.width() + px as u32) as usize;
                    if image.channel_count() == 3 {
                        image.plane_mut(0)[index] = colour.0;
                        image.plane_mut(1)[index] = colour.1;
                        image.plane_mut(2)[index] = colour.2;
                    } else {
                        image.plane_mut(0)[index] = colour.0;
                    }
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

/// The destination -> source position map for a quad warped into a
/// `size x size` view. Corner refinement uses it to map detected line
/// positions in the warped image back into the photo.
pub fn dest_to_source(corners: &Quad, size: u32) -> impl Fn(f64, f64) -> (f64, f64) + '_ {
    let destination: Quad = [
        (0.0, 0.0),
        ((size - 1) as f32, 0.0),
        ((size - 1) as f32, (size - 1) as f32),
        (0.0, (size - 1) as f32),
    ];
    let matrix = homography_from_quad(&destination, corners);
    move |x: f64, y: f64| apply(&matrix, x, y)
}

/// Warps the quad in `source` (its four corners, TL/TR/BR/BL order) into a
/// `size x size` top-down view. Pixels are sampled with nearest-neighbour —
/// the downstream stages threshold their own inputs, so smoothing gains
/// nothing here.
pub fn warp_to_square(source: &FloatImage, corners: &Quad, size: u32) -> FloatImage {
    let destination: Quad = [
        (0.0, 0.0),
        ((size - 1) as f32, 0.0),
        ((size - 1) as f32, (size - 1) as f32),
        (0.0, (size - 1) as f32),
    ];
    // The forward map destination -> source is what we actually need; build
    // it by mapping the destination quad onto the source corners.
    let matrix = homography_from_quad(&destination, corners);

    let mut out = FloatImage::new(size, size, source.channel_count());
    // Pixels outside the photo are paper, not ink: a white background keeps
    // the binarized warp free of phantom ink bands at the edges (and lets
    // the projection score punish quads that hang off the photo).
    for channel in 0..out.channel_count() {
        out.plane_mut(channel).fill(255.0);
    }
    for y in 0..size {
        for x in 0..size {
            let (sx, sy) = apply(&matrix, x as f64, y as f64);
            let source_x = sx.round();
            let source_y = sy.round();
            if source_x < 0.0
                || source_y < 0.0
                || source_x >= source.width() as f64
                || source_y >= source.height() as f64
            {
                continue; // outside the photo: stays black
            }
            for channel in 0..source.channel_count() {
                out.plane_mut(channel)[(y * size + x) as usize] = source.plane(channel)
                    [(source_y as u32 * source.width() + source_x as u32) as usize];
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image_buf::FloatImage;

    /// One bright pixel in a sea of black, for mapping checks.
    fn dot_at(width: u32, height: u32, x: u32, y: u32) -> FloatImage {
        let mut image = FloatImage::new(width, height, 1);
        image.set(x, y, 0, 255.0);
        image
    }

    fn brightest(image: &FloatImage) -> (usize, usize) {
        let plane = image.plane(0);
        let mut best = (0usize, 0usize);
        let mut best_value = f32::MIN;
        for (index, &value) in plane.iter().enumerate() {
            if value > best_value {
                best_value = value;
                best = (
                    index / image.width() as usize,
                    index % image.width() as usize,
                );
            }
        }
        best
    }

    #[test]
    fn identity_warp_keeps_the_dot_in_place() {
        let source = dot_at(32, 32, 10, 6);
        let corners: Quad = [(0.0, 0.0), (31.0, 0.0), (31.0, 31.0), (0.0, 31.0)];
        let warped = warp_to_square(&source, &corners, 32);
        assert_eq!(brightest(&warped), (6, 10));
    }

    #[test]
    fn affine_warp_scales_the_coordinates() {
        // The source's own corners (0,0),(31,0),(31,31),(0,31) map onto a
        // 64x64 destination square: a 2x zoom. The dot at source (10, 6)
        // must land at destination (20, 12).
        let source = dot_at(32, 32, 10, 6);
        let corners: Quad = [(0.0, 0.0), (31.0, 0.0), (31.0, 31.0), (0.0, 31.0)];
        let warped = warp_to_square(&source, &corners, 64);
        assert_eq!(brightest(&warped), (12, 20));
    }

    #[test]
    fn perspective_warp_maps_the_corners_exactly() {
        // A source quad with a strong tilt: its corners must land exactly on
        // the destination square's corners.
        let corners: Quad = [(3.0, 2.0), (28.0, 6.0), (26.0, 27.0), (1.0, 24.0)];
        let mut source = FloatImage::new(32, 32, 1);
        for &(x, y) in &corners {
            source.set(x.round() as u32, y.round() as u32, 0, 255.0);
        }
        let warped = warp_to_square(&source, &corners, 32);
        for (index, &(x, y)) in [(0, 0), (31, 0), (31, 31), (0, 31)].iter().enumerate() {
            let value = warped.plane(0)[(y * 32 + x) as usize];
            assert!(
                value > 200.0,
                "corner {index} at ({x}, {y}) is dark: {value}"
            );
        }
    }

    #[test]
    #[should_panic(expected = "degenerate")]
    fn singular_system_is_reported() {
        // Four identical source points cannot define a homography.
        let quad: Quad = [(1.0, 1.0); 4];
        let destination: Quad = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)];
        let _ = homography_from_quad(&quad, &destination);
    }
}
