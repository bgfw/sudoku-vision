//! Finding the puzzle grid in a photo: corners, quad, and validation.
//!
//! The primary detector is the classic contour approach, hardened: the ink
//! mask's largest connected component is the grid (its lines are all joined
//! by the outer border), and the component's corners are recovered as the
//! extreme points along the four diagonals. Milestone 3 adds the Hough-line
//! fallback for photos where the component approach fails.

use crate::vision::binarize::InkMask;
use crate::vision::warp::Quad;

/// Four points in TL/TR/BR/BL order — re-exported for the pipeline.
pub type GridQuad = Quad;

/// One candidate grid: corners plus a quality score (higher = more certain).
#[derive(Debug, Clone)]
pub struct GridCandidate {
    pub corners: GridQuad,
    /// 0..1: how grid-like the candidate looks (area coverage and squareness).
    pub score: f32,
}

/// Finds the puzzle grid in an ink mask.
///
/// `photo_area` is the total pixel count, used to reject components that are
/// too small to be a puzzle.
pub fn find_grid(mask: &InkMask, width: usize, height: usize) -> Option<GridCandidate> {
    let component = largest_component(mask, width, height)?;
    let corners = quad_from_component(&component, width, height)?;
    let score = score_quad(&corners, width, height);
    if score <= 0.0 {
        return None;
    }
    Some(GridCandidate { corners, score })
}

/// One pixel of a connected component.
#[derive(Debug, Clone, Copy)]
struct Pixel {
    x: u32,
    y: u32,
}

/// Flood-fills (iterative BFS, no recursion) the largest 4-connected ink
/// component and returns its pixels.
fn largest_component(mask: &InkMask, width: usize, height: usize) -> Option<Vec<Pixel>> {
    let mut visited = vec![false; width * height];
    let mut best: Option<Vec<Pixel>> = None;

    for start in 0..width * height {
        if mask[start] == 0 || visited[start] {
            continue;
        }
        // BFS from this pixel.
        let mut component = Vec::new();
        let mut queue = vec![start];
        visited[start] = true;
        while let Some(index) = queue.pop() {
            component.push(Pixel {
                x: (index % width) as u32,
                y: (index / width) as u32,
            });
            let x = index % width;
            let y = index / width;
            for neighbour in neighbours(x, y, width, height) {
                let neighbour_index = neighbour.1 * width + neighbour.0;
                if mask[neighbour_index] == 1 && !visited[neighbour_index] {
                    visited[neighbour_index] = true;
                    queue.push(neighbour_index);
                }
            }
        }
        if best
            .as_ref()
            .is_none_or(|current| component.len() > current.len())
        {
            best = Some(component);
        }
    }
    best.filter(|component| !component.is_empty())
}

/// The four 4-connected neighbours inside the image bounds.
fn neighbours(
    x: usize,
    y: usize,
    width: usize,
    height: usize,
) -> impl Iterator<Item = (usize, usize)> {
    [
        (x.wrapping_sub(1), y),
        (x + 1, y),
        (x, y.wrapping_sub(1)),
        (x, y + 1),
    ]
    .into_iter()
    .filter(move |&(nx, ny)| nx < width && ny < height)
}

/// Recovers the quad corners from a component: the pixels that maximize and
/// minimize the diagonal sums (x + y) and differences (x − y). For a convex
/// quad these are exactly its four corners, in a robust and order-independent
/// way.
fn quad_from_component(component: &[Pixel], width: usize, height: usize) -> Option<GridQuad> {
    if component.len() < width * height / 400 {
        return None; // too small to be a grid: 0.25% of the photo
    }

    let mut top_left = (component[0], f32::MAX); // minimal x + y
    let mut bottom_right = (component[0], f32::MIN); // maximal x + y
    let mut top_right = (component[0], f32::MIN); // maximal x - y
    let mut bottom_left = (component[0], f32::MAX); // minimal x - y

    for &pixel in component {
        let (x, y) = (pixel.x as f32, pixel.y as f32);
        let diagonal_sum = x + y;
        let diagonal_difference = x - y;
        if diagonal_sum < top_left.1 {
            top_left = (pixel, diagonal_sum);
        }
        if diagonal_sum > bottom_right.1 {
            bottom_right = (pixel, diagonal_sum);
        }
        if diagonal_difference > top_right.1 {
            top_right = (pixel, diagonal_difference);
        }
        if diagonal_difference < bottom_left.1 {
            bottom_left = (pixel, diagonal_difference);
        }
    }

    let quad: GridQuad = [
        (top_left.0.x as f32, top_left.0.y as f32),
        (top_right.0.x as f32, top_right.0.y as f32),
        (bottom_right.0.x as f32, bottom_right.0.y as f32),
        (bottom_left.0.x as f32, bottom_left.0.y as f32),
    ];
    Some(quad)
}

/// Scores a quad 0..1 by how grid-like it is: its area must cover a
/// meaningful share of the photo, and it must be reasonably convex (the four
/// corners ordered around the shape, area positive).
fn score_quad(corners: &GridQuad, width: usize, height: usize) -> f32 {
    let area = polygon_area(corners);
    let photo_area = (width * height) as f32;
    let coverage = area / photo_area;
    if !(0.05..=0.9).contains(&coverage) {
        return 0.0; // implausible for a photographed puzzle
    }
    // Convexity: every corner must be strictly on its side of the opposite
    // edge; a folded or degenerate quad scores 0.
    for index in 0..4 {
        let previous = corners[(index + 3) % 4];
        let current = corners[index];
        let next = corners[(index + 1) % 4];
        let cross = (current.0 - previous.0) * (next.1 - previous.1)
            - (current.1 - previous.1) * (next.0 - previous.0);
        if cross <= 0.0 {
            return 0.0; // reflex or degenerate corner
        }
    }
    (coverage * 4.0).min(1.0)
}

/// The shoelace area of a polygon.
fn polygon_area(corners: &GridQuad) -> f32 {
    let mut total = 0.0;
    for index in 0..4 {
        let current = corners[index];
        let next = corners[(index + 1) % 4];
        total += current.0 * next.1 - next.0 * current.1;
    }
    (total / 2.0).abs()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mask_from(image: &crate::image_buf::FloatImage) -> InkMask {
        image
            .plane(0)
            .iter()
            .map(|&value| if value < 128.0 { 1 } else { 0 })
            .collect()
    }

    /// An 80x80 mask with a filled rectangle from (10, 12) to (69, 67) —
    /// the stand-in for a frontal puzzle grid.
    fn rectangle_mask() -> (InkMask, usize, usize) {
        let width = 80;
        let height = 80;
        let mut mask = vec![0u8; width * height];
        for y in 12..68 {
            for x in 10..70 {
                mask[y * width + x] = 1;
            }
        }
        (mask, width, height)
    }

    #[test]
    fn finds_the_corners_of_a_frontal_rectangle() {
        let (mask, width, height) = rectangle_mask();
        let candidate = find_grid(&mask, width, height).unwrap();
        let corners = candidate.corners;
        // Tolerance of 2 px around the truth.
        assert!((corners[0].0 - 10.0).abs() <= 2.0 && (corners[0].1 - 12.0).abs() <= 2.0);
        assert!((corners[2].0 - 69.0).abs() <= 2.0 && (corners[2].1 - 67.0).abs() <= 2.0);
        assert!(candidate.score > 0.3);
    }

    #[test]
    fn empty_mask_finds_nothing() {
        let mask = vec![0u8; 100 * 100];
        assert!(find_grid(&mask, 100, 100).is_none());
    }

    #[test]
    fn a_tiny_speck_is_rejected() {
        let mut mask = vec![0u8; 100 * 100];
        for y in 0..3 {
            for x in 0..3 {
                mask[y * 100 + x] = 1;
            }
        }
        assert!(find_grid(&mask, 100, 100).is_none());
    }

    #[test]
    fn a_folded_quad_scores_zero() {
        // Corners ordered so the polygon folds over itself.
        let corners: GridQuad = [(0.0, 0.0), (80.0, 80.0), (80.0, 0.0), (0.0, 80.0)];
        assert!(score_quad(&corners, 100, 100) == 0.0);
    }

    #[test]
    fn a_plausible_quad_scores_positive() {
        let corners: GridQuad = [(10.0, 10.0), (70.0, 10.0), (70.0, 70.0), (10.0, 70.0)];
        assert!(score_quad(&corners, 100, 100) > 0.0);
    }
}
