//! Finding the puzzle grid in a photo: corners, quad, and validation.
//!
//! The primary detector is the classic contour approach, hardened: the ink
//! mask's largest connected component is the grid (its lines are all joined
//! by the outer border), and the component's corners are recovered as the
//! extreme points along the four diagonals. Milestone 3 adds the Hough-line
//! fallback for photos where the component approach fails.

use crate::image_buf::FloatImage;
use crate::vision::binarize::{InkMask, binarize};
use crate::vision::warp::{Quad, dest_to_source, is_valid_quad, warp_to_square};

/// Neighbourhood side of the adaptive threshold, in pixels.
pub const BINARIZE_WINDOW: usize = 15;
/// Relative darkness (below the local mean) that counts as ink.
pub const BINARIZE_TOLERANCE: f32 = 0.12;
/// The side of the square every detected grid is warped to (9 cells of 50 px).
pub const WARPED_SIZE: u32 = 450;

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
    if !(0.04..=0.99).contains(&coverage) {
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

/// Detects the grid line bands `(rows, columns)` in a warped square grid.
/// Tries the standard [`BINARIZE_TOLERANCE`] first, and falls back to a lower
/// tolerance when interior cell borders are faint (e.g. light-gray CSS lines
/// in web screenshots).
pub fn warped_line_bands(warped: &FloatImage) -> (Vec<usize>, Vec<usize>) {
    let size = warped.width() as usize;
    let mask = binarize(warped, BINARIZE_WINDOW, BINARIZE_TOLERANCE);
    let rows = line_band_positions(&mask, size, true);
    let cols = line_band_positions(&mask, size, false);
    if rows.len() == 10 && cols.len() == 10 {
        return (rows, cols);
    }
    let soft_mask = binarize(warped, BINARIZE_WINDOW, 0.06);
    let soft_rows = line_band_positions(&soft_mask, size, true);
    let soft_cols = line_band_positions(&soft_mask, size, false);
    if soft_rows.len().min(10) + soft_cols.len().min(10) > rows.len().min(10) + cols.len().min(10) {
        (soft_rows, soft_cols)
    } else {
        (rows, cols)
    }
}

/// Validates a candidate grid by warping the photo and measuring the ink
/// projections: a correct warp shows exactly ten line bands per axis. The
/// score is 0..1 (10 bands = 1.0) and doubles as the candidate ranking.
/// When all ten bands appear on both axes, the returned refinement holds
/// the corrected corners: the outermost band centres mapped back into the
/// photo.
pub fn peak_validation(
    photo: &FloatImage,
    corners: &GridQuad,
    size: u32,
) -> (f32, Option<GridQuad>) {
    if !is_valid_quad(corners) {
        return (0.0, None);
    }
    let warped = warp_to_square(photo, corners, size);
    let (row_peaks, column_peaks) = warped_line_bands(&warped);

    // Beyond counting the bands, they must be EVENLY spaced: the correct
    // warp puts the ten lines at multiples of size/9. A quad shifted by one
    // cell can also produce ten bands, but unevenly spaced — the regularity
    // factor (0..1) punishes that, so the score can arbitrate the snap.
    let regularity = |positions: &[usize]| -> f32 {
        if positions.len() < 3 {
            return 0.5;
        }
        let ideal = size as f32 / 9.0;
        let mut deviation = 0.0;
        for window in positions.windows(2) {
            let gap = (window[1] - window[0]) as f32;
            deviation += (gap - ideal).abs();
        }
        let mean_deviation = deviation / (positions.len() - 1) as f32;
        (1.0 - mean_deviation / ideal).clamp(0.0, 1.0)
    };
    // The outer border lines must touch the warped square's edges. An inset
    // interpretation (a snap gone one cell too far, with the true border now
    // an interior line) is also evenly spaced — but its first band no longer
    // sits at the edge, which this factor punishes.
    let edge_touch = |positions: &[usize]| -> f32 {
        if positions.len() < 2 {
            return 0.5;
        }
        let first_ok = (positions[0] as f32) < size as f32 / 40.0;
        let last_ok = (positions[positions.len() - 1] as f32) > size as f32 * 39.0 / 40.0;
        if first_ok && last_ok { 1.0 } else { 0.5 }
    };
    let score = (row_peaks.len().min(10) as f32 / 10.0)
        * (column_peaks.len().min(10) as f32 / 10.0)
        * regularity(&row_peaks).min(regularity(&column_peaks))
        * edge_touch(&row_peaks)
        * edge_touch(&column_peaks);
    if row_peaks.len() == 10 && column_peaks.len() == 10 {
        let to_source = dest_to_source(corners, size);
        // to_source takes (x, y): the column peak is the x coordinate.
        let refined: GridQuad = [
            to_source(column_peaks[0] as f64, row_peaks[0] as f64),
            to_source(column_peaks[9] as f64, row_peaks[0] as f64),
            to_source(column_peaks[9] as f64, row_peaks[9] as f64),
            to_source(column_peaks[0] as f64, row_peaks[9] as f64),
        ]
        .map(|(x, y)| (x as f32, y as f32));
        if is_valid_quad(&refined) {
            (1.0, Some(refined))
        } else {
            (score, None)
        }
    } else {
        (score, None)
    }
}

/// The positions of the grid LINES on one axis, by run length.
///
/// A row (or column) of the warped mask is a grid line when its longest
/// consecutive ink run spans at least a quarter of the axis. Texture and
/// speckle from the photo's dark background produce scattered ink but never
/// a long run, so they cannot fake a line; a gapped grid line (two segments)
/// still has runs of about a third of the axis and passes.
pub fn line_band_positions(mask: &InkMask, size: usize, horizontal: bool) -> Vec<usize> {
    let minimum_run = (size / 4) as u32;
    let is_line: Vec<bool> = (0..size)
        .map(|index| {
            let mut longest = 0u32;
            let mut current = 0u32;
            for step in 0..size {
                let ink = if horizontal {
                    mask[index * size + step] == 1
                } else {
                    mask[step * size + index] == 1
                };
                if ink {
                    current += 1;
                    longest = longest.max(current);
                } else {
                    current = 0;
                }
            }
            longest >= minimum_run
        })
        .collect();

    // Contiguous line rows/columns form one band; report its centre.
    let mut positions = Vec::new();
    let mut start: Option<usize> = None;
    for (index, &line) in is_line.iter().enumerate() {
        if line && start.is_none() {
            start = Some(index);
        }
        if !line && let Some(first) = start.take() {
            positions.push((first + index) / 2);
        }
    }
    if let Some(first) = start {
        positions.push((first + size) / 2);
    }
    positions
}

/// The Hough-style fallback: finds the puzzle grid even when it is not one
/// connected component (a broken outer border).
///
/// Two passes, the standard robust way:
///
/// 1. Every pixel on a strong Sobel edge votes for its gradient direction
///    `phi` (36 bins over [0, 2*pi)) and position `rho = x*cos(phi) +
///    y*sin(phi)`. Edge normals of one line point in two opposite
///    directions, which normalisation folds together. The dominant `phi` of
///    the near-vertical and the near-horizontal family gives the grid's
///    own tilt per family.
/// 2. Re-vote: with each family's dominant angle fixed, every family pixel
///    contributes to a one-dimensional `rho` histogram — long lines now
///    produce sharp peaks instead of the smear a coarse angle bin causes.
///    The peaks are clustered into line positions, missing outer border
///    lines are extrapolated, and the four border intersections are the
///    quad.
pub fn hough_quad(mask: &InkMask, width: usize, height: usize) -> Option<GridQuad> {
    // Collect the strong edges once: (x, y, phi, magnitude) with phi in
    // [0, 2*pi) and rho normalised to positive (phi shifted by pi when rho
    // would be negative — the same line, one consistent normal).
    let mut edges: Vec<(f64, f64, f64, f64)> = Vec::new();
    for y in 1..height - 1 {
        for x in 1..width - 1 {
            if mask[y * width + x] == 0 {
                continue;
            }
            // Sobel on the mask: the edges of the ink.
            let gx = -(mask[(y - 1) * width + x - 1] as i32) + mask[(y - 1) * width + x + 1] as i32
                - 2 * mask[y * width + x - 1] as i32
                + 2 * mask[y * width + x + 1] as i32
                - mask[(y + 1) * width + x - 1] as i32
                + mask[(y + 1) * width + x + 1] as i32;
            let gy = -(mask[(y - 1) * width + x - 1] as i32)
                - 2 * mask[(y - 1) * width + x] as i32
                - mask[(y - 1) * width + x + 1] as i32
                + mask[(y + 1) * width + x - 1] as i32
                + 2 * mask[(y + 1) * width + x] as i32
                + mask[(y + 1) * width + x + 1] as i32;
            let magnitude = ((gx * gx + gy * gy) as f64).sqrt();
            if magnitude < 2.0 {
                continue;
            }
            // Fold the normal so that rho = x*cos(phi) + y*sin(phi) is
            // positive: the same line, one consistent half-plane. Only phi
            // goes into the coarse histogram.
            let phi = (gy as f64).atan2(gx as f64); // (-pi, pi]
            let phi = if (x as f64) * phi.cos() + (y as f64) * phi.sin() < 0.0 {
                phi + std::f64::consts::PI
            } else {
                phi
            };
            edges.push((
                x as f64,
                y as f64,
                phi.rem_euclid(2.0 * std::f64::consts::PI),
                magnitude,
            ));
        }
    }
    if edges.is_empty() {
        return None;
    }

    // Pass 1: coarse vote to find each family's dominant angle.
    const PHI_BINS: usize = 72; // 5-degree bins over [0, 2*pi)
    let mut coarse = vec![0u64; PHI_BINS];
    for &(_, _, phi, magnitude) in &edges {
        let bin = (phi / (2.0 * std::f64::consts::PI) * PHI_BINS as f64) as usize % PHI_BINS;
        coarse[bin] += magnitude as u64;
    }
    // Near-vertical normals lie within 35 deg of 0 or pi; near-horizontal
    // normals lie within 35 deg of pi/2 or 3*pi/2 (skipping 45 deg diagonal
    // background textures).
    let is_vertical_bin = |bin: usize| -> bool { bin < 7 || (29..43).contains(&bin) || bin >= 65 };
    let is_horizontal_bin =
        |bin: usize| -> bool { (11..25).contains(&bin) || (47..61).contains(&bin) };
    let vertical_votes: u64 = coarse
        .iter()
        .enumerate()
        .filter(|&(bin, _)| is_vertical_bin(bin))
        .map(|(_, &v)| v)
        .sum();
    let horizontal_votes: u64 = coarse
        .iter()
        .enumerate()
        .filter(|&(bin, _)| is_horizontal_bin(bin))
        .map(|(_, &v)| v)
        .sum();
    if vertical_votes == 0 || horizontal_votes == 0 {
        return None;
    }
    let dominant_family_phi = |in_family: &dyn Fn(usize) -> bool| -> f64 {
        let mut best = (0usize, 0u64);
        for (bin, &votes) in coarse.iter().enumerate() {
            if in_family(bin) && votes > best.1 {
                best = (bin, votes);
            }
        }
        let coarse_phi = (best.0 as f64 + 0.5) / PHI_BINS as f64 * 2.0 * std::f64::consts::PI;
        // Refine sub-degree orientation via doubled-angle circular mean (mod pi)
        // over edges near the dominant bin so axis-aligned lines do not smear.
        let mut sum_cos = 0.0f64;
        let mut sum_sin = 0.0f64;
        for &(_, _, phi, magnitude) in &edges {
            let delta = (phi - coarse_phi).rem_euclid(std::f64::consts::PI);
            let dist = delta.min(std::f64::consts::PI - delta);
            if dist < std::f64::consts::PI / 12.0 {
                let doubled = 2.0 * phi;
                sum_cos += magnitude * doubled.cos();
                sum_sin += magnitude * doubled.sin();
            }
        }
        if sum_cos == 0.0 && sum_sin == 0.0 {
            coarse_phi
        } else {
            0.5 * sum_sin.atan2(sum_cos)
        }
    };
    let phi_vertical_raw = dominant_family_phi(&is_vertical_bin);
    let phi_horizontal_raw = dominant_family_phi(&is_horizontal_bin);

    let family_rho_histogram = |phi_fixed: f64| -> Vec<u64> {
        let rho_bins = (diagonal_length(width, height) as usize) + 1;
        let mut histogram = vec![0u64; rho_bins];
        for &(x, y, phi, magnitude) in &edges {
            // Only edges whose normal matches this angle's family sense.
            let delta = (phi - phi_fixed).rem_euclid(2.0 * std::f64::consts::PI);
            let opposite =
                (phi - phi_fixed + std::f64::consts::PI).rem_euclid(2.0 * std::f64::consts::PI);
            let is_family = delta.min(opposite) < std::f64::consts::FRAC_PI_6;
            if !is_family {
                continue;
            }
            // Edges on the opposite normal vote the same line position with
            // the family's fixed angle (the mod-pi equivalence).
            let use_opposite = opposite < delta;
            let rho = if use_opposite {
                -((x) * phi_fixed.cos() + (y) * phi_fixed.sin())
            } else {
                (x) * phi_fixed.cos() + (y) * phi_fixed.sin()
            };
            if rho >= 0.0 {
                let bin = (rho as usize).min(rho_bins - 1);
                histogram[bin] += magnitude as u64;
            }
        }
        histogram
    };

    // Fold vertical into (-pi/2, pi/2] (cos > 0) and horizontal into (0, pi] (sin > 0)
    // so rho = x cos + y sin is positive for lines inside the image.
    let phi_vertical = {
        let a = phi_vertical_raw.rem_euclid(std::f64::consts::PI);
        if a >= std::f64::consts::FRAC_PI_2 {
            a - std::f64::consts::PI
        } else {
            a
        }
    };
    let phi_horizontal = {
        let a = phi_horizontal_raw.rem_euclid(std::f64::consts::PI);
        if a <= 0.0 {
            a + std::f64::consts::PI
        } else {
            a
        }
    };

    let vertical_rho = family_rho_histogram(phi_vertical);
    let horizontal_rho = family_rho_histogram(phi_horizontal);

    let vertical_lines = rho_line_positions(&vertical_rho);
    let horizontal_lines = rho_line_positions(&horizontal_rho);
    if vertical_lines.len() < 2 || horizontal_lines.len() < 2 {
        return None;
    }

    // Extend each family outward over missing border lines, then intersect.
    // No extrapolation here: the snap stage below tries shifting each border
    // outward by one cell and lets the projection score arbitrate.
    let left = vertical_lines.iter().cloned().fold(f64::MAX, f64::min);
    let right = vertical_lines.iter().cloned().fold(f64::MIN, f64::max);
    let top = horizontal_lines.iter().cloned().fold(f64::MAX, f64::min);
    let bottom = horizontal_lines.iter().cloned().fold(f64::MIN, f64::max);

    let intersection =
        |(rho_a, phi_a): (f64, f64), (rho_b, phi_b): (f64, f64)| -> Option<(f64, f64)> {
            let determinant = phi_a.cos() * phi_b.sin() - phi_b.cos() * phi_a.sin();
            if determinant.abs() < 1e-6 {
                return None;
            }
            let x = (rho_a * phi_b.sin() - rho_b * phi_a.sin()) / determinant;
            let y = (rho_b * phi_a.cos() - rho_a * phi_b.cos()) / determinant;
            Some((x, y))
        };

    let top_left = intersection((top, phi_horizontal), (left, phi_vertical))?;
    let top_right = intersection((top, phi_horizontal), (right, phi_vertical))?;
    let bottom_right = intersection((bottom, phi_horizontal), (right, phi_vertical))?;
    let bottom_left = intersection((bottom, phi_horizontal), (left, phi_vertical))?;
    let quad: GridQuad = [
        (top_left.0 as f32, top_left.1 as f32),
        (top_right.0 as f32, top_right.1 as f32),
        (bottom_right.0 as f32, bottom_right.1 as f32),
        (bottom_left.0 as f32, bottom_left.1 as f32),
    ];
    if !is_valid_quad(&quad) || score_quad(&quad, width, height) <= 0.0 {
        return None;
    }
    Some(quad)
}

/// The diagonal length of an image, for rho histogram sizing.
fn diagonal_length(width: usize, height: usize) -> f64 {
    ((width * width + height * height) as f64).sqrt()
}

/// Peaks of a one-dimensional rho histogram, clustered into line positions:
/// contiguous (or near-contiguous) bins above 25% of the maximum, averaged.
fn rho_line_positions(histogram: &[u64]) -> Vec<f64> {
    let max = histogram.iter().max().copied().unwrap_or(0) as f64;
    if max <= 0.0 {
        return Vec::new();
    }
    let floor = max * 0.25;
    let mut positions = Vec::new();
    let mut cluster: Vec<usize> = Vec::new();
    for (bin, &votes) in histogram.iter().enumerate() {
        if (votes as f64) >= floor {
            cluster.push(bin);
        } else if !cluster.is_empty() {
            let centre = cluster.iter().map(|&b| b as f64).sum::<f64>() / cluster.len() as f64;
            positions.push(centre);
            cluster.clear();
        }
    }
    if !cluster.is_empty() {
        let centre = cluster.iter().map(|&b| b as f64).sum::<f64>() / cluster.len() as f64;
        positions.push(centre);
    }
    positions
}

/// The full detector the pipeline uses: binarize the photo, try the
/// component quad and the Hough quad, refine the winner through the
/// projection peaks, and return the best-scoring candidate.
pub fn detect_grid(photo: &FloatImage) -> Option<GridCandidate> {
    let mask = binarize(photo, BINARIZE_WINDOW, BINARIZE_TOLERANCE);
    detect_grid_in(photo, &mask)
}

/// The detector proper, on an ink mask the caller already binarized (with
/// [`BINARIZE_WINDOW`] and [`BINARIZE_TOLERANCE`], as [`detect_grid`] does).
pub fn detect_grid_in(photo: &FloatImage, mask: &InkMask) -> Option<GridCandidate> {
    let width = photo.width() as usize;
    let height = photo.height() as usize;

    let mut candidates: Vec<GridQuad> = Vec::new();
    if let Some(quad) = find_grid(mask, width, height) {
        candidates.push(quad.corners);
    }
    if let Some(quad) = hough_quad(mask, width, height) {
        candidates.push(quad);
    }

    let mut best: Option<GridCandidate> = None;
    for corners in &candidates {
        if !is_valid_quad(corners) {
            continue;
        }
        let (score, refined) = peak_validation(photo, corners, WARPED_SIZE);
        let quad = refined.unwrap_or(*corners);
        // The snap stage: a broken outer border can leave one border line
        // undetected, so the quad sits one cell inside the puzzle. Try
        // shifting each border outward by one cell and keep the shifts that
        // improve the projection score.
        let (snapped_score, snapped) = snap_grid(photo, &quad, score, WARPED_SIZE);
        if !is_valid_quad(&snapped) {
            continue;
        }
        let candidate = GridCandidate {
            corners: snapped,
            score: snapped_score.max(score),
        };
        if best
            .as_ref()
            .is_none_or(|current| candidate.score > current.score)
        {
            best = Some(candidate);
        }
    }
    best
}

/// Greedy border snapping: shifting one border outward by one cell and
/// re-scoring. Two rounds cover two missing borders; a perfect quad is left
/// alone because no shift improves the score.
fn snap_grid(photo: &FloatImage, start: &GridQuad, start_score: f32, size: u32) -> (f32, GridQuad) {
    let mut score = start_score;
    let mut quad = *start;
    for _round in 0..2 {
        let mut improved = false;
        for side in 0..4usize {
            let shifted = shift_side_outward(&quad, side);
            if !is_valid_quad(&shifted) {
                continue;
            }
            let (candidate_score, refined) = peak_validation(photo, &shifted, size);
            if candidate_score > score + 1e-3 {
                score = candidate_score;
                quad = refined.unwrap_or(shifted);
                improved = true;
            }
        }
        if !improved {
            break;
        }
    }
    (score, quad)
}

/// Moves one side of the quad outward by one cell: the side's two corners
/// slide along the direction that points away from the opposite side, by one
/// ninth of the side's length (one cell in the warped grid).
fn shift_side_outward(quad: &GridQuad, side: usize) -> GridQuad {
    // Each of the side's two corners extends along its OWN border direction
    // by one ninth of that border's length — exactly how the quad grows if
    // the grid had one more row (or column) beyond this side. This stays
    // correct even when the quad is irregular from an earlier snap.
    let first = side;
    let second = (side + 1) % 4;
    let opposite_first = (side + 3) % 4;
    let opposite_second = (side + 2) % 4;
    let mut out = *quad;
    out[first] = (
        quad[first].0 + (quad[first].0 - quad[opposite_first].0) / 9.0,
        quad[first].1 + (quad[first].1 - quad[opposite_first].1) / 9.0,
    );
    out[second] = (
        quad[second].0 + (quad[second].0 - quad[opposite_second].0) / 9.0,
        quad[second].1 + (quad[second].1 - quad[opposite_second].1) / 9.0,
    );
    out
}

#[cfg(test)]
mod tests {
    use super::*;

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

    #[test]
    fn peak_validation_rejects_degenerate_quad_without_panicking() {
        let img = FloatImage::new(64, 64, 1);
        let degenerate: GridQuad = [(0.0, 0.0); 4];
        assert_eq!(peak_validation(&img, &degenerate, 64), (0.0, None));
    }

    #[test]
    fn hough_quad_handles_axis_aligned_grid_without_collapsing() {
        let rendered = crate::vision::render::render_puzzle(
            480,
            480,
            &crate::vision::render::RenderOptions::new().seed(42),
        );
        let mask = binarize(&rendered.image, BINARIZE_WINDOW, BINARIZE_TOLERANCE);
        let quad = hough_quad(&mask, 480, 480).expect("hough_quad should find axis-aligned grid");
        assert!(is_valid_quad(&quad));
    }
}
