//! Cell extraction: cuts the warped 450x450 grid into 81 cells and reduces
//! each one to the digit's ink, with grid-line fragments removed.
//!
//! Per cell:
//! 1. crop the cell with a small inset (the border of the cell crop is
//!    exactly where the grid lines run, and they would contaminate the
//!    digit's bounding box);
//! 2. threshold the cell (Otsu-style global threshold is fine here: a cell
//!    is small and evenly lit after the warp);
//! 3. label the connected ink components (hand-written BFS) and drop every
//!    component that touches the crop's edge — those are leftover grid-line
//!    fragments, not digits. This is the connected-component equivalent of
//!    `clear_border` and safer than subtracting line masks, which erodes
//!    digits that touch a line;
//! 4. the cell contains a digit when the surviving ink covers at least
//!    [`FILL_RATIO_THRESHOLD`] of the cell (the 3% rule of PyImageSearch,
//!    raised a little to be robust against speckle).

use crate::image_buf::FloatImage;
use crate::vision::binarize::InkMask;

/// A cell's ink: bounding box, mask, and fill ratio.
#[derive(Debug, Clone)]
pub struct CellContents {
    /// The ink mask, cropped to the digit's bounding box (1 = ink).
    pub mask: Vec<u8>,
    /// Width and height of the cropped mask.
    pub width: usize,
    pub height: usize,
    /// Ink pixels / cropped area, 0..1.
    pub fill_ratio: f32,
}

/// A cell whose surviving ink covers less than this fraction of the cropped
/// area counts as empty.
const FILL_RATIO_THRESHOLD: f32 = 0.04;

/// Extracts the 81 cells from a warped grid image (`size x size`).
/// Returns them in row-major order. A `None` entry is an empty cell.
pub fn extract_cells(warped: &FloatImage) -> Vec<Option<CellContents>> {
    let size = warped.width() as usize;
    let gray = if warped.channel_count() == 1 {
        warped.plane(0).to_vec()
    } else {
        let pixels = (warped.width() * warped.height()) as usize;
        (0..pixels)
            .map(|index| {
                0.299 * warped.plane(0)[index]
                    + 0.587 * warped.plane(1)[index]
                    + 0.114 * warped.plane(2)[index]
            })
            .collect()
    };

    let cell_size = size / 9;
    let mut cells = Vec::with_capacity(81);
    for row in 0..9 {
        for column in 0..9 {
            let x0 = column * cell_size;
            let y0 = row * cell_size;
            let crop = crop_cell(&gray, size, x0, y0, cell_size);
            cells.push(cell_contents(&crop, cell_size));
        }
    }
    cells
}

/// Crops one cell with a 6% inset on every side (the inset is where the
/// grid lines run).
fn crop_cell(gray: &[f32], size: usize, x0: usize, y0: usize, cell_size: usize) -> InkMask {
    let inset = (cell_size as f32 * 0.06).round() as usize;
    let mut mask = vec![0u8; cell_size * cell_size];
    for y in 0..cell_size {
        for x in 0..cell_size {
            // Sample the source pixel; clamp into the image (the outer
            // border can sit exactly on the last row/column).
            let source_x = (x0 + x).min(size - 1);
            let source_y = (y0 + y).min(size - 1);
            let inside = x >= inset
                && y >= inset
                && x < cell_size.saturating_sub(inset)
                && y < cell_size.saturating_sub(inset);
            if inside {
                mask[y * cell_size + x] = 1; // candidate region: everything inside
            }
            let _ = source_x;
            let _ = source_y;
        }
    }
    // Threshold the crop: Otsu over the candidate region's gray values.
    let mut values: Vec<f32> = Vec::new();
    for y in inset..cell_size.saturating_sub(inset) {
        for x in inset..cell_size.saturating_sub(inset) {
            let source_x = (x0 + x).min(size - 1);
            let source_y = (y0 + y).min(size - 1);
            values.push(gray[source_y * size + source_x]);
        }
    }
    // Otsu + contrast check: a cell with no digit is pure background with
    // noise, and Otsu splits that noise in half, fabricating an "ink" blob.
    // Real ink and paper differ by ~200 levels; split-class means closer
    // together than MIN_CONTRAST mean there is no ink at all.
    const MIN_CONTRAST: f32 = 40.0;
    let mut threshold = 128.0f32;
    let mut has_ink = !values.is_empty();
    if !values.is_empty() {
        threshold = otsu_threshold(&values);
        let bin = threshold.round().clamp(0.0, 255.0) as usize;
        let below: Vec<f32> = values
            .iter()
            .filter(|&&v| (v.round() as usize) <= bin)
            .copied()
            .collect();
        let above: Vec<f32> = values
            .iter()
            .filter(|&&v| (v.round() as usize) > bin)
            .copied()
            .collect();
        if below.is_empty() || above.is_empty() {
            has_ink = false; // single-class crop: pure background
        } else {
            let mean_below = below.iter().sum::<f32>() / below.len() as f32;
            let mean_above = above.iter().sum::<f32>() / above.len() as f32;
            if mean_above - mean_below < MIN_CONTRAST {
                has_ink = false; // the "ink" is just noise on background
            }
        }
    }
    if !has_ink {
        // No digit in this cell: an empty mask, which cell_contents reports
        // as None after the component and fill checks.
        return vec![0u8; cell_size * cell_size];
    }
    for y in inset..cell_size.saturating_sub(inset) {
        for x in inset..cell_size.saturating_sub(inset) {
            let source_x = (x0 + x).min(size - 1);
            let source_y = (y0 + y).min(size - 1);
            let ink = gray[source_y * size + source_x] < threshold;
            mask[y * cell_size + x] = if ink { 1 } else { 0 };
        }
    }
    mask
}

/// Otsu's threshold: the gray level that maximizes the between-class
/// variance of the histogram below and above it.
pub fn otsu_threshold(values: &[f32]) -> f32 {
    // Histogram over 256 bins of the 0-255 clamped values.
    let mut histogram = [0u64; 256];
    for &value in values {
        let bin = value.round().clamp(0.0, 255.0) as usize;
        histogram[bin] += 1;
    }
    let total = values.len() as f64;
    let mut sum_all: f64 = 0.0;
    for (bin, &count) in histogram.iter().enumerate() {
        sum_all += count as f64 * bin as f64;
    }

    let mut sum_below = 0.0f64;
    let mut count_below = 0.0f64;
    let mut between_classes = [0.0f64; 256];
    for bin in 0..256 {
        count_below += histogram[bin] as f64;
        if count_below == 0.0 {
            continue;
        }
        let count_above = total - count_below;
        if count_above == 0.0 {
            break;
        }
        sum_below += histogram[bin] as f64 * bin as f64;
        let mean_below = sum_below / count_below;
        let mean_above = (sum_all - sum_below) / count_above;
        between_classes[bin] = count_below * count_above * (mean_below - mean_above).powi(2);
    }
    // For a strictly bimodal mix the between-class variance is constant
    // across the whole valley between the modes; thresholding at the plateau
    // edge would sit ON one of the modes, so take the plateau's midpoint.
    let max_between = between_classes.iter().cloned().fold(-1.0, f64::max);
    let plateau: Vec<usize> = between_classes
        .iter()
        .enumerate()
        .filter(|&(_, &value)| value >= max_between * 0.999)
        .map(|(bin, _)| bin)
        .collect();
    let first = plateau.first().copied().unwrap_or(0);
    let last = plateau.last().copied().unwrap_or(0);
    ((first + last) / 2) as f32
}

/// Reduces a cell's thresholded crop to the digit ink: labels the connected
/// components (4-connected BFS) and keeps only those that do not touch the
/// candidate region's border.
fn cell_contents(crop: &InkMask, cell_size: usize) -> Option<CellContents> {
    let inset = (cell_size as f32 * 0.06).round() as usize;
    let inner_size = cell_size.saturating_sub(2 * inset);
    if inner_size == 0 {
        return None;
    }

    // Component labels over the whole crop; 0 = unlabeled.
    let mut labels = vec![0u32; cell_size * cell_size];
    let mut next_label = 0u32;
    let mut kept: Vec<(u32, Vec<usize>)> = Vec::new(); // (label, pixel indices)
    for start in 0..cell_size * cell_size {
        if crop[start] == 0 || labels[start] != 0 {
            continue;
        }
        next_label += 1;
        let mut pixels = Vec::new();
        let mut queue = vec![start];
        labels[start] = next_label;
        let mut touches_border = false;
        while let Some(index) = queue.pop() {
            pixels.push(index);
            let x = index % cell_size;
            let y = index / cell_size;
            // A component touches the border when it reaches the candidate
            // region's edge — the inset ring guards the outer border, but a
            // component can also touch the crop edge if the inset is 0.
            if x == inset || y == inset || x == cell_size - inset - 1 || y == cell_size - inset - 1
            {
                touches_border = true;
            }
            // 8-connected neighbours: 1px diagonal strokes in small printed digits
            // (e.g. 2, 3, 5, 7) must stay joined to their loops and bars.
            for dy in -1isize..=1 {
                for dx in -1isize..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let nx = x as isize + dx;
                    let ny = y as isize + dy;
                    if nx < 0 || ny < 0 || nx >= cell_size as isize || ny >= cell_size as isize {
                        continue;
                    }
                    let neighbour = ny as usize * cell_size + nx as usize;
                    if crop[neighbour] == 1 && labels[neighbour] == 0 {
                        labels[neighbour] = next_label;
                        queue.push(neighbour);
                    }
                }
            }
        }
        if !touches_border {
            kept.push((next_label, pixels));
        }
    }

    // The digit is the largest kept component, and it must be substantial:
    // a real digit covers several percent of the cell, while speckle is a
    // handful of pixels.
    let inner_area = inner_size * inner_size;
    let largest = kept
        .iter()
        .filter(|&(_, pixels)| pixels.len() as f32 >= inner_area as f32 * 0.02)
        .max_by_key(|(_, pixels)| pixels.len());
    let (_, pixels) = largest?;

    // Bounding box of the digit.
    let mut min_x = usize::MAX;
    let mut min_y = usize::MAX;
    let mut max_x = 0;
    let mut max_y = 0;
    for &index in pixels {
        let x = index % cell_size;
        let y = index / cell_size;
        min_x = min_x.min(x);
        min_y = min_y.min(y);
        max_x = max_x.max(x);
        max_y = max_y.max(y);
    }
    let width = max_x - min_x + 1;
    let height = max_y - min_y + 1;
    let mut mask = vec![0u8; width * height];
    for &index in pixels {
        let x = index % cell_size;
        let y = index / cell_size;
        mask[(y - min_y) * width + (x - min_x)] = 1;
    }
    let fill_ratio = pixels.len() as f32 / (width * height) as f32;
    if fill_ratio < FILL_RATIO_THRESHOLD {
        return None; // speckle, not a digit
    }
    Some(CellContents {
        mask,
        width,
        height,
        fill_ratio,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vision::render::{RenderOptions, render_puzzle};
    use crate::vision::warp::warp_to_square;

    /// A 50x50 cell crop with a 15x15 square of ink in the middle.
    fn cell_with_square() -> (InkMask, usize) {
        let size = 50;
        let mut crop = vec![0u8; size * size];
        for y in 15..30 {
            for x in 15..30 {
                crop[y * size + x] = 1;
            }
        }
        (crop, size)
    }

    #[test]
    fn otsu_separates_bimodal_values() {
        let values: Vec<f32> = std::iter::repeat_n(30.0, 50)
            .chain(std::iter::repeat_n(200.0, 50))
            .collect();
        let threshold = otsu_threshold(&values);
        assert!(
            threshold > 50.0 && threshold < 180.0,
            "threshold {threshold}"
        );
    }

    #[test]
    fn cell_contents_keeps_the_inner_square() {
        let (crop, size) = cell_with_square();
        let contents = cell_contents(&crop, size).unwrap();
        assert_eq!(contents.width, 15);
        assert_eq!(contents.height, 15);
        assert!(contents.fill_ratio > 0.5);
    }

    #[test]
    fn cell_contents_drops_a_border_touching_line() {
        // A vertical stripe along the crop's left edge: a leftover grid-line
        // fragment. It touches the border, so it must be dropped.
        let size = 50;
        let mut crop = vec![0u8; size * size];
        for y in 0..size {
            crop[y * size] = 1;
        }
        assert!(cell_contents(&crop, size).is_none());
    }

    #[test]
    fn cell_contents_rejects_speckle() {
        // Four scattered single pixels: below the fill-ratio threshold.
        let size = 50;
        let mut crop = vec![0u8; size * size];
        for &(x, y) in &[(10, 10), (30, 12), (12, 30), (31, 31)] {
            crop[y * size + x] = 1;
        }
        assert!(cell_contents(&crop, size).is_none());
    }

    #[test]
    fn extract_cells_finds_the_digit_cells_of_a_rendered_puzzle() {
        // A rendered puzzle with digits in three cells (bright squares —
        // the render draws ink as black, so draw the digits as dark blocks).
        let rendered = render_puzzle(480, 480, &RenderOptions::new().seed(9));
        let warped = warp_to_square(&rendered.image, &rendered.corners, 450);
        let cells = extract_cells(&warped);
        assert_eq!(cells.len(), 81);
        // A clean rendered grid has no digits: every cell is empty.
        assert!(
            cells.iter().all(|cell| cell.is_none()),
            "expected all cells empty on a grid without digits"
        );
    }

    #[test]
    fn extract_cells_sees_drawn_digit_blocks() {
        // Draw a dark 20x20 block into cell (row 2, column 3) of the WARPED
        // grid (cell crops are 50x50: cell (2,3) spans x 150..200,
        // y 100..150), then check that exactly that cell extracts a digit.
        let rendered = render_puzzle(480, 480, &RenderOptions::new().seed(9));
        let warped = warp_to_square(&rendered.image, &rendered.corners, 450);
        let mut image = warped.clone();
        for y in 115..135u32 {
            for x in 165..185u32 {
                image.set(x, y, 0, 20.0);
            }
        }
        let cells = extract_cells(&image);
        let with_digit: Vec<usize> = cells
            .iter()
            .enumerate()
            .filter(|(_, cell)| cell.is_some())
            .map(|(index, _)| index)
            .collect();
        assert_eq!(with_digit, vec![2 * 9 + 3], "digit cells: {with_digit:?}");
    }
}
