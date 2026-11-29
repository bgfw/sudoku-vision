//! Milestone 2 end-to-end tests: photo -> binarize -> find grid -> warp.
//!
//! The done-criterion: a puzzle photo warps to a square whose ink
//! projections show exactly ten line peaks — the 10 horizontal and 10
//! vertical lines of a sudoku grid.

use sudoku_vision::vision::binarize::{binarize, mask_to_image};
use sudoku_vision::vision::grid::find_grid;
use sudoku_vision::vision::render::render_puzzle;
use sudoku_vision::vision::warp::warp_to_square;

/// Counts the contiguous runs where a projection exceeds 30% of its maximum:
/// the grid lines. A correct warp yields exactly 10 per axis.
fn count_line_bands(projection: &[u32]) -> usize {
    let max = projection.iter().max().copied().unwrap_or(0) as f32;
    let threshold = max * 0.3;
    let mut bands = 0;
    let mut in_band = false;
    for &value in projection {
        if (value as f32) >= threshold {
            if !in_band {
                bands += 1;
                in_band = true;
            }
        } else {
            in_band = false;
        }
    }
    bands
}

fn projections(mask: &[u8], size: usize) -> ([u32; 450], [u32; 450]) {
    // The warped stage is always 450x450 in these tests.
    const WARPED_SIZE: usize = 450;
    assert_eq!(size, WARPED_SIZE);
    let mut columns = [0u32; WARPED_SIZE];
    let mut rows = [0u32; WARPED_SIZE];
    for y in 0..WARPED_SIZE {
        for x in 0..WARPED_SIZE {
            if mask[y * WARPED_SIZE + x] == 1 {
                columns[x] += 1;
                rows[y] += 1;
            }
        }
    }
    (rows, columns)
}

fn assert_ten_line_peaks(mask: &[u8], size: usize, context: &str) {
    let (rows, columns) = projections(mask, size);
    let row_bands = count_line_bands(&rows);
    let column_bands = count_line_bands(&columns);
    assert!(
        row_bands == 10 && column_bands == 10,
        "{context}: expected 10 line bands, got rows {row_bands}, columns {column_bands}"
    );
}

#[test]
fn a_clean_puzzle_photo_resolves_to_a_square_grid() {
    let rendered = render_puzzle(480, 480, 0.0, 1.5, 0.0, 0.0, 7);
    let mask = binarize(&rendered.image, 15, 0.12);
    let candidate = find_grid(&mask, 480, 480).expect("grid not found in the clean photo");

    // Corners land within 6 px of the ground truth.
    for (actual, expected) in candidate.corners.iter().zip(rendered.corners.iter()) {
        assert!(
            (actual.0 - expected.0).abs() < 6.0 && (actual.1 - expected.1).abs() < 6.0,
            "corner {actual:?} vs expected {expected:?}"
        );
    }

    let warped = warp_to_square(&rendered.image, &candidate.corners, 450);
    let warped_mask = binarize(&warped, 15, 0.12);
    assert_ten_line_peaks(&warped_mask, 450, "clean photo");
}

#[test]
fn a_tilted_noisy_puzzle_photo_also_resolves() {
    let rendered = render_puzzle(480, 480, 0.10, 1.5, 0.0, 4.0, 11);
    let mask = binarize(&rendered.image, 15, 0.12);
    let candidate = find_grid(&mask, 480, 480).expect("grid not found in the tilted photo");

    for (actual, expected) in candidate.corners.iter().zip(rendered.corners.iter()) {
        assert!(
            (actual.0 - expected.0).abs() < 8.0 && (actual.1 - expected.1).abs() < 8.0,
            "corner {actual:?} vs expected {expected:?}"
        );
    }

    let warped = warp_to_square(&rendered.image, &candidate.corners, 450);
    let warped_mask = binarize(&warped, 15, 0.12);
    assert_ten_line_peaks(&warped_mask, 450, "tilted photo");
}

#[test]
fn the_mask_renders_as_a_stage_image() {
    // The stage viewer needs each pipeline stage as a displayable image.
    let rendered = render_puzzle(240, 240, 0.0, 1.0, 0.0, 0.0, 3);
    let mask = binarize(&rendered.image, 15, 0.12);
    let stage = mask_to_image(&mask, 240, 240);
    assert_eq!(stage.width(), 240);
    // Ink pixels are black in the stage image.
    let ink_count = stage.plane(0).iter().filter(|&&value| value == 0.0).count();
    assert!(ink_count > 100, "the stage image lost the ink: {ink_count}");
}
