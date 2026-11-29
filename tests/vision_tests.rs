//! Milestones 2-3 end-to-end tests: photo -> binarize -> detect grid -> warp.
//!
//! Milestone 2 done-criterion: a puzzle photo warps to a square whose ink
//! projections show exactly ten line peaks per axis. Milestone 3 extends it:
//! thick borders, broken interior lines and a broken outer border must all
//! resolve, the last via the Hough fallback.

use sudoku_vision::vision::binarize::{binarize, mask_to_image};
use sudoku_vision::vision::grid::detect_grid;
use sudoku_vision::vision::render::{RenderOptions, render_puzzle};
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

/// The projections of a 450x450 warped mask (both axes).
fn projections(mask: &[u8], size: usize) -> ([u32; 450], [u32; 450]) {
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

fn assert_corners_close(
    actual: &[(f32, f32); 4],
    expected: &[(f32, f32); 4],
    tolerance: f32,
    context: &str,
) {
    for (index, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(
            (a.0 - e.0).abs() <= tolerance && (a.1 - e.1).abs() <= tolerance,
            "{context}: corner {index} {a:?} vs expected {e:?}"
        );
    }
}

#[test]
fn a_clean_puzzle_photo_resolves_to_a_square_grid() {
    let rendered = render_puzzle(480, 480, &RenderOptions::new().seed(7));
    let candidate = detect_grid(&rendered.image).expect("grid not found in the clean photo");

    assert_corners_close(
        &candidate.corners,
        &rendered.corners,
        6.0,
        "clean photo corners",
    );

    let warped = warp_to_square(&rendered.image, &candidate.corners, 450);
    let warped_mask = binarize(&warped, 15, 0.12);
    assert_ten_line_peaks(&warped_mask, 450, "clean photo");
}

#[test]
fn a_tilted_noisy_puzzle_photo_also_resolves() {
    let rendered = render_puzzle(
        480,
        480,
        &RenderOptions::new().tilt(0.10).noise_sigma(4.0).seed(11),
    );
    let candidate = detect_grid(&rendered.image).expect("grid not found in the tilted photo");

    assert_corners_close(
        &candidate.corners,
        &rendered.corners,
        8.0,
        "tilted photo corners",
    );

    let warped = warp_to_square(&rendered.image, &candidate.corners, 450);
    let warped_mask = binarize(&warped, 15, 0.12);
    assert_ten_line_peaks(&warped_mask, 450, "tilted photo");
}

#[test]
fn detect_grid_recovers_corners_on_a_thick_broken_tilted_photo() {
    // The milestone 3 stress case: thick border, broken interior lines,
    // tilt, and noise — everything except a broken outer border.
    let rendered = render_puzzle(
        480,
        480,
        &RenderOptions::new()
            .tilt(0.08)
            .border_thickness(3.0)
            .broken_lines(0.15)
            .noise_sigma(3.0)
            .seed(23),
    );
    let candidate = detect_grid(&rendered.image).expect("detect_grid found nothing");
    assert_corners_close(
        &candidate.corners,
        &rendered.corners,
        10.0,
        "stress photo corners",
    );

    let warped = warp_to_square(&rendered.image, &candidate.corners, 450);
    let warped_mask = binarize(&warped, 15, 0.12);
    // Broken interior lines can remove a whole line, so at least 9 bands per
    // axis is the honest bar here; the clean-photo test holds the strict 10.
    let (rows, columns) = projections(&warped_mask, 450);
    assert!(
        count_line_bands(&rows) >= 9 && count_line_bands(&columns) >= 9,
        "stress photo: rows {}, columns {}",
        count_line_bands(&rows),
        count_line_bands(&columns)
    );
}

#[test]
fn detect_grid_survives_a_broken_outer_border_via_hough() {
    // With a broken outer border the grid is no longer one connected
    // component, so the component detector must fail and the Hough fallback
    // must take over.
    let rendered = render_puzzle(
        480,
        480,
        &RenderOptions::new()
            .broken_outer(0.4)
            .broken_lines(0.15)
            .noise_sigma(3.0)
            .seed(31),
    );
    let candidate = detect_grid(&rendered.image).expect("detect_grid found nothing");
    assert_corners_close(
        &candidate.corners,
        &rendered.corners,
        14.0,
        "broken-outer photo corners",
    );

    let warped = warp_to_square(&rendered.image, &candidate.corners, 450);
    let warped_mask = binarize(&warped, 15, 0.12);
    assert_ten_line_peaks(&warped_mask, 450, "broken-outer photo");
}

#[test]
fn the_mask_renders_as_a_stage_image() {
    // The stage viewer needs each pipeline stage as a displayable image.
    let rendered = render_puzzle(240, 240, &RenderOptions::new().seed(3));
    let mask = binarize(&rendered.image, 15, 0.12);
    let stage = mask_to_image(&mask, 240, 240);
    assert_eq!(stage.width(), 240);
    let ink_count = stage.plane(0).iter().filter(|&&value| value == 0.0).count();
    assert!(ink_count > 100, "the stage image lost the ink: {ink_count}");
}
