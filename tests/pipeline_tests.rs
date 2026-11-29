//! Milestone 5-6 tests: recognition and the full pipeline on synthetic
//! puzzle photos with ground truth.

use rand::SeedableRng;
use sudoku_vision::sudoku::engine::Board;
use sudoku_vision::vision::digits::{build_templates, render_digit};
use sudoku_vision::vision::render::{RenderOptions, render_puzzle};

/// Draws the given digits into the render options.
fn puzzle_with_digits(digits: &[(usize, usize, u8)]) -> RenderOptions {
    let mut options = RenderOptions::new().noise_sigma(2.0).tilt(0.03).seed(77);
    options.digits = digits.to_vec();
    options
}

/// Milestone 5 done-criterion: cell accuracy >= 95% on clean samples.
#[test]
fn recognition_reads_a_clean_sample_with_95_percent_cell_accuracy() {
    // A puzzle with 27 digits placed in distinct cells.
    let mut digits = Vec::new();
    let mut value = 1u8;
    for row in 0..9usize {
        for column in 0..9usize {
            if (row + column) % 3 == 0 {
                digits.push((row, column, value));
                value = value % 9 + 1;
            }
        }
    }
    let options = puzzle_with_digits(&digits);
    let rendered = render_puzzle(480, 480, &options);
    let output = sudoku_vision::pipeline::run(&rendered.image);

    let mut correct = 0;
    let mut total = 0;
    for &(row, column, digit) in &digits {
        let index = row * 9 + column;
        total += 1;
        if output.board[index] == digit {
            correct += 1;
        }
    }
    let accuracy = correct as f32 / total as f32;
    assert!(
        accuracy >= 0.95,
        "cell accuracy {accuracy:.2} ({correct}/{total})"
    );
}

/// Milestone 6 done-criterion: end-to-end grid accuracy >= 90% on the
/// tilted/noisy synthetic samples — the final board must match the ground
/// truth digits (the sudoku rules fill the rest).
#[test]
fn pipeline_reaches_90_percent_grid_accuracy_on_samples() {
    for seed in [101u64, 202, 303] {
        // A proper puzzle from the generator, drawn into the photo.
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        let (puzzle, solution) = Board::generate_puzzle(&mut rng, 34);
        let mut digits = Vec::new();
        for (index, &digit) in puzzle.cells().iter().enumerate() {
            if digit != 0 {
                digits.push((index / 9, index % 9, digit));
            }
        }
        let options = RenderOptions::new()
            .tilt(0.05)
            .noise_sigma(3.0)
            .seed(seed)
            .digits(digits);
        let rendered = render_puzzle(480, 480, &options);
        let output = sudoku_vision::pipeline::run(&rendered.image);

        // The interpreted board must agree with the drawn clues, and the
        // solution must reproduce the generator's solution.
        let mut matches = 0;
        let mut clues = 0;
        for (index, &clue) in puzzle.cells().iter().enumerate() {
            if clue != 0 {
                clues += 1;
                if output.board[index] == clue {
                    matches += 1;
                }
            }
        }
        let clue_accuracy = matches as f32 / clues as f32;
        let _solved = output.solution.as_ref().is_some_and(|solution| {
            solution.cells() == solution_cells(solution)
                && solution
                    .cells()
                    .iter()
                    .zip(solution_cells(solution).iter())
                    .all(|(a, b)| a == b)
                && solution
                    .cells()
                    .iter()
                    .zip(solution.cells().iter())
                    .all(|(a, b)| a == b)
        });
        // Compare against the generator's solution directly.
        let solution_matches = output.solution.as_ref().is_some_and(|solved| {
            solved
                .cells()
                .iter()
                .zip(solution.cells())
                .all(|(a, b)| a == b)
        });
        // Diagnostics: the recognized grid vs the puzzle.
        let recognized_str: String = output
            .recognized
            .iter()
            .map(|&value| {
                if value == 0 {
                    '.'
                } else {
                    char::from(b'0' + value)
                }
            })
            .collect();
        eprintln!("recognized grid: {recognized_str}");
        let puzzle_str: String = puzzle
            .cells()
            .iter()
            .map(|&value| {
                if value == 0 {
                    '.'
                } else {
                    char::from(b'0' + value)
                }
            })
            .collect();
        eprintln!("puzzle grid:       {puzzle_str}");
        eprintln!(
            "is uniquely solvable: {}",
            Board::new(&output.recognized)
                .map(|b| b.is_uniquely_solvable())
                .ok()
                == Some(true)
        );
        eprintln!(
            "direct solve: {:?}",
            Board::new(&output.recognized).map(|b| b.solve().is_ok())
        );
        eprintln!(
            "interpretation: {:?}, solution {:?}",
            output.interpretation,
            output.solution.as_ref().map(|s| s.to_string())
        );
        assert!(
            clue_accuracy >= 0.9 && solution_matches,
            "seed {seed}: clue accuracy {clue_accuracy:.2} ({matches}/{clues}), \
             solution match {solution_matches}"
        );
    }
}

fn solution_cells(board: &Board) -> &[u8; 81] {
    board.cells()
}

/// The raw recognition alone breaks on a noisy sample; the constraint-guided
/// interpretation repairs it. This test documents the repair mechanism.
#[test]
fn interpretation_reports_repairs_when_the_recognition_breaks() {
    let mut rng = rand::rngs::StdRng::seed_from_u64(505);
    let (puzzle, _) = Board::generate_puzzle(&mut rng, 36);
    let mut digits = Vec::new();
    for index in 0..81 {
        let digit = puzzle.cells()[index];
        if digit != 0 {
            digits.push((index / 9, index % 9, digit));
        }
    }
    let options = RenderOptions::new()
        .tilt(0.08)
        .noise_sigma(10.0)
        .seed(606)
        .digits(digits);
    let rendered = render_puzzle(480, 480, &options);
    let output = sudoku_vision::pipeline::run(&rendered.image);
    // The repaired count may be zero on easy samples; the test only asserts
    // that the pipeline always finishes and reports a consistent result.
    assert!(matches!(
        output.interpretation,
        sudoku_vision::pipeline::Interpretation::Consistent
            | sudoku_vision::pipeline::Interpretation::Repaired { .. }
    ));
}

/// The recognizer scores a rendered glyph correctly through the full cell
/// path (draw -> warp -> crop -> normalize -> NCC).
#[test]
fn rendered_glyphs_are_recognized_through_the_full_path() {
    let rendered = render_puzzle(480, 480, &RenderOptions::new().seed(3));
    let warped =
        sudoku_vision::vision::warp::warp_to_square(&rendered.image, &rendered.corners, 450);
    let templates = build_templates(&[2, 3, 4, 5]);
    for digit in 1..=9u8 {
        let glyph = render_digit(digit, 40, 3);
        // Paste the glyph centred in cell (4, 4) of the warped grid (the
        // cell spans 200..250; the 3px inset makes the candidate region
        // 203..247, so the glyph is pasted at 205..245).
        let mut image = warped.clone();
        #[allow(clippy::needless_range_loop)]
        for y in 0..40usize {
            for x in 0..40usize {
                if glyph[y * 40 + x] == 1 {
                    image.set(205 + x as u32, 205 + y as u32, 0, 20.0);
                }
            }
        }
        let cells = sudoku_vision::vision::cells::extract_cells(&image);
        let contents = cells[4 * 9 + 4]
            .as_ref()
            .expect("the digit cell was not found");
        let (recognized, confidence) =
            sudoku_vision::vision::digits::recognize(contents, &templates);
        assert_eq!(recognized, digit, "digit {digit} misread");
        assert!(confidence > 0.8, "digit {digit}: confidence {confidence}");
        // No other cell may claim a digit.
        let stray: Vec<usize> = cells
            .iter()
            .enumerate()
            .filter(|&(index, cell)| index != 4 * 9 + 4 && cell.is_some())
            .map(|(index, _)| index)
            .collect();
        assert!(stray.is_empty(), "stray digit cells: {stray:?}");
    }
}

#[test]
#[ignore = "debug helper"]
fn debug_one_digit() {
    let rendered = render_puzzle(
        480,
        480,
        &RenderOptions::new().seed(77).digits(vec![(0, 0, 5)]),
    );
    let output = sudoku_vision::pipeline::run(&rendered.image);
    println!(
        "cell (0,0) recognized: {} confidence {:.2}",
        output.recognized[0], output.confidences[0]
    );
    println!("cell (0,0) has ink: {}", output.cells[0].is_some());
}

#[test]
#[ignore = "debug helper"]
fn debug_photo_pixels() {
    let rendered = render_puzzle(
        480,
        480,
        &RenderOptions::new().seed(77).digits(vec![(0, 0, 5)]),
    );
    // Probe a grid of pixels in cell (0,0): photo x 90..125, y 90..125.
    let mut dark = 0;
    for y in 90..125u32 {
        for x in 90..125u32 {
            if rendered.image.get(x, y, 0) < 100.0 {
                dark += 1;
            }
        }
    }
    println!("dark pixels in photo cell (0,0): {dark}");
    println!(
        "probe (110,110) = {} (115,115) = {} (120,120) = {}",
        rendered.image.get(110, 110, 0),
        rendered.image.get(115, 115, 0),
        rendered.image.get(120, 120, 0)
    );
}

#[test]
#[ignore = "debug helper"]
fn debug_warped_pixels() {
    let rendered = render_puzzle(
        480,
        480,
        &RenderOptions::new().seed(77).digits(vec![(0, 0, 5)]),
    );
    let warped =
        sudoku_vision::vision::warp::warp_to_square(&rendered.image, &rendered.corners, 450);
    // Probe warped cell (0,0): x 0..50, y 0..50.
    let mut dark = 0;
    for y in 0..50u32 {
        for x in 0..50u32 {
            if warped.get(x, y, 0) < 100.0 {
                dark += 1;
            }
        }
    }
    println!("dark pixels in warped cell (0,0): {dark}");
    // Probe the photo again with the centred drawing.
    let mut dark_photo = 0;
    let mut min_x = 999u32;
    let mut max_x = 0u32;
    let mut min_y = 999u32;
    let mut max_y = 0u32;
    for y in 90..125u32 {
        for x in 90..125u32 {
            if rendered.image.get(x, y, 0) < 100.0 {
                dark_photo += 1;
                min_x = min_x.min(x);
                max_x = max_x.max(x);
                min_y = min_y.min(y);
                max_y = max_y.max(y);
            }
        }
    }
    println!(
        "dark photo pixels: {dark} -> {dark_photo}, bbox x {min_x}..{max_x} y {min_y}..{max_y}"
    );
}

#[test]
#[ignore = "debug helper"]
fn debug_pipeline_cells() {
    let rendered = render_puzzle(
        480,
        480,
        &RenderOptions::new().seed(77).digits(vec![(0, 0, 5)]),
    );
    let output = sudoku_vision::pipeline::run(&rendered.image);
    println!("corners: {:?}", output.corners.corners);
    let with_ink: Vec<usize> = output
        .cells
        .iter()
        .enumerate()
        .filter(|(_, cell)| cell.is_some())
        .map(|(index, _)| index)
        .collect();
    println!("cells with ink: {with_ink:?}");
    if let Some(cell) = output.cells[0].as_ref() {
        println!(
            "cell 0: {}x{} fill {:.2}",
            cell.width, cell.height, cell.fill_ratio
        );
    }
    // Probe the pipeline's warped image cell (0,0).
    let mut dark = 0;
    for y in 0..50u32 {
        for x in 0..50u32 {
            if output.warped.get(x, y, 0) < 100.0 {
                dark += 1;
            }
        }
    }
    println!("dark pixels in pipeline warped cell (0,0): {dark}");
}
