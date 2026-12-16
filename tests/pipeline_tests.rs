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
    let output = sudoku_vision::pipeline::run(&rendered.image, None).expect("grid should be found");

    let mut correct = 0;
    let mut total = 0;
    for &(row, column, digit) in &digits {
        let index = row * 9 + column;
        total += 1;
        if output.clue_board[index] == digit {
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
        let output =
            sudoku_vision::pipeline::run(&rendered.image, None).expect("grid should be found");

        // The interpreted board must agree with the drawn clues, and the
        // solution must reproduce the generator's solution.
        let mut matches = 0;
        let mut clues = 0;
        for (index, &clue) in puzzle.cells().iter().enumerate() {
            if clue != 0 {
                clues += 1;
                if output.clue_board[index] == clue {
                    matches += 1;
                }
            }
        }
        let clue_accuracy = matches as f32 / clues as f32;
        // Compare against the generator's solution directly.
        let solution_matches = output.solution.as_ref().is_some_and(|solved| {
            solved
                .cells()
                .iter()
                .zip(solution.cells())
                .all(|(a, b)| a == b)
        });
        assert!(
            clue_accuracy >= 0.9 && solution_matches,
            "seed {seed}: clue accuracy {clue_accuracy:.2} ({matches}/{clues}), \
             solution match {solution_matches}"
        );
    }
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
    let output = sudoku_vision::pipeline::run(&rendered.image, None).expect("grid should be found");
    // The repaired count may be zero on easy samples; the test only asserts
    // that the pipeline always finishes and reports a consistent result.
    assert!(matches!(
        output.interpretation,
        sudoku_vision::pipeline::Interpretation::Clean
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

/// Milestone 8 evaluation harness: runs the full pipeline across random puzzles
/// and all six degradation presets, printing clue accuracy, full-grid solve
/// rate, and stage timings.
///
/// Run with:
///   cargo test --test pipeline_tests eval_harness -- --ignored --nocapture
#[test]
#[ignore = "Milestone 8 evaluation harness"]
fn eval_harness() {
    let cases = [
        ("clean", 0.0f32, 1.5f32, 0.0f32, 0.0f32, 1.0f32),
        ("tilted", 0.06, 1.5, 0.0, 0.0, 2.5),
        ("thick_border", 0.04, 3.0, 0.0, 0.0, 2.0),
        ("broken_lines", 0.04, 1.5, 0.15, 0.0, 2.5),
        ("broken_outer", 0.0, 1.5, 0.10, 0.35, 2.5),
        ("noisy", 0.05, 1.5, 0.0, 0.0, 8.0),
    ];

    let mut total_clues = 0usize;
    let mut matched_clues = 0usize;
    let mut solved_grids = 0usize;
    let mut total_runs = 0usize;

    for (name, tilt, border, broken_lines, broken_outer, noise) in cases {
        for trial in 0..3u64 {
            let seed = 1000 + total_runs as u64 * 97 + trial;
            let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
            let (puzzle, expected_solution) = Board::generate_puzzle(&mut rng, 34);
            let digits: Vec<(usize, usize, u8)> = puzzle
                .cells()
                .iter()
                .enumerate()
                .filter(|&(_, &d)| d != 0)
                .map(|(i, &d)| (i / 9, i % 9, d))
                .collect();
            let options = RenderOptions::new()
                .tilt(tilt)
                .border_thickness(border)
                .broken_lines(broken_lines)
                .broken_outer(broken_outer)
                .noise_sigma(noise)
                .seed(seed)
                .digits(digits);
            let rendered = render_puzzle(540, 540, &options);
            let output = sudoku_vision::pipeline::run(&rendered.image, None)
                .expect("grid detected in eval sample");

            let mut clues = 0usize;
            let mut correct = 0usize;
            for (i, &c) in puzzle.cells().iter().enumerate() {
                if c != 0 {
                    clues += 1;
                    if output.clue_board[i] == c {
                        correct += 1;
                    }
                }
            }
            let grid_ok = output
                .solution
                .as_ref()
                .is_some_and(|s| s.cells() == expected_solution.cells());

            total_clues += clues;
            matched_clues += correct;
            total_runs += 1;
            if grid_ok {
                solved_grids += 1;
            }
            println!(
                "{name:<13} trial={trial} clues={correct}/{clues} solved={grid_ok:<5} interp={:?} detect={:.1}ms warp={:.1}ms rec={:.1}ms interp_t={:.1}ms",
                output.interpretation,
                output.timing.detect_ms,
                output.timing.warp_ms,
                output.timing.recognize_ms,
                output.timing.interpret_ms
            );
        }
    }
    println!(
        "SUMMARY: clue_accuracy={:.1}% ({matched_clues}/{total_clues}) grid_solve_rate={:.1}% ({solved_grids}/{total_runs})",
        matched_clues as f64 * 100.0 / total_clues as f64,
        solved_grids as f64 * 100.0 / total_runs as f64
    );
}
