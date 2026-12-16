//! The recognition pipeline: photo -> binarize -> detect grid -> warp ->
//! extract cells -> recognize digits -> interpret with the sudoku rules ->
//! solution overlay. Each stage is timed separately, and every stage has an
//! image the UI can show.

use std::time::Instant;

use serde::Serialize;

use crate::image_buf::FloatImage;
use crate::sudoku::engine::Board;
use crate::vision::binarize;
use crate::vision::cells::extract_cells;
use crate::vision::digits::{Template, build_all_templates, ncc_mask, normalize};
use crate::vision::grid::{
    BINARIZE_TOLERANCE, BINARIZE_WINDOW, GridCandidate, GridQuad, WARPED_SIZE, detect_grid_in,
    peak_validation, warped_line_bands,
};
use crate::vision::overlay::{Overlay, draw_overlay};
use crate::vision::stages::{as_rgb, binary_stage, cells_stage, lines_stage};
use crate::vision::warp::{is_valid_quad, warp_to_square};

/// Why a photo could not be processed.
#[derive(Debug)]
pub enum RunError {
    /// No sudoku grid was found in the photo.
    NoGrid,
}

impl std::fmt::Display for RunError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RunError::NoGrid => write!(formatter, "no sudoku grid was found in the photo"),
        }
    }
}

/// One pipeline run, with every stage image the UI displays.
pub struct PipelineOutput {
    /// Size of the photo the pipeline worked on.
    pub photo: (u32, u32),
    /// The detected grid corners in that photo, TL/TR/BR/BL.
    pub corners: GridQuad,
    /// 0..1: how grid-like the detected quad looked.
    pub grid_score: f32,
    /// Binary stage: the ink mask of the whole photo.
    pub binary: FloatImage,
    /// Lines stage: the warped grid with the detected lines highlighted.
    pub lines: FloatImage,
    /// Grid stage: the warped top-down grid.
    pub warped: FloatImage,
    /// Cells stage: the warped grid with the read cells framed by confidence.
    pub cells_view: FloatImage,
    /// The raw reading (0 = empty), before the sudoku rules judged it.
    pub recognized: [u8; 81],
    /// The clues the solution was derived from (0 = empty).
    pub clue_board: [u8; 81],
    /// Per-cell confidence of each reading (0 = empty cell).
    pub confidences: [f32; 81],
    /// How the sudoku rules judged the reading.
    pub interpretation: Interpretation,
    /// The solution when the clues pin exactly one.
    pub solution: Option<Board>,
    /// The photo with the outline and the solution drawn on it (RGB).
    pub overlay_image: FloatImage,
    /// Timings per stage, milliseconds.
    pub timing: StageTimings,
}

/// How the sudoku rules judged the reading.
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum Interpretation {
    /// The reading is a proper sudoku: the clues agree and the solution is
    /// unique.
    Clean,
    /// The reading broke the rules. The `dropped` least-confident readings
    /// were discarded and the solver recovered their digits.
    Repaired { dropped: usize },
    /// The clues agree with each other but allow several solutions: a clue
    /// is probably missing from the photo.
    Ambiguous,
    /// No small repair makes the reading a proper sudoku.
    Inconsistent,
}

#[derive(Debug, Clone, Serialize)]
pub struct StageTimings {
    pub detect_ms: f64,
    pub warp_ms: f64,
    pub cells_ms: f64,
    pub recognize_ms: f64,
    pub interpret_ms: f64,
}

/// The recognizer's score vector for one cell: probability-like values for
/// digits 1..=9 (index 0 = digit 1).
pub type DigitScores = [f32; 9];

/// Builds the templates once per process (lazy, single call site).
pub fn templates() -> &'static [Template] {
    use std::sync::OnceLock;
    static TEMPLATES: OnceLock<Vec<Template>> = OnceLock::new();
    TEMPLATES.get_or_init(build_all_templates)
}

/// The 81 cells as the compact notation (`.` = empty).
pub fn notation(cells: &[u8; 81]) -> String {
    cells
        .iter()
        .map(|&value| {
            if value == 0 {
                '.'
            } else {
                char::from(b'0' + value)
            }
        })
        .collect()
}

/// Converts a cell's NCC scores over the template set into a probability-like
/// score vector over digits 1..=9: softmax over the best NCC per digit.
fn score_vector(
    contents: &crate::vision::cells::CellContents,
    templates: &[Template],
) -> DigitScores {
    // The normalized cell mask is shared by every template.
    let normalized = normalize(contents);
    let mut best_per_digit = [f32::MIN; 9];
    for template in templates {
        let score = ncc_mask(&normalized, &template.mask);
        let digit_index = template.digit as usize - 1;
        best_per_digit[digit_index] = best_per_digit[digit_index].max(score);
    }
    // Softmax with a temperature: NCCs sit roughly in 0.3..0.9; the
    // temperature sharpens them into a probability-like distribution.
    let temperature = 0.05;
    let max = best_per_digit.iter().cloned().fold(f32::MIN, f32::max);
    let exps: Vec<f32> = best_per_digit
        .iter()
        .map(|&score| ((score - max) / temperature).exp())
        .collect();
    let total: f32 = exps.iter().sum();
    let mut scores = [0.0f32; 9];
    for (index, &exp) in exps.iter().enumerate() {
        scores[index] = exp / total;
    }
    scores
}

// ---- Interpretation ----------------------------------------------------------

/// What the interpretation decided.
struct Interpreted {
    interpretation: Interpretation,
    /// The clues the solution was derived from (0 = empty).
    clue_board: [u8; 81],
    solution: Option<Board>,
}

/// When two or three readings must be discarded at once, only this many of
/// the least-confident readings are combined.
const PAIR_POOL: usize = 10;
const TRIPLE_POOL: usize = 7;

/// Constraint-guided interpretation (after Mulamba et al., 2024).
///
/// One misread digit is enough to break a whole puzzle, and even a 99%-accurate
/// reader gets all 81 cells right only 44% of the time — so the raw reading
/// cannot be trusted as is. The sudoku rules decide instead: discard the
/// smallest set of readings that makes the rest a proper sudoku (unique
/// solution), trying the least-confident readings first. The solver then
/// recovers the discarded digits.
///
/// Clues that agree with each other but leave several solutions are a
/// different failure: discarding clues only loosens a puzzle, so no repair
/// can help and the reading is reported as ambiguous.
fn interpret(
    _scores: &[DigitScores; 81],
    recognized: &[u8; 81],
    confidences: &[f32; 81],
) -> Interpreted {
    if let Ok(board) = Board::new(recognized) {
        if board.is_uniquely_solvable() {
            return Interpreted {
                interpretation: Interpretation::Clean,
                clue_board: *recognized,
                solution: board.solve().ok(),
            };
        }
        return Interpreted {
            interpretation: Interpretation::Ambiguous,
            clue_board: *recognized,
            solution: None,
        };
    }

    // The readings, least confident first: a misread digit is the suspect,
    // and an uncertain one more so than a confident one.
    let mut read: Vec<usize> = (0..81).filter(|&index| recognized[index] != 0).collect();
    read.sort_by(|&a, &b| confidences[a].total_cmp(&confidences[b]));

    // A repair succeeds when the remaining clues form a proper sudoku.
    let repair = |dropped: &[usize]| -> Option<([u8; 81], Board)> {
        let mut clue_board = *recognized;
        for &index in dropped {
            clue_board[index] = 0;
        }
        let board = Board::new(&clue_board).ok()?;
        if board.count_solutions(2) != 1 {
            return None; // still contradictory, or no longer unique
        }
        Some((clue_board, board.solve().ok()?))
    };

    // One misread digit. Every reading is tried, confident ones included: a
    // digit can be wrong and still look crisp.
    for &index in &read {
        if let Some((clue_board, solution)) = repair(&[index]) {
            return Interpreted {
                interpretation: Interpretation::Repaired { dropped: 1 },
                clue_board,
                solution: Some(solution),
            };
        }
    }
    // Two and three misread digits, among the least-confident readings.
    for (pool_size, size) in [(PAIR_POOL, 2), (TRIPLE_POOL, 3)] {
        let pool = &read[..read.len().min(pool_size)];
        for dropped in drop_sets(pool, size, confidences) {
            if let Some((clue_board, solution)) = repair(&dropped) {
                return Interpreted {
                    interpretation: Interpretation::Repaired { dropped: size },
                    clue_board,
                    solution: Some(solution),
                };
            }
        }
    }
    Interpreted {
        interpretation: Interpretation::Inconsistent,
        clue_board: *recognized,
        solution: None,
    }
}

/// Every `size`-element subset of `pool`, least confident first (by the sum
/// of its readings' confidences).
fn drop_sets(pool: &[usize], size: usize, confidences: &[f32; 81]) -> Vec<Vec<usize>> {
    fn collect(
        pool: &[usize],
        size: usize,
        start: usize,
        current: &mut Vec<usize>,
        sets: &mut Vec<Vec<usize>>,
    ) {
        if current.len() == size {
            sets.push(current.clone());
            return;
        }
        for offset in start..pool.len() {
            current.push(pool[offset]);
            collect(pool, size, offset + 1, current, sets);
            current.pop();
        }
    }
    let mut sorted_pool = pool.to_vec();
    sorted_pool.sort_by(|&a, &b| confidences[a].total_cmp(&confidences[b]));
    let mut sets = Vec::new();
    collect(&sorted_pool, size, 0, &mut Vec::new(), &mut sets);
    sets.sort_by(|a, b| {
        let confidence = |set: &[usize]| set.iter().map(|&index| confidences[index]).sum::<f32>();
        confidence(a).total_cmp(&confidence(b))
    });
    sets
}

/// The confidence of each reading: its digit's score (0 for empty cells).
fn confidence_of(board: &[u8; 81], scores: &[DigitScores; 81]) -> [f32; 81] {
    let mut confidences = [0.0f32; 81];
    for (index, &digit) in board.iter().enumerate() {
        if digit >= 1 {
            confidences[index] = scores[index][digit as usize - 1];
        }
    }
    confidences
}

// ---- The pipeline ------------------------------------------------------------

/// Runs the full pipeline on a photo. `corners_override` skips grid detection
/// with corners given by the user (TL/TR/BR/BL, in photo pixels).
pub fn run(
    photo: &FloatImage,
    corners_override: Option<GridQuad>,
) -> Result<PipelineOutput, RunError> {
    // Detection and recognition work on the luminance; the overlay keeps the
    // colour of the original.
    let gray = FloatImage::from_gray(binarize::to_gray(photo), photo.width(), photo.height());

    // Detect: binarize, then find the grid quad in the ink mask.
    let detect_start = Instant::now();
    let mask = binarize::binarize(&gray, BINARIZE_WINDOW, BINARIZE_TOLERANCE);
    let binary = binary_stage(&mask, photo.width(), photo.height());
    let candidate = match corners_override {
        Some(corners) => {
            if !is_valid_quad(&corners) {
                return Err(RunError::NoGrid);
            }
            let (score, _) = peak_validation(&gray, &corners, WARPED_SIZE);
            GridCandidate { corners, score }
        }
        None => detect_grid_in(&gray, &mask).ok_or(RunError::NoGrid)?,
    };
    let detect_ms = elapsed_ms(detect_start);

    // Warp: the quad becomes a 450 x 450 top-down square.
    let warp_start = Instant::now();
    let warped = warp_to_square(&gray, &candidate.corners, WARPED_SIZE);
    let warp_ms = elapsed_ms(warp_start);

    // Detect line bands on the warped grid, for the Lines stage.
    let (rows, columns) = warped_line_bands(&warped);
    let lines = lines_stage(&warped, &rows, &columns);

    // Cells: 81 crops, grid-line fragments removed.
    let cells_start = Instant::now();
    let cells = extract_cells(&warped);
    let cells_ms = elapsed_ms(cells_start);

    // Recognize: every cell with ink is scored against the digit templates.
    let recognize_start = Instant::now();
    let templates = templates();
    let mut scores: [DigitScores; 81] = [[0.0; 9]; 81];
    let mut recognized = [0u8; 81];
    for (index, cell) in cells.iter().enumerate() {
        if let Some(contents) = cell {
            scores[index] = score_vector(contents, templates);
            let (best_digit, _) = scores[index]
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .expect("nine digit scores always have a maximum");
            recognized[index] = (best_digit + 1) as u8;
        }
        // A cell without ink stays empty: digit 0 and an all-zero score vector.
    }
    let confidences = confidence_of(&recognized, &scores);
    let cells_view = cells_stage(&warped, &recognized, &confidences);
    let recognize_ms = elapsed_ms(recognize_start);

    // Interpret: the sudoku rules judge the reading.
    let interpret_start = Instant::now();
    let interpreted = interpret(&scores, &recognized, &confidences);
    let interpret_ms = elapsed_ms(interpret_start);

    // Overlay: the solved cells (empty in the clue board) drawn back onto the
    // photo, in their cells, through the perspective.
    let solved_cells: Vec<(usize, usize, u8)> = interpreted
        .solution
        .as_ref()
        .map(|solution| {
            solution
                .cells()
                .iter()
                .zip(interpreted.clue_board.iter())
                .enumerate()
                .filter(|&(_, (&digit, &clue))| clue == 0 && digit != 0)
                .map(|(index, (&digit, _))| (index / 9, index % 9, digit))
                .collect()
        })
        .unwrap_or_default();
    let overlay_image = draw_overlay(
        &as_rgb(photo),
        &candidate.corners,
        WARPED_SIZE,
        &Overlay { solved_cells },
        &interpreted.clue_board,
    );

    Ok(PipelineOutput {
        photo: (photo.width(), photo.height()),
        corners: candidate.corners,
        grid_score: candidate.score,
        binary,
        lines,
        warped,
        cells_view,
        recognized,
        clue_board: interpreted.clue_board,
        confidences,
        interpretation: interpreted.interpretation,
        solution: interpreted.solution,
        overlay_image,
        timing: StageTimings {
            detect_ms,
            warp_ms,
            cells_ms,
            recognize_ms,
            interpret_ms,
        },
    })
}

/// Milliseconds passed since `start`.
fn elapsed_ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The Wikipedia example puzzle and its published solution.
    const PUZZLE: &str =
        "53..7....6..195....98....6.8...6...34..8.3..17...2...6.6....28....419..5....8..79";
    const SOLUTION: &str =
        "534678912672195348198342567859761423426853791713924856961537284287419635345286179";

    fn parse(text: &str) -> [u8; 81] {
        let board = Board::parse(text).unwrap();
        *board.cells()
    }

    /// Score vectors that read `board`, each cell with the confidence the
    /// closure gives it.
    fn scores_for(board: &[u8; 81], confidence: impl Fn(usize) -> f32) -> [DigitScores; 81] {
        let mut scores = [[0.0f32; 9]; 81];
        for (index, &digit) in board.iter().enumerate() {
            if digit == 0 {
                continue;
            }
            let sure = confidence(index);
            scores[index][digit as usize - 1] = sure;
            for (slot, value) in scores[index].iter_mut().enumerate() {
                if slot != digit as usize - 1 {
                    *value = (1.0 - sure) / 8.0;
                }
            }
        }
        scores
    }

    fn interpret_reading(recognized: &[u8; 81], confidence: impl Fn(usize) -> f32) -> Interpreted {
        let scores = scores_for(recognized, confidence);
        let confidences = confidence_of(recognized, &scores);
        interpret(&scores, recognized, &confidences)
    }

    #[test]
    fn a_clean_reading_is_solved_as_is() {
        let recognized = parse(PUZZLE);
        let interpreted = interpret_reading(&recognized, |_| 0.9);
        assert!(matches!(interpreted.interpretation, Interpretation::Clean));
        assert_eq!(interpreted.clue_board, recognized);
        let solution = interpreted.solution.expect("a clean puzzle is solved");
        assert_eq!(solution.cells(), &parse(SOLUTION));
    }

    #[test]
    fn one_uncertain_misread_digit_is_repaired() {
        let mut recognized = parse(PUZZLE);
        // Cell 0 truly holds 5. Reading it as 6 collides with the 6 at (1, 0).
        recognized[0] = 6;
        let interpreted =
            interpret_reading(&recognized, |index| if index == 0 { 0.4 } else { 0.9 });
        assert!(
            matches!(
                interpreted.interpretation,
                Interpretation::Repaired { dropped: 1 }
            ),
            "{:?}",
            interpreted.interpretation
        );
        assert_eq!(
            interpreted.clue_board[0], 0,
            "the misread must leave the clues"
        );
        let solution = interpreted.solution.expect("a repaired puzzle is solved");
        assert_eq!(solution.cells()[0], 5, "the solver recovers the true digit");
        assert_eq!(solution.cells(), &parse(SOLUTION));
    }

    #[test]
    fn a_confident_misread_digit_is_still_found() {
        // The wrong reading is the MOST confident one. Every reading is tried
        // as the single misread, not only the least confident ones.
        let mut recognized = parse(PUZZLE);
        recognized[0] = 6;
        let interpreted =
            interpret_reading(&recognized, |index| if index == 0 { 0.99 } else { 0.6 });
        assert!(matches!(
            interpreted.interpretation,
            Interpretation::Repaired { dropped: 1 }
        ));
        assert_eq!(interpreted.solution.unwrap().cells(), &parse(SOLUTION));
    }

    #[test]
    fn two_misread_digits_are_repaired_together() {
        // Cell 0 read as 6 (collides with (1, 0)) and cell 4 read as 9
        // (collides with (1, 4)). Discarding either one alone leaves a conflict.
        let mut recognized = parse(PUZZLE);
        recognized[0] = 6;
        recognized[4] = 9;
        let interpreted = interpret_reading(&recognized, |index| match index {
            0 => 0.4,
            4 => 0.5,
            _ => 0.9,
        });
        assert!(
            matches!(
                interpreted.interpretation,
                Interpretation::Repaired { dropped: 2 }
            ),
            "{:?}",
            interpreted.interpretation
        );
        assert_eq!(
            (interpreted.clue_board[0], interpreted.clue_board[4]),
            (0, 0)
        );
        assert_eq!(interpreted.solution.unwrap().cells(), &parse(SOLUTION));
    }

    #[test]
    fn clues_that_allow_several_solutions_are_ambiguous() {
        // Two clues agree with each other but pin nothing: no repair can help,
        // because discarding clues only loosens a puzzle.
        let mut recognized = [0u8; 81];
        recognized[0] = 1;
        recognized[1] = 2;
        let interpreted = interpret_reading(&recognized, |_| 0.9);
        assert!(matches!(
            interpreted.interpretation,
            Interpretation::Ambiguous
        ));
        assert!(interpreted.solution.is_none(), "no unique solution to show");
    }

    #[test]
    fn hopeless_readings_are_inconsistent() {
        // Two 5s in the first row, and nothing to fall back on.
        let mut recognized = [0u8; 81];
        recognized[0] = 5;
        recognized[1] = 5;
        let interpreted = interpret_reading(&recognized, |_| 0.9);
        assert!(matches!(
            interpreted.interpretation,
            Interpretation::Inconsistent
        ));
        assert!(interpreted.solution.is_none());
    }

    #[test]
    fn drop_sets_are_ordered_least_confident_first() {
        let mut confidences = [0.0f32; 81];
        confidences[3] = 0.2;
        confidences[7] = 0.5;
        confidences[9] = 0.9;
        let sets = drop_sets(&[9, 3, 7], 2, &confidences);
        // (3, 7) sums to 0.7, (3, 9) to 1.1, (7, 9) to 1.4.
        assert_eq!(sets, vec![vec![3, 7], vec![3, 9], vec![7, 9]]);
    }

    #[test]
    fn notation_uses_dots_for_empty_cells() {
        let mut cells = [0u8; 81];
        cells[0] = 1;
        cells[80] = 9;
        let text = notation(&cells);
        assert_eq!(text.len(), 81);
        assert!(text.starts_with('1') && text.ends_with('9'));
        assert_eq!(text.matches('.').count(), 79);
    }

    #[test]
    fn degenerate_corners_override_returns_error_instead_of_panicking() {
        let image = FloatImage::new(64, 64, 3);
        let degenerate = [(10.0, 10.0); 4];
        assert!(matches!(
            run(&image, Some(degenerate)),
            Err(RunError::NoGrid)
        ));
    }
}
