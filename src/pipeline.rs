//! The recognition pipeline: photo -> binarize -> detect grid -> warp ->
//! extract cells -> recognize digits -> interpret with sudoku constraints ->
//! solution overlay. Each stage is timed separately.

use std::time::Instant;

use serde::Serialize;

use crate::image_buf::FloatImage;
use crate::sudoku::engine::Board;
use crate::vision::cells::{CellContents, extract_cells};
use crate::vision::digits::{TEMPLATE_SIZE, Template, build_templates};
use crate::vision::grid::{GridCandidate, detect_grid};
use crate::vision::warp::warp_to_square;

/// One pipeline run, with every stage image the UI displays.
pub struct PipelineOutput {
    /// The warped 450x450 top-down grid.
    pub warped: FloatImage,
    /// The detected grid candidate (corners in the photo).
    pub corners: GridCandidate,
    /// The 81 cells in row-major order (None = empty cell).
    pub cells: Vec<Option<CellContents>>,
    /// The recognized grid (0 = empty), before sudoku correction.
    pub recognized: [u8; 81],
    /// The final grid after constraint-guided interpretation.
    pub board: [u8; 81],
    /// The solution if the final grid is solvable.
    pub solution: Option<Box<Board>>,
    /// Per-cell confidences of the final interpretation (0 = empty cell).
    pub confidences: [f32; 81],
    /// How the interpretation went.
    pub interpretation: Interpretation,
    /// Timings per stage, milliseconds.
    pub timing: StageTimings,
}

#[derive(Debug, Serialize)]
pub enum Interpretation {
    /// All 81 cells agreed with a proper sudoku.
    Consistent,
    /// The raw recognition violated the rules; the constraint-guided search
    /// repaired `repaired` cells.
    Repaired { repaired: usize },
    /// No consistent interpretation exists (the photo is not a proper sudoku).
    Inconsistent,
}

#[derive(Debug, Serialize)]
pub struct StageTimings {
    pub detect_ms: f64,
    pub warp_ms: f64,
    pub cells_ms: f64,
    pub recognize_ms: f64,
    pub interpret_ms: f64,
}

/// The recognizer's full score vector for one cell: probability-like values
/// for digits 1..=9 (index 0 = digit 1).
pub type DigitScores = [f32; 9];

/// Builds the templates once per process (lazy, single call site).
pub fn templates() -> &'static [Template] {
    use std::sync::OnceLock;
    static TEMPLATES: OnceLock<Vec<Template>> = OnceLock::new();
    TEMPLATES.get_or_init(|| build_templates(&[2, 3, 4, 5]))
}

/// Converts a cell's NCC scores over the template set into a probability-like
/// score vector over digits 1..=9: softmax over the best NCC per digit.
fn score_vector(contents: &CellContents, templates: &[Template]) -> DigitScores {
    // Best NCC per digit.
    let mut best_per_digit = [f32::MIN; 9];
    for template in templates {
        let ink_values: Vec<f32> = template.mask.iter().map(|&v| v as f32).collect();
        let normalized: Vec<f32> = crate::vision::digits::normalize(contents);
        let score = crate::vision::digits::ncc(&normalized, &ink_values);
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

/// Constraint-guided interpretation (Mulamba et al. 2024, simplified):
/// the raw argmax reading is often not a valid sudoku — one misread digit
/// breaks the puzzle, and even a 99%-accurate reader misreads a whole
/// 81-cell puzzle 44% of the time. The repair: drop the lowest-confidence
/// cells from the clue set (a dropped cell is exactly a perception-error
/// candidate), let the sudoku engine enumerate the completions of the
/// remaining clues, and pick the completion that maximizes the total
/// log-probability of ALL readings — including the dropped ones.
///
/// The loop drops at most `MAX_DROPPED` cells, one per round; the engine's
/// solution counting is capped at 8 completions, which keeps every round in
/// the microsecond range.
const MAX_DROPPED: usize = 14;

fn interpret(
    scores: &[DigitScores; 81],
    raw_board: &[u8; 81],
) -> (Interpretation, [u8; 81], [f32; 81], Option<Box<Board>>) {
    // raw_board comes from run(): ink cells argmax'd over their scores,
    // empty cells 0. The confidences are per reading.
    let confidences = confidence_of(raw_board, scores);

    // Raw reading already consistent? Done.
    if let Ok(board) = Board::new(raw_board)
        && board.is_uniquely_solvable()
    {
        let solution = board.solve().ok().map(Box::new);
        return (
            Interpretation::Consistent,
            *raw_board,
            confidences,
            solution,
        );
    }

    // Confidence order: cells sorted by their reading's probability — the
    // least confident readings are the misread candidates.
    let mut order: Vec<usize> = (0..81).collect();
    order.sort_by(|&a, &b| confidences[a].total_cmp(&confidences[b]));

    // Repair loop: drop the k lowest-confidence readings, keep the rest as
    // clues, and score the engine's completions by total log-probability
    // over ALL readings.
    let total_log_prob = |board: &[u8; 81]| -> f64 {
        scores
            .iter()
            .zip(board.iter())
            .map(|(cell_scores, &digit)| (cell_scores[digit as usize - 1] as f64).ln())
            .sum()
    };
    let mut best: Option<(f64, [u8; 81], usize)> = None;
    for dropped in 0..=MAX_DROPPED {
        let mut clue_board = [0u8; 81];
        for &index in order.iter().skip(dropped) {
            clue_board[index] = raw_board[index];
        }
        let Ok(clued) = Board::new(&clue_board) else {
            continue; // the remaining clues still conflict: drop more
        };
        let completions = clued.count_solutions(8);
        if completions == 0 {
            continue; // the remaining clues contradict: drop more
        }
        if let Ok(solution) = clued.solve() {
            let total = total_log_prob(solution.cells());
            if best
                .as_ref()
                .is_none_or(|(best_total, _, _)| total > *best_total)
            {
                best = Some((total, *solution.cells(), dropped));
            }
        }
        // A unique completion already pins the repair — deeper drops only
        // weaken the constraint.
        if completions == 1 {
            break;
        }
    }

    match best {
        Some((_, board, _dropped)) => {
            let repaired = raw_board
                .iter()
                .zip(board.iter())
                .filter(|(a, b)| *a != *b)
                .count();
            let interpretation = if repaired == 0 {
                Interpretation::Consistent
            } else {
                Interpretation::Repaired { repaired }
            };
            let solution = Board::new(&board)
                .ok()
                .filter(|board| board.is_uniquely_solvable())
                .and_then(|board| board.solve().ok())
                .map(Box::new);
            (interpretation, board, confidences, solution)
        }
        None => (Interpretation::Inconsistent, *raw_board, confidences, None),
    }
}

fn confidence_of(board: &[u8; 81], scores: &[DigitScores; 81]) -> [f32; 81] {
    let mut confidences = [0.0f32; 81];
    for index in 0..81 {
        let digit = board[index];
        if digit >= 1 {
            confidences[index] = scores[index][digit as usize - 1];
        }
    }
    confidences
}

/// Runs the full pipeline on a photo.
pub fn run(photo: &FloatImage) -> PipelineOutput {
    let detect_start = Instant::now();
    let corners = detect_grid(photo).expect("no sudoku grid found in the photo");
    let detect_ms = Instant::now().duration_since(detect_start).as_secs_f64() * 1000.0;

    let warp_start = Instant::now();
    let warped = warp_to_square(photo, &corners.corners, 450);
    let warp_ms = Instant::now().duration_since(warp_start).as_secs_f64() * 1000.0;

    let cells_start = Instant::now();
    let cells = extract_cells(&warped);
    let cells_ms = Instant::now().duration_since(cells_start).as_secs_f64() * 1000.0;

    let recognize_start = Instant::now();
    let templates = templates();
    let mut scores: [DigitScores; 81] = [[0.0; 9]; 81];
    let mut recognized = [0u8; 81];
    for (index, cell) in cells.iter().enumerate() {
        if let Some(contents) = cell {
            scores[index] = score_vector(contents, templates);
            // Argmax over the digit scores (1..=9).
            let (best_digit, _) = scores[index]
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap();
            recognized[index] = (best_digit + 1) as u8;
        }
        // else: no ink — the cell stays empty (0) and its score vector
        // stays all-zero, which the interpreter reads as "not a digit".
    }
    let recognize_ms = Instant::now().duration_since(recognize_start).as_secs_f64() * 1000.0;

    let interpret_start = Instant::now();
    let (interpretation, board, confidences, solution) = interpret(&scores, &recognized);
    let interpret_ms = Instant::now().duration_since(interpret_start).as_secs_f64() * 1000.0;

    PipelineOutput {
        warped,
        corners,
        cells,
        recognized,
        board,
        solution,
        confidences,
        interpretation,
        timing: StageTimings {
            detect_ms,
            warp_ms,
            cells_ms,
            recognize_ms,
            interpret_ms,
        },
    }
}

/// The template size, re-exported for tests.
pub const GRID_TEMPLATE_SIZE: usize = TEMPLATE_SIZE;
