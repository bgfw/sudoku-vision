//! The sudoku board and its solver.
//!
//! The solver is a backtracking search with bit-mask candidate tracking and
//! a most-constrained-cell-first order, which keeps even hard puzzles in the
//! microsecond range. The same search counts solutions (capped), which is
//! how uniqueness is decided — a proper sudoku has exactly one solution, and
//! the uniqueness check is what lets the vision side flag misread digits.
//!
//! The generator fills a grid with a randomized backtracking search and then
//! removes cells in random order while the uniqueness property survives; it
//! produces the puzzles used by the sample images and the tests.

use rand::Rng;
use rand::seq::SliceRandom;
use thiserror::Error;

/// One row-major cell value: 0 = empty, 1-9 = a placed digit.
pub type Cell = u8;

/// 81 cells.
pub const CELLS: usize = 81;

/// Why a puzzle could not be handled.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum EngineError {
    #[error("cells must contain values 0-9 (0 = empty)")]
    InvalidValue,
    #[error("the placed digits conflict with each other")]
    Conflict,
    #[error("the puzzle has no solution")]
    NoSolution,
    #[error("the puzzle has {0} solutions, so it is not a proper sudoku")]
    NotUnique(usize),
}

/// A 9 x 9 sudoku board.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Board {
    cells: [Cell; CELLS],
}

impl Board {
    /// Builds a board from row-major values (0 = empty). Rejects out-of-range
    /// values and immediately conflicting placements.
    pub fn new(cells: &[Cell]) -> Result<Self, EngineError> {
        if cells.len() != CELLS {
            return Err(EngineError::InvalidValue);
        }
        if cells.iter().any(|&value| value > 9) {
            return Err(EngineError::InvalidValue);
        }
        let board = Self {
            cells: cells.try_into().unwrap(),
        };
        if board.first_conflict().is_some() {
            return Err(EngineError::Conflict);
        }
        Ok(board)
    }

    /// Parses the compact puzzle notation used by the UI and the tests:
    /// 81 characters of digits and `.`/`0`/`-`/space for empties; all other
    /// whitespace is ignored.
    pub fn parse(text: &str) -> Result<Self, EngineError> {
        let cleaned: String = text.chars().filter(|c| !c.is_whitespace()).collect();
        if cleaned.len() != CELLS {
            return Err(EngineError::InvalidValue);
        }
        let mut cells = [0u8; CELLS];
        for (index, character) in cleaned.chars().enumerate() {
            cells[index] = match character {
                '1'..='9' => character as u8 - b'0',
                '.' | '0' | '-' | '_' => 0,
                _ => return Err(EngineError::InvalidValue),
            };
        }
        Self::new(&cells)
    }

    /// The row-major values (0 = empty).
    pub fn cells(&self) -> &[Cell; CELLS] {
        &self.cells
    }

    /// Number of placed digits.
    pub fn givens(&self) -> usize {
        self.cells.iter().filter(|&&value| value != 0).count()
    }

    /// Value at (`row`, `column`), both 0-8 (0 = empty).
    pub fn get(&self, row: usize, column: usize) -> Cell {
        self.cells[row * 9 + column]
    }

    pub fn set(&mut self, row: usize, column: usize, value: Cell) {
        self.cells[row * 9 + column] = value;
    }

    /// The first placement that shares a row, column or box with an equal
    /// value, if any. Used to produce a precise error and by tests.
    pub fn first_conflict(&self) -> Option<(usize, usize)> {
        #[allow(clippy::needless_range_loop)]
        for index in 0..CELLS {
            let value = self.cells[index];
            if value == 0 {
                continue;
            }
            let (row, column) = (index / 9, index % 9);
            // Same row.
            for column2 in 0..9 {
                if column2 != column && self.get(row, column2) == value {
                    return Some((row, column));
                }
            }
            // Same column.
            for row2 in 0..9 {
                if row2 != row && self.get(row2, column) == value {
                    return Some((row, column));
                }
            }
            // Same box.
            let (box_row, box_column) = (row / 3 * 3, column / 3 * 3);
            for row2 in box_row..box_row + 3 {
                for column2 in box_column..box_column + 3 {
                    if (row2 != row || column2 != column) && self.get(row2, column2) == value {
                        return Some((row, column));
                    }
                }
            }
        }
        None
    }

    /// Whether every cell holds a digit and no two conflict.
    pub fn is_solved(&self) -> bool {
        self.givens() == CELLS && self.first_conflict().is_none()
    }

    /// Solves the puzzle. Errors with [`EngineError::NoSolution`] when the
    /// constraints cannot be met.
    pub fn solve(&self) -> Result<Board, EngineError> {
        let mut solver = Solver::new(self.cells)?;
        solver
            .search(1)
            .into_iter()
            .next()
            .map(|cells| Board { cells })
            .ok_or(EngineError::NoSolution)
    }

    /// Counts solutions, stopping once `limit` are found. `limit = 2`
    /// answers "is this a proper sudoku?" — a proper puzzle counts exactly 1.
    pub fn count_solutions(&self, limit: usize) -> usize {
        match Solver::new(self.cells) {
            Ok(mut solver) => solver.search(limit).len(),
            Err(_) => 0,
        }
    }

    /// Whether the board has exactly one solution.
    pub fn is_uniquely_solvable(&self) -> bool {
        self.count_solutions(2) == 1
    }

    /// Generates a full, valid, solved grid.
    pub fn generate_solution(rng: &mut impl Rng) -> Board {
        let mut solver = Solver::new([0; CELLS]).expect("an empty board has no conflicts");
        let mut remaining: Vec<usize> = (0..CELLS).collect();
        assert!(
            solver.fill_random(&mut remaining, rng),
            "an empty grid always fills"
        );
        Board {
            cells: solver.cells,
        }
    }

    /// Generates a proper puzzle with roughly `target_givens` clues by
    /// removing cells from a full grid while the uniqueness property holds.
    /// Returns `(puzzle, solution)`.
    pub fn generate_puzzle(rng: &mut impl Rng, target_givens: usize) -> (Board, Board) {
        let solution = Self::generate_solution(rng);
        let mut puzzle = solution.clone();
        let mut order: Vec<usize> = (0..CELLS).collect();
        order.shuffle(rng);
        for index in order {
            if puzzle.givens() <= target_givens {
                break;
            }
            let removed = puzzle.cells[index];
            puzzle.cells[index] = 0;
            if puzzle.count_solutions(2) != 1 {
                puzzle.cells[index] = removed; // removal broke uniqueness
            }
        }
        (puzzle, solution)
    }
}

impl std::fmt::Display for Board {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for row in 0..9 {
            for column in 0..9 {
                let value = self.get(row, column);
                let character = if value == 0 {
                    '.'
                } else {
                    char::from(b'0' + value)
                };
                write!(formatter, "{character}")?;
            }
            if row != 8 {
                writeln!(formatter)?;
            }
        }
        Ok(())
    }
}

/// Bit-mask candidate tracker: for each row, column and box, the digits
/// already placed (bit `d` set = digit `d` used).
struct Solver {
    cells: [Cell; CELLS],
    rows: [u16; 9],
    columns: [u16; 9],
    boxes: [u16; 9],
    empties: Vec<usize>,
}

impl Solver {
    /// Builds the tracker, rejecting immediately conflicting placements.
    fn new(cells: [Cell; CELLS]) -> Result<Self, EngineError> {
        let mut solver = Self {
            cells,
            rows: [0; 9],
            columns: [0; 9],
            boxes: [0; 9],
            empties: Vec::new(),
        };
        for (index, &cell) in cells.iter().enumerate() {
            let value = cell as usize;
            if value == 0 {
                solver.empties.push(index);
                continue;
            }
            let bit = 1u16 << value;
            let (row, column) = (index / 9, index % 9);
            let box_index = (row / 3) * 3 + column / 3;
            if solver.rows[row] & bit != 0
                || solver.columns[column] & bit != 0
                || solver.boxes[box_index] & bit != 0
            {
                return Err(EngineError::Conflict);
            }
            solver.rows[row] |= bit;
            solver.columns[column] |= bit;
            solver.boxes[box_index] |= bit;
        }
        Ok(solver)
    }

    /// Candidates of the cell at `index`, as a bit-mask.
    fn candidates(&self, index: usize) -> u16 {
        let (row, column) = (index / 9, index % 9);
        let box_index = (row / 3) * 3 + column / 3;
        let used = self.rows[row] | self.columns[column] | self.boxes[box_index];
        !used & 0b11_1111_1110 // digits 1..=9 only
    }

    /// Places `value` at `index` and updates the masks.
    fn place(&mut self, index: usize, value: u8) {
        let bit = 1u16 << value;
        let (row, column) = (index / 9, index % 9);
        let box_index = (row / 3) * 3 + column / 3;
        self.rows[row] |= bit;
        self.columns[column] |= bit;
        self.boxes[box_index] |= bit;
        self.cells[index] = value;
    }

    /// Removes the digit at `index`, restoring the masks.
    fn unplace(&mut self, index: usize) {
        let value = self.cells[index] as usize;
        let bit = !(1u16 << value);
        let (row, column) = (index / 9, index % 9);
        let box_index = (row / 3) * 3 + column / 3;
        self.rows[row] &= bit;
        self.columns[column] &= bit;
        self.boxes[box_index] &= bit;
        self.cells[index] = 0;
    }

    /// The empty cell with the fewest candidates (most constrained first),
    /// from the slice of not-yet-filled empties.
    fn most_constrained(&self, remaining: &[usize]) -> Option<usize> {
        let mut best: Option<(usize, usize)> = None; // (position in slice, count)
        for (position, &index) in remaining.iter().enumerate() {
            let count = self.candidates(index).count_ones() as usize;
            if count == 0 {
                return Some(position); // dead end — fail fast
            }
            if best.is_none() || count < best.unwrap().1 {
                best = Some((position, count));
            }
        }
        best.map(|(position, _)| position)
    }

    /// Backtracking search that collects up to `limit` solutions.
    fn search(&mut self, limit: usize) -> Vec<[Cell; CELLS]> {
        let mut solutions = Vec::new();
        let mut remaining = self.empties.clone();
        self.search_recursive(&mut remaining, limit, &mut solutions);
        solutions
    }

    fn search_recursive(
        &mut self,
        remaining: &mut Vec<usize>,
        limit: usize,
        solutions: &mut Vec<[Cell; CELLS]>,
    ) {
        if solutions.len() >= limit {
            return;
        }
        // Constraint propagation: any cell with exactly one candidate is
        // forced, so place it immediately and cascade. A cell with zero
        // candidates is a dead end. Without this, counting solutions on
        // near-minimal puzzles exhausts an enormous search tree.
        let mut propagated: Vec<(usize, u8)> = Vec::new();
        let dead = loop {
            let mut progress = false;
            let mut dead = false;
            for position in (0..remaining.len()).rev() {
                let index = remaining[position];
                let candidates = self.candidates(index);
                if candidates == 0 {
                    dead = true;
                    break;
                }
                if candidates.count_ones() == 1 {
                    let value = candidates.trailing_zeros() as u8;
                    remaining.swap_remove(position);
                    self.place(index, value);
                    propagated.push((index, value));
                    progress = true;
                }
            }
            if dead || !progress {
                break dead;
            }
        };

        if !dead {
            if remaining.is_empty() {
                solutions.push(self.cells);
            } else {
                // Most-constrained cell first: fewer candidates means earlier
                // failure and a much smaller search tree. After propagation
                // every remaining cell has at least two candidates.
                let Some(position) = self.most_constrained(remaining) else {
                    unreachable!("non-empty remaining always yields a cell");
                };
                let index = remaining.swap_remove(position);
                let candidates = self.candidates(index);
                for value in 1..=9u8 {
                    if candidates & (1u16 << value) == 0 {
                        continue;
                    }
                    self.place(index, value);
                    self.search_recursive(remaining, limit, solutions);
                    self.unplace(index);
                    if solutions.len() >= limit {
                        break;
                    }
                }
                remaining.push(index);
            }
        }

        // Undo this branch's propagated placements, newest first.
        for &(index, _) in propagated.iter().rev() {
            self.unplace(index);
            remaining.push(index);
        }
    }

    /// Fills the board completely, choosing among the candidates in random
    /// order. Constraint propagation plus the most-constrained-first order
    /// keep this in the microsecond range, unlike a naive row-by-row fill.
    fn fill_random(&mut self, remaining: &mut Vec<usize>, rng: &mut impl Rng) -> bool {
        // Propagate forced cells first; a dead end aborts this branch.
        let mut propagated: Vec<(usize, u8)> = Vec::new();
        let dead = loop {
            let mut progress = false;
            let mut dead = false;
            for position in (0..remaining.len()).rev() {
                let index = remaining[position];
                let candidates = self.candidates(index);
                if candidates == 0 {
                    dead = true;
                    break;
                }
                if candidates.count_ones() == 1 {
                    let value = candidates.trailing_zeros() as u8;
                    remaining.swap_remove(position);
                    self.place(index, value);
                    propagated.push((index, value));
                    progress = true;
                }
            }
            if dead || !progress {
                break dead;
            }
        };
        if dead {
            for &(index, _) in propagated.iter().rev() {
                self.unplace(index);
                remaining.push(index);
            }
            return false;
        }
        if remaining.is_empty() {
            return true;
        }
        let Some(position) = self.most_constrained(remaining) else {
            unreachable!("non-empty remaining always yields a cell");
        };
        let index = remaining.swap_remove(position);
        let candidates: Vec<u8> = (1..=9u8)
            .filter(|&value| self.candidates(index) & (1u16 << value) != 0)
            .collect();
        let mut choices = candidates;
        choices.shuffle(rng);
        for &value in &choices {
            self.place(index, value);
            if self.fill_random(remaining, rng) {
                return true;
            }
            self.unplace(index);
        }
        remaining.push(index);
        for &(index, _) in propagated.iter().rev() {
            self.unplace(index);
            remaining.push(index);
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The classic example puzzle from Wikipedia's sudoku article, with its
    /// published solution. The hand-computed reference for every solver test.
    const WIKIPEDIA_PUZZLE: &str = "\
        53..7....\
        6..195...\
        .98....6.\
        8...6...3\
        4..8.3..1\
        7...2...6\
        .6....28.\
        ...419..5\
        ....8..79";

    const WIKIPEDIA_SOLUTION: &str = "\
        534678912\
        672195348\
        198342567\
        859761423\
        426853791\
        713924856\
        961537284\
        287419635\
        345286179";

    #[test]
    fn parse_and_display_round_trip() {
        let board = Board::parse(WIKIPEDIA_PUZZLE).unwrap();
        assert_eq!(board.givens(), 30);
        // Display prints one row per line; the constants are single-line.
        let rendered: String = board.to_string().chars().filter(|&c| c != '\n').collect();
        assert_eq!(rendered, WIKIPEDIA_PUZZLE);
    }

    #[test]
    fn parse_rejects_wrong_lengths_and_bad_characters() {
        assert_eq!(Board::parse("53..7"), Err(EngineError::InvalidValue));
        assert_eq!(
            Board::parse(&("5".repeat(80) + "x")),
            Err(EngineError::InvalidValue)
        );
    }

    #[test]
    fn conflicting_placements_are_rejected() {
        // Two 5s in the first row.
        let mut cells = [0u8; 81];
        cells[0] = 5;
        cells[1] = 5;
        assert_eq!(Board::new(&cells), Err(EngineError::Conflict));
    }

    #[test]
    fn solves_the_reference_puzzle_exactly() {
        let board = Board::parse(WIKIPEDIA_PUZZLE).unwrap();
        let solution = board.solve().unwrap();
        let rendered: String = solution
            .to_string()
            .chars()
            .filter(|&c| c != '\n')
            .collect();
        assert_eq!(rendered, WIKIPEDIA_SOLUTION);
        assert!(solution.is_solved());
    }

    #[test]
    fn reference_puzzle_is_unique() {
        let board = Board::parse(WIKIPEDIA_PUZZLE).unwrap();
        assert_eq!(board.count_solutions(2), 1);
        assert!(board.is_uniquely_solvable());
    }

    #[test]
    fn unsolvable_puzzle_reports_no_solution() {
        // Column 0 = [1..8, .] and row 8 = [., 9, .]: the bottom-left cell
        // sees 1..8 in its column and 9 in its row, so it has no candidate.
        // No placement conflicts at construction time — the contradiction is
        // only discovered by the search.
        let mut cells = [0u8; 81];
        for row in 0..8usize {
            cells[row * 9] = (row + 1) as u8;
        }
        cells[8 * 9 + 1] = 9;
        let board = Board::new(&cells).unwrap();
        assert_eq!(board.solve(), Err(EngineError::NoSolution));
    }

    #[test]
    fn deadly_pattern_counts_exactly_two_solutions() {
        // A "deadly pattern": a 2x2 rectangle of one solved grid where the
        // values read a,b on one row and b,a on the other. Removing those
        // four cells leaves exactly two solutions (the two swaps) — the
        // uniqueness check must see both and stop there.
        let solution = Board::parse(WIKIPEDIA_SOLUTION).unwrap();
        let rectangle = find_deadly_rectangle(&solution)
            .expect("the reference solution contains a deadly rectangle");
        let mut puzzle = solution.clone();
        for &index in &rectangle {
            puzzle.cells[index] = 0;
        }
        assert_eq!(puzzle.count_solutions(3), 2);
        assert!(!puzzle.is_uniquely_solvable());
        // Both interpretations are valid boards, and they differ.
        let solver_solutions = {
            let mut solver = Solver::new(puzzle.cells).unwrap();
            solver.search(3)
        };
        assert_eq!(solver_solutions.len(), 2);
        assert_ne!(solver_solutions[0], solver_solutions[1]);
    }

    /// Searches a solved grid for a "deadly pattern": a 2x2 rectangle whose
    /// values read a,b over b,a **and whose four cells live in exactly two
    /// boxes** (the rows stay in one band while the columns cross two, or
    /// the other way round). Only then are both swaps valid — a rectangle
    /// spread over four boxes forces every cell, and the puzzle stays unique.
    fn find_deadly_rectangle(solution: &Board) -> Option<[usize; 4]> {
        let same_band_rows = |row1: usize, row2: usize| row1 / 3 == row2 / 3;
        let same_band_columns = |column1: usize, column2: usize| column1 / 3 == column2 / 3;
        for row1 in 0..9usize {
            for row2 in (row1 + 1)..9usize {
                for column1 in 0..9usize {
                    for column2 in (column1 + 1)..9usize {
                        let a = solution.get(row1, column1);
                        let b = solution.get(row1, column2);
                        let two_boxes =
                            same_band_rows(row1, row2) != same_band_columns(column1, column2);
                        if two_boxes
                            && a != b
                            && solution.get(row2, column1) == b
                            && solution.get(row2, column2) == a
                        {
                            return Some([
                                row1 * 9 + column1,
                                row1 * 9 + column2,
                                row2 * 9 + column1,
                                row2 * 9 + column2,
                            ]);
                        }
                    }
                }
            }
        }
        None
    }

    #[test]
    fn generator_produces_valid_unique_puzzles() {
        let mut rng = rand::rng();
        for _ in 0..5 {
            let (puzzle, solution) = Board::generate_puzzle(&mut rng, 32);
            assert!(solution.is_solved());
            assert!(puzzle.is_uniquely_solvable());
            assert_eq!(puzzle.solve().unwrap(), solution);
            assert!(
                puzzle.givens() >= 20,
                "too few clues survived: {}",
                puzzle.givens()
            );
        }
    }

    #[test]
    fn generated_solutions_are_valid_grids() {
        let mut rng = rand::rng();
        for _ in 0..5 {
            let solution = Board::generate_solution(&mut rng);
            assert!(solution.is_solved());
            // Every row is a permutation of 1..9.
            for row in 0..9 {
                let mut seen = [false; 10];
                for column in 0..9 {
                    let value = solution.get(row, column) as usize;
                    assert!((1..=9).contains(&value));
                    assert!(!seen[value], "row {row} repeats {value}");
                    seen[value] = true;
                }
            }
        }
    }
}
