//! Sudoku Vision: upload a photo of a sudoku puzzle and the app finds the
//! grid, reads the digits, solves the puzzle, and draws the solution back
//! onto the photo.
//!
//! The image algorithms are written from scratch in this crate. External
//! crates are only used to decode and encode images, for seeded random
//! numbers, and to run the web server.

pub mod api;
pub mod image_buf;
pub mod ops;
pub mod pipeline;
pub mod sudoku;
pub mod vision;
