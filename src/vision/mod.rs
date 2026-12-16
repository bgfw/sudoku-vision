//! The vision pipeline: photo -> solved puzzle. Every stage is a module with
//! one job, and the pipeline times each stage separately.

pub mod binarize;
pub mod cells;
pub mod digits;
pub mod grid;
pub mod overlay;
pub mod render;
pub mod stages;
pub mod warp;
