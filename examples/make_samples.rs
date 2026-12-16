//! Generates synthetic sudoku-puzzle photos in `samples/` together with their
//! ground-truth clue grids and verified solutions.
//!
//! Usage:
//!   cargo run --example make_samples
//!   cargo run --example make_samples -- --fixed-seeds

use std::fs;
use std::path::Path;

use rand::{Rng, SeedableRng};
use serde::Serialize;
use sudoku_vision::image_buf::encode_png;
use sudoku_vision::pipeline;
use sudoku_vision::sudoku::engine::Board;
use sudoku_vision::vision::render::{RenderOptions, render_puzzle};

#[derive(Serialize)]
struct SampleRecord {
    filename: String,
    preset: String,
    seed: u64,
    givens: usize,
    puzzle: String,
    solution: String,
}

fn main() -> anyhow::Result<()> {
    let fixed = std::env::args().any(|arg| arg == "--fixed-seeds");
    let out_dir = Path::new("samples");
    fs::create_dir_all(out_dir)?;

    let presets: [(&str, &str, u64); 6] = [
        ("01_clean.png", "clean", 101),
        ("02_tilted.png", "tilted", 202),
        ("03_thick_border.png", "thick_border", 303),
        ("04_broken_lines.png", "broken_lines", 404),
        ("05_broken_outer.png", "broken_outer", 505),
        ("06_noisy.png", "noisy", 606),
    ];

    let mut os_rng = rand::rng();
    let mut records = Vec::with_capacity(presets.len());
    let mut text_summary = String::new();

    for (filename, preset, default_seed) in presets {
        let seed = if fixed { default_seed } else { os_rng.random() };
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        let givens_target = rng.random_range(30..=36);
        let (puzzle, solution) = Board::generate_puzzle(&mut rng, givens_target);

        let digits: Vec<(usize, usize, u8)> = puzzle
            .cells()
            .iter()
            .enumerate()
            .filter(|&(_, &digit)| digit != 0)
            .map(|(index, &digit)| (index / 9, index % 9, digit))
            .collect();

        let mut options = RenderOptions::new().seed(seed).digits(digits);
        options = match preset {
            "clean" => options.tilt(0.0).noise_sigma(1.0),
            "tilted" => options.tilt(0.06).noise_sigma(2.5),
            "thick_border" => options.tilt(0.04).border_thickness(3.0).noise_sigma(2.0),
            "broken_lines" => options.tilt(0.04).broken_lines(0.15).noise_sigma(2.5),
            "broken_outer" => options
                .broken_outer(0.35)
                .broken_lines(0.10)
                .noise_sigma(2.5),
            "noisy" => options.tilt(0.05).noise_sigma(8.0),
            _ => options,
        };

        let rendered = render_puzzle(540, 540, &options);
        let png = encode_png(&rendered.image.to_rgb8())?;
        fs::write(out_dir.join(filename), png)?;

        let puzzle_str = pipeline::notation(puzzle.cells());
        let solution_str = pipeline::notation(solution.cells());

        println!(
            "{filename:<22} preset={preset:<13} seed={seed:<20} givens={}",
            puzzle.givens()
        );
        println!("  puzzle:   {puzzle_str}");
        println!("  solution: {solution_str}");

        text_summary.push_str(&format!(
            "=== {filename} ({preset}, seed={seed}, givens={}) ===\nPuzzle:\n{puzzle}\nSolution:\n{solution}\n",
            puzzle.givens()
        ));

        records.push(SampleRecord {
            filename: filename.to_string(),
            preset: preset.to_string(),
            seed,
            givens: puzzle.givens(),
            puzzle: puzzle_str,
            solution: solution_str,
        });
    }

    fs::write(
        out_dir.join("manifest.json"),
        serde_json::to_string_pretty(&records)?,
    )?;
    fs::write(out_dir.join("solutions.txt"), text_summary)?;
    println!("Wrote 6 random sample photos + manifest.json + solutions.txt to samples/");
    Ok(())
}
