//! HTTP handlers, the routes, and the JSON types exchanged with the browser.

use std::time::Instant;

use axum::{
    Router,
    extract::DefaultBodyLimit,
    extract::Query,
    extract::multipart::{Multipart, MultipartRejection},
    extract::rejection::JsonRejection,
    http::{StatusCode, header},
    response::{Html, IntoResponse, Json, Response},
    routing::{get, post},
};
use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64};
use rand::{Rng as _, SeedableRng};
use serde::{Deserialize, Serialize};
use tower_http::trace::TraceLayer;

use crate::image_buf::{self, FloatImage};
use crate::pipeline::{self, Interpretation, RunError};
use crate::sudoku::engine::{Board, EngineError};
use crate::vision::grid::GridQuad;
use crate::vision::render::{RenderOptions, render_puzzle};
use axum::extract::multipart::MultipartError;

/// The whole request may be a little larger than a puzzle photo, to leave
/// room for the multipart envelope around it. Photos are up to 10 MB.
const MAX_BODY_BYTES: usize = 10 * 1024 * 1024 + 64 * 1024;

/// All routes: the embedded web page and the JSON API under `/api`.
pub fn router() -> Router {
    Router::new()
        .route("/", get(index))
        .route("/output.css", get(stylesheet))
        .route("/app.js", get(script))
        .route("/case-study.jpg", get(case_photo))
        .route("/api/health", get(health))
        .route("/api/random-sample", get(random_sample))
        .route("/api/solve-text", post(solve_text))
        .route("/api/solve", post(solve))
        .layer(DefaultBodyLimit::max(MAX_BODY_BYTES))
        .layer(TraceLayer::new_for_http())
}

// ---- Web page ---------------------------------------------------------------

async fn index() -> Html<&'static str> {
    Html(include_str!("../web/index.html"))
}

async fn case_photo() -> impl IntoResponse {
    (
        [(header::CONTENT_TYPE, "image/jpeg")],
        include_bytes!("../real-sudoku-photos/image90.jpg").as_slice(),
    )
}

async fn stylesheet() -> Response {
    embedded("text/css; charset=utf-8", include_str!("../web/output.css"))
}

async fn script() -> Response {
    embedded(
        "text/javascript; charset=utf-8",
        include_str!("../web/app.js"),
    )
}

/// Serves an embedded file with the right content type. Caching is turned
/// off so a browser reload always shows the files that are in the binary.
fn embedded(content_type: &'static str, body: &'static str) -> Response {
    let headers = [
        (header::CONTENT_TYPE, content_type),
        (header::CACHE_CONTROL, "no-cache"),
    ];
    (headers, body).into_response()
}

// ---- API --------------------------------------------------------------------

/// Answer of `GET /api/health`.
#[derive(Serialize)]
struct Health {
    status: &'static str,
}

async fn health() -> Json<Health> {
    Json(Health { status: "ok" })
}

#[derive(Deserialize)]
struct RandomSampleQuery {
    preset: Option<String>,
}

#[derive(Serialize)]
struct RandomSampleResponse {
    preset: String,
    seed: u64,
    givens: usize,
    puzzle: String,
    expected_solution: String,
    photo: String,
}

/// `GET /api/random-sample`: generates a fresh random unique Sudoku puzzle,
/// renders it as a synthetic photo under the requested degradation preset, and
/// returns both the PNG and its ground-truth puzzle/solution.
async fn random_sample(
    Query(query): Query<RandomSampleQuery>,
) -> Result<Json<RandomSampleResponse>, ApiError> {
    let requested = query.preset.unwrap_or_else(|| "random".to_string());
    let response =
        tokio::task::spawn_blocking(move || -> Result<RandomSampleResponse, ApiError> {
            let mut os_rng = rand::rng();
            let seed: u64 = os_rng.random();
            let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
            let presets = [
                "clean",
                "tilted",
                "thick",
                "broken_lines",
                "broken_outer",
                "noisy",
            ];
            let preset = match requested.as_str() {
                "clean" | "tilted" | "thick" | "broken_lines" | "broken_outer" | "noisy" => {
                    requested
                }
                _ => presets[rng.random_range(0..presets.len())].to_string(),
            };
            let target_givens = rng.random_range(30..=36);
            let (puzzle, expected_solution) = Board::generate_puzzle(&mut rng, target_givens);
            let digits: Vec<(usize, usize, u8)> = puzzle
                .cells()
                .iter()
                .enumerate()
                .filter(|&(_, &digit)| digit != 0)
                .map(|(index, &digit)| (index / 9, index % 9, digit))
                .collect();

            let mut options = RenderOptions::new().seed(seed).digits(digits);
            options = match preset.as_str() {
                "clean" => options.tilt(0.0).noise_sigma(1.0),
                "tilted" => options.tilt(0.06).noise_sigma(2.5),
                "thick" => options.tilt(0.04).border_thickness(3.0).noise_sigma(2.0),
                "broken_lines" => options.tilt(0.04).broken_lines(0.15).noise_sigma(2.5),
                "broken_outer" => options
                    .broken_outer(0.35)
                    .broken_lines(0.10)
                    .noise_sigma(2.5),
                "noisy" => options.tilt(0.05).noise_sigma(8.0),
                _ => options,
            };

            let rendered = render_puzzle(540, 540, &options);
            let png = encode_stage_png(&rendered.image, "random sample photo")?;
            Ok(RandomSampleResponse {
                preset,
                seed,
                givens: puzzle.givens(),
                puzzle: pipeline::notation(puzzle.cells()),
                expected_solution: pipeline::notation(expected_solution.cells()),
                photo: png,
            })
        })
        .await
        .map_err(|err| ApiError::internal(format!("random sample task failed: {err}")))??;

    Ok(Json(response))
}

/// Body of `POST /api/solve-text`: the puzzle in the compact 81-character
/// notation (`.` for empties).
#[derive(Deserialize)]
struct SolveTextRequest {
    puzzle: String,
}

/// Answer of `POST /api/solve-text`.
#[derive(Serialize)]
struct SolveTextResponse {
    /// Whether a valid completion exists.
    solved: bool,
    /// Whether the puzzle has exactly one solution (a proper sudoku).
    unique: bool,
    /// How many solutions exist, counted up to 2.
    solution_count: usize,
    /// The solved board in the same 81-character notation, or `null`.
    solution: Option<String>,
    /// Number of clue digits in the request.
    givens: usize,
    /// Solver time in milliseconds.
    time_ms: f64,
    /// Human-readable explanation when the puzzle could not be solved.
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
}

/// `POST /api/solve-text`: solves a typed puzzle with the pure engine. This
/// is the engine milestone; the photo pipeline plugs into `/api/solve` when
/// the vision work lands.
async fn solve_text(
    request: Result<Json<SolveTextRequest>, JsonRejection>,
) -> Result<Json<SolveTextResponse>, ApiError> {
    // Taking the extractor as a Result keeps every error shape JSON: a
    // malformed body becomes our {"error": ...} instead of axum's text.
    let Json(request) = request
        .map_err(|rejection| ApiError::with_status(rejection.status(), rejection.body_text()))?;
    let board = Board::parse(&request.puzzle).map_err(|error| {
        ApiError::bad_request(format!(
            "the puzzle must be 81 characters of digits and dots: {error}"
        ))
    })?;
    let givens = board.givens();

    let start = Instant::now();
    let solved_board = board.solve();
    let solution_count = board.count_solutions(2);
    let time_ms = start.elapsed().as_secs_f64() * 1000.0;

    match solved_board {
        Ok(solution) => {
            // The compact notation, no row newlines: the UI indexes it flat.
            let mut text = solution.to_string();
            text.retain(|character| character != '\n');
            Ok(Json(SolveTextResponse {
                solved: true,
                unique: solution_count == 1,
                solution_count,
                solution: Some(text),
                givens,
                time_ms,
                error: None,
            }))
        }
        Err(EngineError::NoSolution) => Ok(Json(SolveTextResponse {
            solved: false,
            unique: false,
            solution_count: 0,
            solution: None,
            givens,
            time_ms,
            error: Some("these clues contradict each other; no completion exists".to_string()),
        })),
        Err(error) => Err(ApiError::bad_request(error.to_string())),
    }
}

/// Answer of `POST /api/solve`.
#[derive(Serialize)]
struct SolveResponse {
    /// Original processed photo dimensions `[width, height]`.
    photo: [u32; 2],
    /// Detected (or overridden) quad corners TL/TR/BR/BL in photo pixels.
    corners: [[f32; 2]; 4],
    /// 0..1 quality score of the detected grid.
    grid_score: f32,
    /// Binary ink mask stage image (base64 PNG).
    binary: String,
    /// Warped grid with detected line bands highlighted (base64 PNG).
    lines: String,
    /// The warped top-down grid (base64 PNG).
    warped: String,
    /// Warped grid with cell confidence frames (base64 PNG).
    cells_view: String,
    /// The photo with the detected grid outline and solution drawn on it
    /// (base64 PNG, RGB).
    overlay: String,
    /// The recognized grid in the 81-character notation.
    recognized: String,
    /// The final clue board in the same notation (after any constraint repair).
    board: String,
    /// The solution in the same notation, or `null`.
    solution: Option<String>,
    /// Per-cell confidences, flattened (0 = empty cell).
    confidences: Vec<f32>,
    /// How the interpretation went.
    interpretation: Interpretation,
    /// Timings per stage, milliseconds.
    timing: crate::pipeline::StageTimings,
    /// Total time on the server, milliseconds.
    time_ms: f64,
}

fn encode_stage_png(image: &FloatImage, label: &str) -> Result<String, ApiError> {
    let bytes = image_buf::encode_png(&image.to_rgb8())
        .map_err(|err| ApiError::internal(format!("could not encode {label}: {err}")))?;
    Ok(BASE64.encode(bytes))
}

fn parse_corners_field(raw: &str) -> Result<GridQuad, ApiError> {
    let pts: [[f32; 2]; 4] = serde_json::from_str(raw)
        .map_err(|err| ApiError::bad_request(format!("invalid `corners` JSON: {err}")))?;
    if pts.iter().any(|p| !p[0].is_finite() || !p[1].is_finite()) {
        return Err(ApiError::bad_request(
            "`corners` contains non-finite coordinates",
        ));
    }
    Ok([
        (pts[0][0], pts[0][1]),
        (pts[1][0], pts[1][1]),
        (pts[2][0], pts[2][1]),
        (pts[3][0], pts[3][1]),
    ])
}

/// `POST /api/solve`: multipart with an `image` file and optional `corners`
/// JSON override (`[[x,y], ...]`). Runs the full vision pipeline and returns
/// every stage image plus the solution.
async fn solve(
    multipart: Result<Multipart, MultipartRejection>,
) -> Result<Json<SolveResponse>, ApiError> {
    let mut multipart = multipart
        .map_err(|rejection| ApiError::with_status(rejection.status(), rejection.body_text()))?;
    let mut upload: Option<axum::body::Bytes> = None;
    let mut corners_raw: Option<String> = None;
    while let Some(field) = multipart.next_field().await.map_err(multipart_error)? {
        match field.name() {
            Some("image") => {
                upload = Some(field.bytes().await.map_err(multipart_error)?);
            }
            Some("corners") => {
                corners_raw = Some(field.text().await.map_err(multipart_error)?);
            }
            _ => {}
        }
    }
    let upload = upload.ok_or_else(|| ApiError::bad_request("the request has no `image` field"))?;
    if upload.len() > MAX_BODY_BYTES {
        return Err(ApiError::with_status(
            StatusCode::PAYLOAD_TOO_LARGE,
            "the photo is larger than the 10 MB limit",
        ));
    }
    let corners_override = match corners_raw {
        Some(raw) if !raw.trim().is_empty() => Some(parse_corners_field(&raw)?),
        _ => None,
    };

    let start = std::time::Instant::now();
    let response = tokio::task::spawn_blocking(move || -> Result<SolveResponse, ApiError> {
        let rgb = image_buf::decode_upload(&upload)?;
        let image = FloatImage::from_rgb8(&rgb);
        let output = pipeline::run(&image, corners_override).map_err(|err| match err {
            RunError::NoGrid => {
                ApiError::with_status(StatusCode::UNPROCESSABLE_ENTITY, err.to_string())
            }
        })?;

        let binary = encode_stage_png(&output.binary, "the binary stage")?;
        let lines = encode_stage_png(&output.lines, "the lines stage")?;
        let warped = encode_stage_png(&output.warped, "the warped grid")?;
        let cells_view = encode_stage_png(&output.cells_view, "the cells stage")?;
        let overlay = encode_stage_png(&output.overlay_image, "the overlay")?;

        Ok(SolveResponse {
            photo: [output.photo.0, output.photo.1],
            corners: output.corners.map(|(x, y)| [x, y]),
            grid_score: output.grid_score,
            binary,
            lines,
            warped,
            cells_view,
            overlay,
            recognized: pipeline::notation(&output.recognized),
            board: pipeline::notation(&output.clue_board),
            solution: output
                .solution
                .as_ref()
                .map(|solved| pipeline::notation(solved.cells())),
            confidences: output.confidences.to_vec(),
            interpretation: output.interpretation,
            timing: output.timing,
            time_ms: start.elapsed().as_secs_f64() * 1000.0,
        })
    })
    .await
    .map_err(|err| ApiError::internal(format!("the processing task failed: {err}")))??;

    Ok(Json(response))
}

/// Turns a multipart reading error into a JSON error with the same status.
fn multipart_error(err: MultipartError) -> ApiError {
    if err.status() == StatusCode::PAYLOAD_TOO_LARGE {
        return ApiError::with_status(
            StatusCode::PAYLOAD_TOO_LARGE,
            "the upload is larger than 10 MB",
        );
    }
    ApiError::with_status(err.status(), err.body_text())
}

// ---- Errors -----------------------------------------------------------------

/// Body sent for every failed request.
#[derive(Serialize)]
struct ErrorBody {
    error: String,
}

/// An error that becomes a JSON response with a matching status code.
struct ApiError {
    status: StatusCode,
    message: String,
}

impl ApiError {
    fn with_status(status: StatusCode, message: impl Into<String>) -> Self {
        Self {
            status,
            message: message.into(),
        }
    }

    fn bad_request(message: impl Into<String>) -> Self {
        Self::with_status(StatusCode::BAD_REQUEST, message)
    }

    fn internal(message: impl Into<String>) -> Self {
        Self::with_status(StatusCode::INTERNAL_SERVER_ERROR, message)
    }
}

impl From<image_buf::LoadError> for ApiError {
    fn from(err: image_buf::LoadError) -> Self {
        let status = match err {
            image_buf::LoadError::UnsupportedFormat => StatusCode::UNSUPPORTED_MEDIA_TYPE,
            image_buf::LoadError::Corrupt(_) => StatusCode::BAD_REQUEST,
            image_buf::LoadError::TooLarge => StatusCode::PAYLOAD_TOO_LARGE,
        };
        Self::with_status(status, err.to_string())
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (
            self.status,
            Json(ErrorBody {
                error: self.message,
            }),
        )
            .into_response()
    }
}
