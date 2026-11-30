//! HTTP handlers, the routes, and the JSON types exchanged with the browser.

use std::time::Instant;

use axum::{
    Router,
    extract::DefaultBodyLimit,
    extract::multipart::{Multipart, MultipartRejection},
    extract::rejection::JsonRejection,
    http::{StatusCode, header},
    response::{Html, IntoResponse, Json, Response},
    routing::{get, post},
};
use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64};
use serde::{Deserialize, Serialize};
use tower_http::trace::TraceLayer;

use crate::image_buf::{self, FloatImage};
use crate::pipeline;
use crate::sudoku::engine::{Board, EngineError};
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
        .route("/api/health", get(health))
        .route("/api/solve-text", post(solve_text))
        .route("/api/solve", post(solve))
        .layer(DefaultBodyLimit::max(MAX_BODY_BYTES))
        .layer(TraceLayer::new_for_http())
}

// ---- Web page ---------------------------------------------------------------

async fn index() -> Html<&'static str> {
    Html(include_str!("../web/index.html"))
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
    /// The photo with the detected grid outline and solution drawn on it
    /// (base64 PNG, RGB).
    overlay: String,
    /// The warped top-down grid (base64 PNG).
    warped: String,
    /// The recognized grid in the 81-character notation.
    recognized: String,
    /// The final board in the same notation.
    board: String,
    /// The solution in the same notation, or `null`.
    solution: Option<String>,
    /// Per-cell confidences, flattened (0 = empty cell).
    confidences: Vec<f32>,
    /// How the interpretation went.
    interpretation: String,
    /// Timings per stage, milliseconds.
    timing: crate::pipeline::StageTimings,
    /// Total time on the server, milliseconds.
    time_ms: f64,
}

/// `POST /api/solve`: multipart with an `image` file. Runs the full vision
/// pipeline and returns every stage image plus the solution.
async fn solve(
    multipart: Result<Multipart, MultipartRejection>,
) -> Result<Json<SolveResponse>, ApiError> {
    let mut multipart = multipart
        .map_err(|rejection| ApiError::with_status(rejection.status(), rejection.body_text()))?;
    let mut upload: Option<axum::body::Bytes> = None;
    while let Some(field) = multipart.next_field().await.map_err(multipart_error)? {
        if field.name() == Some("image") {
            upload = Some(field.bytes().await.map_err(multipart_error)?);
        }
    }
    let upload = upload.ok_or_else(|| ApiError::bad_request("the request has no `image` field"))?;
    if upload.len() > MAX_BODY_BYTES {
        return Err(ApiError::with_status(
            StatusCode::PAYLOAD_TOO_LARGE,
            "the photo is larger than the 10 MB limit",
        ));
    }

    let start = std::time::Instant::now();
    let (overlay_png, warped_png, recognized, board, solution, confidences, interpretation, timing) =
        tokio::task::spawn_blocking(move || {
            // decode_upload hands back an 8-bit RGB image; the pipeline
            // works on the float representation.
            let rgb = crate::image_buf::decode_upload(&upload)?;
            let image = crate::image_buf::FloatImage::from_rgb8(&rgb);
            let output = crate::pipeline::run(&image);
            let to_rgb = |float: &FloatImage| -> image::RgbImage {
                let mut rgb = image::RgbImage::new(float.width(), float.height());
                for y in 0..float.height() {
                    for x in 0..float.width() {
                        rgb.get_pixel_mut(x, y).0 = [
                            float.get(x, y, 0).round().clamp(0.0, 255.0) as u8,
                            float.get(x, y, 1).round().clamp(0.0, 255.0) as u8,
                            float.get(x, y, 2).round().clamp(0.0, 255.0) as u8,
                        ];
                    }
                }
                rgb
            };
            let to_gray = |float: &FloatImage| -> image::GrayImage {
                let mut gray = image::GrayImage::new(float.width(), float.height());
                for y in 0..float.height() {
                    for x in 0..float.width() {
                        *gray.get_pixel_mut(x, y) = image::Luma([
                            float.get(x, y, 0).round().clamp(0.0, 255.0) as u8,
                        ]);
                    }
                }
                gray
            };
            let overlay_png = crate::image_buf::encode_png(&to_rgb(&output.overlay_image))
                .map_err(|err| {
                    ApiError::internal(format!("could not encode the overlay: {err}"))
                })?;
            let warped_png = crate::image_buf::encode_png(&to_gray(&output.warped))
                .map_err(|err| {
                    ApiError::internal(format!("could not encode the warp: {err}"))
                })?;
            let notation = |cells: &[u8; 81]| -> String {
                cells
                    .iter()
                    .map(|&value| if value == 0 { '.' } else { char::from(b'0' + value) })
                    .collect()
            };
            Ok((
                overlay_png,
                warped_png,
                notation(&output.recognized),
                notation(&output.board),
                output.solution.as_ref().map(|solved| notation(solved.cells())),
                output.confidences.to_vec(),
                format!("{:?}", output.interpretation),
                output.timing.clone(),
            ))
        })
        .await
        .map_err(|err| ApiError::internal(format!("the processing task failed: {err}")))??;

    Ok(Json(SolveResponse {
        overlay: BASE64.encode(overlay_png),
        warped: BASE64.encode(warped_png),
        recognized,
        board,
        solution,
        confidences,
        interpretation,
        timing,
        time_ms: start.elapsed().as_secs_f64() * 1000.0,
    }))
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
