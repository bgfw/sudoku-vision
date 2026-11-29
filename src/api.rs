//! HTTP handlers, the routes, and the JSON types exchanged with the browser.

use std::time::Instant;

use axum::{
    Router,
    extract::DefaultBodyLimit,
    extract::rejection::JsonRejection,
    http::{StatusCode, header},
    response::{Html, IntoResponse, Json, Response},
    routing::{get, post},
};
use serde::{Deserialize, Serialize};
use tower_http::trace::TraceLayer;

use crate::sudoku::engine::{Board, EngineError};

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
