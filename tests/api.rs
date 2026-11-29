//! Sends requests straight to the router, without opening a port.

use axum::{
    body::Body,
    http::{Request, StatusCode, header},
    response::Response,
};
use http_body_util::BodyExt;
use sudoku_vision::api;
use tower::ServiceExt;

async fn send(request: Request<Body>) -> Response {
    api::router().oneshot(request).await.unwrap()
}

async fn get(path: &str) -> Response {
    send(Request::get(path).body(Body::empty()).unwrap()).await
}

async fn post_json(path: &str, body: &str) -> Response {
    let request = Request::post(path)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body.to_owned()))
        .unwrap();
    send(request).await
}

async fn body_text(response: Response) -> String {
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    String::from_utf8(bytes.to_vec()).unwrap()
}

/// The classic Wikipedia example: puzzle and its published solution.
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

#[tokio::test]
async fn health_answers_ok() {
    let response = get("/api/health").await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(body_text(response).await, r#"{"status":"ok"}"#);
}

#[tokio::test]
async fn index_serves_the_web_page() {
    let response = get("/").await;
    assert_eq!(response.status(), StatusCode::OK);
    let content_type = response.headers()[header::CONTENT_TYPE].to_str().unwrap();
    assert!(content_type.starts_with("text/html"), "{content_type}");
    assert!(body_text(response).await.contains("SUDOKU"));
}

#[tokio::test]
async fn static_files_are_served_with_their_content_type() {
    for (path, expected) in [("/output.css", "text/css"), ("/app.js", "text/javascript")] {
        let response = get(path).await;
        assert_eq!(response.status(), StatusCode::OK, "{path}");
        let content_type = response.headers()[header::CONTENT_TYPE].to_str().unwrap();
        assert!(content_type.starts_with(expected), "{path}: {content_type}");
    }
}

#[tokio::test]
async fn solve_text_returns_the_reference_solution() {
    let response = post_json(
        "/api/solve-text",
        &format!(r#"{{"puzzle":"{WIKIPEDIA_PUZZLE}"}}"#),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let json: serde_json::Value = serde_json::from_str(&body_text(response).await).unwrap();

    assert_eq!(json["solved"], serde_json::json!(true));
    assert_eq!(json["unique"], serde_json::json!(true));
    assert_eq!(json["solution_count"], serde_json::json!(1));
    assert_eq!(json["solution"], serde_json::json!(WIKIPEDIA_SOLUTION));
    assert_eq!(json["givens"], serde_json::json!(30));
    assert!(json["time_ms"].as_f64().unwrap() >= 0.0);
}

#[tokio::test]
async fn solve_text_accepts_dots_zero_and_spaces_for_empties() {
    // The same puzzle written with 0s instead of dots, spaces sprinkled in.
    let with_zeros = WIKIPEDIA_PUZZLE.replace('.', "0");
    let spaced = format!(
        "{} {} {} {} {} {} {} {} {}",
        &with_zeros[0..9],
        &with_zeros[9..18],
        &with_zeros[18..27],
        &with_zeros[27..36],
        &with_zeros[36..45],
        &with_zeros[45..54],
        &with_zeros[54..63],
        &with_zeros[63..72],
        &with_zeros[72..81],
    );
    let response = post_json("/api/solve-text", &format!(r#"{{"puzzle":"{spaced}"}}"#)).await;
    assert_eq!(response.status(), StatusCode::OK);
    let json: serde_json::Value = serde_json::from_str(&body_text(response).await).unwrap();
    assert_eq!(json["solution"], serde_json::json!(WIKIPEDIA_SOLUTION));
}

#[tokio::test]
async fn solve_text_reports_unsolvable_puzzles() {
    // Column 0 = [1..8, 9] and row 8 starts with 9: the bottom-left cell has
    // no candidate left.
    let mut puzzle = String::new();
    for row in 0..9u32 {
        for column in 0..9u32 {
            if column == 0 && row < 8 {
                puzzle.push_str(&(row + 1).to_string());
            } else if row == 8 && column == 1 {
                puzzle.push('9');
            } else {
                puzzle.push('.');
            }
        }
    }
    let response = post_json("/api/solve-text", &format!(r#"{{"puzzle":"{puzzle}"}}"#)).await;
    assert_eq!(response.status(), StatusCode::OK);
    let json: serde_json::Value = serde_json::from_str(&body_text(response).await).unwrap();
    assert_eq!(json["solved"], serde_json::json!(false));
    assert_eq!(json["solution"], serde_json::json!(null));
    let error = json["error"].as_str().unwrap();
    assert!(error.contains("no completion exists"), "{error}");
}

#[tokio::test]
async fn solve_text_flags_improper_puzzles() {
    // A valid grid with its top three rows removed: no clue conflicts, but
    // the empty band admits many completions, so the puzzle is not proper.
    let solution_rows: [&str; 9] = [
        "534678912",
        "672195348",
        "198342567",
        "859761423",
        "426853791",
        "713924856",
        "961537284",
        "287419635",
        "345286179",
    ];
    let mut puzzle = String::new();
    for row in 0..9u32 {
        for column in 0..9u32 {
            if row < 3 {
                puzzle.push('.');
            } else {
                let character = solution_rows[row as usize]
                    .chars()
                    .nth(column as usize)
                    .unwrap();
                puzzle.push(character);
            }
        }
    }
    let response = post_json("/api/solve-text", &format!(r#"{{"puzzle":"{puzzle}"}}"#)).await;
    assert_eq!(response.status(), StatusCode::OK);
    let json: serde_json::Value = serde_json::from_str(&body_text(response).await).unwrap();
    assert!(json["solution_count"].as_u64().unwrap() >= 2, "{json}");
    assert_eq!(json["unique"], serde_json::json!(false));
}

#[tokio::test]
async fn solve_text_rejects_malformed_input() {
    for body in [
        r#"{"puzzle":"53..7"}"#,
        r#"{"puzzle":""}"#,
        r#"{"puzzle":"x"}"#,
    ] {
        let response = post_json("/api/solve-text", body).await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{body}");
        let json: serde_json::Value = serde_json::from_str(&body_text(response).await).unwrap();
        assert!(
            json["error"].as_str().unwrap().contains("81 characters"),
            "{body}"
        );
    }
}

#[tokio::test]
async fn solve_text_rejects_conflicting_clues() {
    // Two 5s in the first row.
    let mut puzzle = String::new();
    for index in 0..81 {
        puzzle.push(if index == 0 || index == 1 { '5' } else { '.' });
    }
    let response = post_json("/api/solve-text", &format!(r#"{{"puzzle":"{puzzle}"}}"#)).await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let json: serde_json::Value = serde_json::from_str(&body_text(response).await).unwrap();
    assert!(
        json["error"].as_str().unwrap().contains("conflict"),
        "{json}"
    );
}

#[tokio::test]
async fn solve_text_rejects_a_body_that_is_not_json() {
    let request = Request::post("/api/solve-text")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from("not json at all"))
        .unwrap();
    let response = send(request).await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let json: serde_json::Value = serde_json::from_str(&body_text(response).await).unwrap();
    assert!(
        json["error"]
            .as_str()
            .unwrap()
            .contains("parse the request body as JSON"),
        "{json}"
    );
}
