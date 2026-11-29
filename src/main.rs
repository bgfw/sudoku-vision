//! Starts the web server on http://localhost:3000.

use anyhow::Context;
use sudoku_vision::api;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // The log level comes from the RUST_LOG environment variable. Without it,
    // the app logs its own messages and one line per request.
    let filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info,tower_http=debug"));
    tracing_subscriber::fmt().with_env_filter(filter).init();

    // Bound to 127.0.0.1, so only this computer can reach it.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:3000")
        .await
        .context("could not listen on 127.0.0.1:3000 (is another program using the port?)")?;
    println!("Sudoku Vision is running at http://localhost:3000");
    println!("Press Ctrl+C to stop it.");

    axum::serve(listener, api::router())
        .await
        .context("the server stopped with an error")
}
