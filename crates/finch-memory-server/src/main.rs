//! Binary entry point: flags, startup guards, workers, listener.

use std::net::SocketAddr;
use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::Parser;
use finch_memory_bench::pipeline::{PipelineCommands, PipelineOptions};
use finch_memory_server::tenant::{ServerConfig, Tenants};
use finch_memory_server::{api, guards, worker};

#[derive(Debug, Parser)]
#[command(name = "finch-memory-server", about = "Finch memory HTTP service")]
struct Args {
    /// Tenant stores live at `<root>/<tenant>/store`.
    #[arg(long, env = "FINCH_MEMORY_ROOT")]
    root: PathBuf,
    #[arg(long, env = "FINCH_MEMORY_LISTEN", default_value = "127.0.0.1:8787")]
    listen: SocketAddr,
    #[arg(long, env = "FINCH_MEMORY_TOKEN")]
    token: String,
    #[arg(long, env = "FINCH_MEMORY_EXTRACTOR_COMMAND")]
    extractor_command: Option<String>,
    #[arg(long, env = "FINCH_MEMORY_STATE_SELECTOR_COMMAND")]
    state_selector_command: Option<String>,
    #[arg(long, env = "FINCH_MEMORY_TRIAGE_COMMAND")]
    triage_command: Option<String>,
    #[arg(long, env = "FINCH_MEMORY_READER_COMMAND")]
    reader_command: Option<String>,
    #[arg(long, env = "FINCH_MEMORY_EMBEDDING_COMMAND")]
    embedding_command: Option<String>,
    /// Must match the embedding tool's output width; the OpenAI tool defaults to 1536.
    #[arg(long, default_value_t = 1536)]
    embedding_dim: usize,
    #[arg(long, default_value_t = 4096)]
    budget_tokens: usize,
    #[arg(long, default_value_t = 5)]
    k: usize,
    #[arg(long, default_value_t = 1024)]
    scan_limit: usize,
    #[arg(long, default_value_t = 2)]
    workers: usize,
    /// Skip installing `Ontology::core()` into a freshly created tenant store.
    #[arg(long, default_value_t = false)]
    no_core_ontology: bool,
    /// Origin allowed to call the API from a browser (the web app's dev server by default).
    #[arg(long, default_value = "http://localhost:5173")]
    cors_origin: String,
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();
    let args = Args::parse();

    let fd_limit = guards::raise_fd_limit()?;
    tracing::info!(fd_limit, "file descriptor limit");
    let _lock = guards::RootLock::acquire(&args.root)?;

    let config = ServerConfig {
        root: args.root.clone(),
        token: args.token,
        commands: PipelineCommands {
            extractor_command: args.extractor_command,
            state_selector_command: args.state_selector_command,
            triage_command: args.triage_command,
            reader_command: args.reader_command,
            embedding_command: args.embedding_command,
        },
        options: PipelineOptions {
            work_dir: args.root,
            embedding_dim: args.embedding_dim,
            budget_tokens: args.budget_tokens,
            k: args.k,
            scan_limit: args.scan_limit,
        },
        core_ontology: !args.no_core_ontology,
        cors_origin: args.cors_origin,
    };
    let tenants = Tenants::new(config)?;
    let workers = args.workers.max(1);
    finch_memory_server::set_workers_alive(workers);
    worker::spawn(tenants.clone(), workers);

    let listener = tokio::net::TcpListener::bind(args.listen)
        .await
        .with_context(|| format!("binding {}", args.listen))?;
    tracing::info!(listen = %listener.local_addr()?, workers, "finch-memory-server ready");
    axum::serve(listener, api::router(tenants)).await?;
    Ok(())
}
