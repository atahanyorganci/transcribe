//! `transcribe`: speech to text on Apple silicon with the published model packages
//! (`docs/SPEC.md`). macOS only, like `transcribe-model-darwin`.

#[cfg(target_os = "macos")]
mod audio;
#[cfg(target_os = "macos")]
mod catalog;
#[cfg(target_os = "macos")]
mod cli;
#[cfg(target_os = "macos")]
mod commands;
#[cfg(target_os = "macos")]
mod error;
#[cfg(target_os = "macos")]
mod output;
#[cfg(target_os = "macos")]
mod prompt;
#[cfg(target_os = "macos")]
mod run;
#[cfg(target_os = "macos")]
mod settings;
#[cfg(target_os = "macos")]
mod store;
#[cfg(target_os = "macos")]
mod style;

use std::process::ExitCode;

#[cfg(target_os = "macos")]
fn main() -> ExitCode {
    use clap::Parser;

    let cli = cli::Cli::parse();
    style::init(cli.global.color, cli.global.quiet, cli.global.verbose);
    let runtime = match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
    {
        Ok(runtime) => runtime,
        Err(e) => {
            style::error(&format!("can't start the async runtime: {e}"));
            return ExitCode::from(1);
        }
    };
    let result = runtime.block_on(async {
        tokio::select! {
            result = commands::dispatch(cli) => result,
            _ = tokio::signal::ctrl_c() => Err(error::Error::interrupted()),
        }
    });
    // Models load on blocking threads that can't be cancelled; don't wait for them.
    runtime.shutdown_background();
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            e.report();
            ExitCode::from(e.code)
        }
    }
}

#[cfg(not(target_os = "macos"))]
fn main() -> ExitCode {
    eprintln!("error: transcribe needs macOS on Apple silicon");
    ExitCode::from(1)
}
