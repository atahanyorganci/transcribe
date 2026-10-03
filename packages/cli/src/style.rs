//! What goes to stderr: `error:`, `warning:`, `note:` and `help:` lines (colored when stderr
//! is a terminal, `--color` and `NO_COLOR` allowing), information, and verbose details.

use std::{
    io::IsTerminal,
    sync::atomic::{AtomicBool, AtomicU8, Ordering},
};

use crate::cli::ColorWhen;

static COLOR: AtomicBool = AtomicBool::new(false);
static QUIET: AtomicBool = AtomicBool::new(false);
static VERBOSE: AtomicU8 = AtomicU8::new(0);

pub fn init(color: ColorWhen, quiet: bool, verbose: u8) {
    let color = match color {
        ColorWhen::Always => true,
        ColorWhen::Never => false,
        ColorWhen::Auto => {
            std::io::stderr().is_terminal() && std::env::var_os("NO_COLOR").is_none()
        }
    };
    COLOR.store(color, Ordering::Relaxed);
    QUIET.store(quiet, Ordering::Relaxed);
    VERBOSE.store(verbose, Ordering::Relaxed);
}

pub fn quiet() -> bool {
    QUIET.load(Ordering::Relaxed)
}

pub fn verbosity() -> u8 {
    VERBOSE.load(Ordering::Relaxed)
}

fn paint(text: &str, code: &str) -> String {
    if COLOR.load(Ordering::Relaxed) {
        format!("\x1b[{code}m{text}\x1b[0m")
    } else {
        text.to_owned()
    }
}

pub fn bold(text: &str) -> String {
    paint(text, "1")
}

pub fn error(message: &str) {
    eprintln!("{} {message}", paint("error:", "1;31"));
}

pub fn warning(message: &str) {
    eprintln!("{} {message}", paint("warning:", "1;33"));
}

pub fn help(message: &str) {
    eprintln!("{} {message}", paint("help:", "1;36"));
}

/// A note (hidden by `--quiet`).
pub fn note(message: &str) {
    if !quiet() {
        eprintln!("{} {message}", paint("note:", "1;32"));
    }
}

/// Information (hidden by `--quiet`).
pub fn info(message: &str) {
    if !quiet() {
        eprintln!("{message}");
    }
}

/// A detail shown from `-v` (level 1) or `-vv` (level 2).
pub fn detail(level: u8, message: &str) {
    if verbosity() >= level {
        eprintln!("{}", paint(message, "2"));
    }
}

/// Bytes as `475 MiB` or `1.5 GiB`.
pub fn size(bytes: u64) -> String {
    let mib = bytes as f64 / f64::from(1 << 20);
    if mib >= 1024.0 {
        format!("{:.1} GiB", mib / 1024.0)
    } else {
        format!("{mib:.0} MiB")
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn sizes() {
        assert_eq!(super::size(30_232_004), "29 MiB");
        assert_eq!(super::size(1_562_022_246), "1.5 GiB");
    }
}
