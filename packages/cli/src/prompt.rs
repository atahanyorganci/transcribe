//! Questions before destructive actions (`rm`, overwriting an output file): asked on a
//! terminal, answered by `-y`, refused without either.

use std::io::{BufRead, IsTerminal, Write};

use crate::error::{Error, Result};

/// Asks `question` (`… [y/N]`); `action` names what would happen, for the error without a
/// terminal.
pub fn confirm(question: &str, action: &str, yes: bool) -> Result<()> {
    let interactive = std::io::stdin().is_terminal() && std::io::stderr().is_terminal();
    decide(
        question,
        action,
        yes,
        interactive,
        &mut std::io::stdin().lock(),
    )
}

fn decide(
    question: &str,
    action: &str,
    yes: bool,
    interactive: bool,
    input: &mut dyn BufRead,
) -> Result<()> {
    if yes {
        return Ok(());
    }
    if !interactive {
        return Err(Error::new(format!(
            "{action} needs confirmation, and there is no terminal to ask on"
        ))
        .help("pass -y to confirm"));
    }
    eprint!("{question} [y/N] ");
    let _ = std::io::stderr().flush();
    let mut answer = String::new();
    input.read_line(&mut answer)?;
    match answer.trim().to_ascii_lowercase().as_str() {
        "y" | "yes" => Ok(()),
        _ => Err(Error::new("cancelled")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn yes_answers_and_no_terminal_refuses() {
        let mut nothing = std::io::empty();
        assert!(decide("Remove x?", "removing x", true, false, &mut nothing).is_ok());
        let e = decide("Remove x?", "removing x", false, false, &mut nothing).unwrap_err();
        assert!(
            e.message.starts_with("removing x needs confirmation")
                && e.help.unwrap().contains("-y")
        );
        assert!(
            decide(
                "Remove x?",
                "removing x",
                false,
                true,
                &mut "y\n".as_bytes()
            )
            .is_ok()
        );
        assert!(
            decide(
                "Remove x?",
                "removing x",
                false,
                true,
                &mut "YES\n".as_bytes()
            )
            .is_ok()
        );
        assert_eq!(
            decide("Remove x?", "removing x", false, true, &mut "\n".as_bytes())
                .unwrap_err()
                .message,
            "cancelled"
        );
    }
}
