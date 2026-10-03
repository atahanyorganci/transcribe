//! The command line (`clap`). Environment variables and the config file are resolved in
//! [`crate::settings`], so `transcribe config` can tell where every value comes from.

use std::path::PathBuf;

use clap::{ArgGroup, Args, Parser, Subcommand, ValueEnum};

pub const VERSION: &str = concat!(
    env!("CARGO_PKG_VERSION"),
    " (commit ",
    env!("TRANSCRIBE_BUILD_COMMIT"),
    ", catalog ",
    env!("TRANSCRIBE_CATALOG_UPDATED"),
    ")"
);

#[derive(Parser, Debug)]
#[command(
    name = "transcribe",
    version = VERSION,
    about = "Speech to text on Apple silicon with the published transcribe models",
    args_conflicts_with_subcommands = true,
    subcommand_negates_reqs = true,
    after_help = "Install a model with `transcribe pull <model>`; list them with `transcribe models`.\n\
                  Config: $XDG_CONFIG_HOME/transcribe/config.toml (`transcribe config`)."
)]
pub struct Cli {
    #[command(flatten)]
    pub global: Global,
    #[command(flatten)]
    pub run: RunArgs,
    #[command(subcommand)]
    pub command: Option<Command>,
}

#[derive(Args, Debug)]
pub struct Global {
    /// Config file [env: TRANSCRIBE_CONFIG] [default: $XDG_CONFIG_HOME/transcribe/config.toml]
    #[arg(short, long, global = true, value_name = "PATH")]
    pub config: Option<PathBuf>,
    /// Ignore the config file
    #[arg(long, global = true, conflicts_with = "config")]
    pub no_config: bool,
    /// Cache directory, with the models [env: TRANSCRIBE_CACHE_DIR] [default: $XDG_CACHE_HOME/transcribe]
    #[arg(long, global = true, value_name = "DIR")]
    pub cache_dir: Option<PathBuf>,
    /// Answer yes to the questions before destructive actions (rm, overwriting an output file)
    #[arg(short = 'y', long, global = true)]
    pub yes: bool,
    /// Print nothing on stderr but errors and warnings
    #[arg(short, long, global = true, conflicts_with = "verbose")]
    pub quiet: bool,
    /// Print timings and model details (-vv: paths and HTTP requests too)
    #[arg(short, long, global = true, action = clap::ArgAction::Count)]
    pub verbose: u8,
    /// When to color stderr (NO_COLOR turns it off)
    #[arg(long, global = true, value_enum, value_name = "WHEN", default_value_t = ColorWhen::Auto)]
    pub color: ColorWhen,
}

#[derive(Args, Debug)]
pub struct RunArgs {
    /// The audio file to transcribe: WAV at 16 kHz
    #[arg(required = true, value_name = "INPUT")]
    pub input: Option<PathBuf>,
    /// Model id, or a package directory [env: TRANSCRIBE_MODEL] [default: parakeet-tdt-0.6b-v3]
    #[arg(short, long, value_name = "MODEL")]
    pub model: Option<String>,
    /// Language code, or `auto` to let the model detect it [default: auto]
    #[arg(short, long, value_name = "CODE")]
    pub language: Option<String>,
    /// Translate to English (multilingual Whisper models)
    #[arg(short, long)]
    pub translate: bool,
    /// Output format [default: text]
    #[arg(short, long, value_enum, value_name = "FORMAT")]
    pub format: Option<Format>,
    /// Output file [default: stdout]
    #[arg(short, long, value_name = "FILE")]
    pub output: Option<PathBuf>,
    /// Decode Whisper in fixed 30 s windows, without timestamps (not with srt or vtt)
    #[arg(long)]
    pub no_timestamps: bool,
    /// Run every model on these compute units [default: each model's own]
    #[arg(long, value_enum, value_name = "UNITS")]
    pub units: Option<Units>,
}

#[derive(Subcommand, Debug)]
pub enum Command {
    /// List the catalog's models, what is installed, and updates
    #[command(visible_alias = "ls")]
    Models {
        /// Only installed models
        #[arg(long)]
        installed: bool,
        /// Print JSON
        #[arg(long)]
        json: bool,
    },
    /// Show a model's details
    Info {
        /// Model id
        model: String,
        /// Print JSON
        #[arg(long)]
        json: bool,
    },
    /// Download, verify, install and warm up models
    #[command(group(ArgGroup::new("which").required(true).args(["models", "installed", "all"])))]
    Pull {
        /// Model ids: installed if missing, updated if the catalog has a newer release
        models: Vec<String>,
        /// Every installed model that has an update
        #[arg(long, conflicts_with_all = ["models", "all"])]
        installed: bool,
        /// Every model available on this platform
        #[arg(long, conflicts_with = "models")]
        all: bool,
        /// Download again even if current
        #[arg(long)]
        force: bool,
        /// Don't compile for the Neural Engine after installing
        #[arg(long)]
        no_warmup: bool,
    },
    /// Remove installed models (asks first; -y doesn't)
    #[command(visible_alias = "remove")]
    Rm {
        /// Model ids
        #[arg(required_unless_present = "all")]
        models: Vec<String>,
        /// Every installed model
        #[arg(long, conflicts_with = "models")]
        all: bool,
    },
    /// Check installed models' files against their manifests
    Verify {
        /// Model ids [default: every installed model]
        models: Vec<String>,
    },
    /// Show the configuration in effect and where each value comes from
    Config,
    /// Print a shell completion script
    Completions {
        #[arg(value_enum)]
        shell: clap_complete::Shell,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum Format {
    Text,
    Srt,
    Vtt,
    Json,
}

impl Format {
    pub fn name(self) -> &'static str {
        match self {
            Self::Text => "text",
            Self::Srt => "srt",
            Self::Vtt => "vtt",
            Self::Json => "json",
        }
    }
}

/// Compute units for every model (`--units`); the config's `package` means each model's own.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum Units {
    Cpu,
    Gpu,
    Ane,
    All,
}

impl Units {
    pub fn name(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Gpu => "gpu",
            Self::Ane => "ane",
            Self::All => "all",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum ColorWhen {
    Auto,
    Always,
    Never,
}

#[cfg(test)]
mod tests {
    use clap::CommandFactory;

    use super::*;

    #[test]
    fn the_command_line_is_consistent() {
        Cli::command().debug_assert();
    }

    #[test]
    fn transcribing_is_the_default_command() {
        let cli = Cli::try_parse_from(["transcribe", "a.wav", "-m", "whisper-base", "-f", "srt"])
            .unwrap();
        assert!(cli.command.is_none());
        assert_eq!(
            cli.run.input.as_deref(),
            Some(std::path::Path::new("a.wav"))
        );
        assert_eq!(cli.run.format, Some(Format::Srt));

        let cli = Cli::try_parse_from(["transcribe", "pull", "whisper-base", "-q"]).unwrap();
        assert!(
            matches!(cli.command, Some(Command::Pull { ref models, .. }) if models == &["whisper-base"])
        );
        assert!(cli.global.quiet, "global options follow commands");

        assert!(
            Cli::try_parse_from(["transcribe"]).is_err(),
            "an input or a command"
        );
        assert!(
            Cli::try_parse_from(["transcribe", "pull"]).is_err(),
            "pull needs models, --installed or --all"
        );
        assert!(Cli::try_parse_from(["transcribe", "pull", "a", "--all"]).is_err());
        assert!(
            Cli::try_parse_from(["transcribe", "models", "-m", "x"]).is_err(),
            "run options aren't the commands'"
        );
        assert!(Cli::try_parse_from(["transcribe", "rm"]).is_err());
    }
}
