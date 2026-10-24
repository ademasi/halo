use std::path::PathBuf;

use clap::{Parser, Subcommand};

const KEYS: &str = "\
Dashboard keys:
  ↑/↓ j/k PgUp/PgDn g/G   move
  Tab                     switch between the models and the activity rows
  Enter →                 details of the selected model or request
  Esc ← h                 back
  l / u / p               load / unload / pull the selected model
  x                       abort the selected live request
  r                       refresh
  q Ctrl-C                quit

Config: $XDG_CONFIG_HOME/halo/config.json {\"server\": …, \"token\": …} (mode 600).
\"server\" may be a list of URLs (e.g. LAN, then VPN): the first that answers is used.
Colors: HALO_ACCENT overrides the accent (a color name, palette index or #rrggbb).";

/// Console client for halod, the Hailo-10H inference server. Without a
/// command, opens the live dashboard.
#[derive(Debug, Parser)]
#[command(name = "halo", version, after_help = KEYS)]
pub struct Cli {
    /// halod base URL, used as the only one (no probing) [default: config
    /// file, then http://localhost:8840]
    #[arg(long, global = true, env = "HALO_SERVER")]
    pub server: Option<String>,
    /// API token [default: config file]
    #[arg(long, global = true, env = "HALO_TOKEN", hide_env_values = true)]
    pub token: Option<String>,
    /// Print JSON instead of text.
    #[arg(long, global = true)]
    pub json: bool,
    /// Only results and failures: no progress rows, no notes.
    #[arg(short, long, global = true)]
    pub quiet: bool,
    #[command(subcommand)]
    pub command: Option<Command>,
}

#[derive(Debug, Subcommand)]
pub enum Command {
    /// Transcribe audio files to <stem>.txt ([hh:mm:ss] lines) and <stem>.srt
    /// next to each input. Converts locally with ffmpeg; an interrupted file
    /// resumes where it stopped.
    Transcribe {
        #[arg(required = true)]
        files: Vec<PathBuf>,
        /// Language code, e.g. fr [default: detected]
        #[arg(long)]
        lang: Option<String>,
        /// ASR model [default: the server's default_asr]
        #[arg(long)]
        model: Option<String>,
        /// Overwrite existing .txt/.srt files.
        #[arg(long)]
        force: bool,
    },
    /// Chat with a model; the reply streams to stdout. A prompt of - reads stdin.
    Chat {
        prompt: String,
        /// [default: the server's default_chat, or default_vlm with --image]
        #[arg(long)]
        model: Option<String>,
        /// Attach an image (PNG, JPEG or WebP).
        #[arg(long)]
        image: Option<PathBuf>,
        #[arg(long)]
        max_tokens: Option<u32>,
    },
    /// Ask the vision-language model about an image.
    See {
        image: PathBuf,
        question: String,
        /// VLM [default: the server's default_vlm]
        #[arg(long)]
        model: Option<String>,
        #[arg(long)]
        max_tokens: Option<u32>,
    },
    /// Detect objects in an image: label, score and box per object.
    Detect {
        image: PathBuf,
        /// Detect model [default: the first detect model of the catalog]
        #[arg(long)]
        model: Option<String>,
        /// Minimum score, 0–1.
        #[arg(long)]
        threshold: Option<f32>,
        /// Also write the image with the boxes drawn on (label, score and a
        /// stats line) to <stem>.detect.jpg next to it (.png unless JPEG).
        #[arg(short, long)]
        save: bool,
        /// Where --save writes, implying it; the format follows the
        /// extension (jpg, png, webp).
        #[arg(short, long, value_name = "PATH")]
        output: Option<PathBuf>,
    },
    /// Find people and their body keypoints in an image: score, box and the
    /// 17 COCO keypoints per person.
    Pose {
        image: PathBuf,
        /// Pose model [default: the first pose model of the catalog]
        #[arg(long)]
        model: Option<String>,
        /// Minimum person score, 0–1.
        #[arg(long)]
        threshold: Option<f32>,
        /// Also write the image with each person drawn on (box, score,
        /// skeleton and keypoints, and a stats line) to <stem>.pose.jpg next
        /// to it (.png unless JPEG).
        #[arg(short, long)]
        save: bool,
        /// Where --save writes, implying it; the format follows the
        /// extension (jpg, png, webp).
        #[arg(short, long, value_name = "PATH")]
        output: Option<PathBuf>,
    },
    /// List models and their state.
    Models {
        /// One `id<TAB>kind` per line, for shell completion.
        #[arg(long, hide = true)]
        ids: bool,
    },
    /// Download a model's HEF onto the server.
    Pull { id: String },
    /// Load a model onto the device.
    Load { id: String },
    /// Unload a model.
    Unload { id: String },
    /// Print a shell completion script.
    ///
    /// fish: `halo completions fish > ~/.config/fish/completions/halo.fish`
    Completions { shell: clap_complete::Shell },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses() {
        use clap::CommandFactory;
        Cli::command().debug_assert();
        let cli = Cli::try_parse_from(["halo", "transcribe", "a.m4a", "b.wav", "--lang", "fr", "--force"]).unwrap();
        assert!(matches!(
            cli.command,
            Some(Command::Transcribe { ref files, force: true, ref lang, .. })
                if files.len() == 2 && lang.as_deref() == Some("fr")
        ));
        let cli = Cli::try_parse_from(["halo", "--json", "models"]).unwrap();
        assert!(cli.json && matches!(cli.command, Some(Command::Models { ids: false })));
        let cli = Cli::try_parse_from(["halo", "models", "-q", "--server", "h:1"]).unwrap();
        assert!(cli.quiet && cli.server.as_deref() == Some("h:1"));
        let cli = Cli::try_parse_from(["halo", "see", "cat.jpg", "what is it?"]).unwrap();
        assert!(matches!(cli.command, Some(Command::See { ref question, .. }) if question == "what is it?"));
        let cli = Cli::try_parse_from(["halo", "detect", "cat.jpg", "-s"]).unwrap();
        assert!(matches!(
            cli.command,
            Some(Command::Detect {
                save: true,
                output: None,
                ..
            })
        ));
        let cli = Cli::try_parse_from(["halo", "detect", "cat.jpg", "-o", "boxes.png"]).unwrap();
        assert!(matches!(
            cli.command,
            Some(Command::Detect {
                save: false,
                output: Some(_),
                ..
            })
        ));
        let cli = Cli::try_parse_from(["halo", "pose", "run.jpg", "--model", "yolov8m_pose", "-s"]).unwrap();
        assert!(matches!(
            cli.command,
            Some(Command::Pose {
                save: true,
                output: None,
                ref model,
                ..
            }) if model.as_deref() == Some("yolov8m_pose")
        ));
        let cli = Cli::try_parse_from(["halo", "pose", "run.jpg", "-o", "out.png", "--threshold", "0.6"]).unwrap();
        assert!(matches!(
            cli.command,
            Some(Command::Pose {
                save: false,
                output: Some(_),
                threshold: Some(_),
                ..
            })
        ));
        let cli = Cli::try_parse_from(["halo", "completions", "fish"]).unwrap();
        assert!(matches!(cli.command, Some(Command::Completions { .. })));
        assert!(Cli::try_parse_from(["halo"]).unwrap().command.is_none());
        assert!(Cli::try_parse_from(["halo", "transcribe"]).is_err());
    }
}
