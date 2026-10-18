//! `halo completions <shell>`: clap's script for the commands and flags.
//! The fish one also completes model ids, asked from halod at Tab time.

use clap::CommandFactory;
use clap_complete::Shell;

use crate::cli::Cli;

/// Model ids from `halo models --ids` (one `id<TAB>kind` per line; fish
/// shows the kind next to the id), for load/unload/pull and the shell names
/// for `completions`.
const FISH_EXTRA: &str = r#"
function __halo_models --argument-names kinds
    halo -q models --ids 2>/dev/null | string match -r -- "^[^\t]+\t(?:$kinds)\$"
end
complete -c halo -n "__fish_halo_using_subcommand load unload pull" -f -a "(__halo_models '.*')"
complete -c halo -n "__fish_halo_using_subcommand completions" -f -a "bash elvish fish powershell zsh"
"#;

/// The model kinds each command's `--model` takes.
const MODEL_KINDS: [(&str, &str); 5] = [
    ("transcribe", "asr"),
    ("chat", "llm|vlm"),
    ("see", "vlm"),
    ("detect", "detect"),
    ("pose", "pose"),
];

pub fn script(shell: Shell) -> String {
    let mut buf = Vec::new();
    clap_complete::generate(shell, &mut Cli::command(), "halo", &mut buf);
    let script = String::from_utf8_lossy(&buf);
    if shell != Shell::Fish {
        return script.into_owned();
    }
    let mut fish = String::new();
    for line in script.lines() {
        // clap's fish generator lists hidden flags too; `--ids` is plumbing.
        if line.contains(" -l ids ") {
            continue;
        }
        fish.push_str(&with_model_ids(line));
        fish.push('\n');
    }
    fish.push_str(FISH_EXTRA);
    fish
}

/// clap's `--model` line, completing ids instead of files. Edited in place:
/// fish shows the description of the last line for an option, so a second
/// line would hide clap's.
fn with_model_ids(line: &str) -> String {
    for (cmd, kinds) in MODEL_KINDS {
        let prefix = format!("complete -c halo -n \"__fish_halo_using_subcommand {cmd}\" -l model ");
        if let Some(rest) = line.strip_prefix(&prefix)
            && let Some(rest) = rest.strip_suffix(" -r")
        {
            return format!("{prefix}{rest} -x -a \"(__halo_models '{kinds}')\"");
        }
    }
    line.to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fish_script() {
        let s = script(Shell::Fish);
        // The helper the model lines rely on is clap's own.
        assert!(s.contains("function __fish_halo_using_subcommand"));
        assert!(s.contains("-a \"detect\""));
        assert!(s.contains("-l save"));
        // `--model` keeps its description and completes ids of its kind.
        let detect = s
            .lines()
            .find(|l| l.contains("using_subcommand detect\" -l model"))
            .unwrap();
        assert!(detect.contains("-d 'Detect model"), "{detect}");
        assert!(detect.ends_with("-x -a \"(__halo_models 'detect')\""), "{detect}");
        assert!(s.contains("-a \"pose\""));
        assert!(
            s.contains("using_subcommand pose\" -s s -l save"),
            "pose takes --save like detect"
        );
        for (cmd, kinds) in MODEL_KINDS {
            let n = s.matches(&format!("using_subcommand {cmd}\" -l model ")).count();
            assert_eq!(n, 1, "{cmd}");
            assert!(s.contains(&format!("(__halo_models '{kinds}')")), "{cmd}");
        }
        // The hidden flag stays out of the menus.
        assert!(!s.contains("-l ids"));
        // Every shell clap can generate for is offered.
        use clap::ValueEnum;
        let shells: Vec<_> = Shell::value_variants().iter().map(Shell::to_string).collect();
        assert!(s.contains(&format!("-a \"{}\"", shells.join(" "))));
    }

    #[test]
    fn other_shells() {
        assert!(script(Shell::Bash).contains("halo"));
        assert!(!script(Shell::Zsh).contains("__halo_models"));
    }
}
