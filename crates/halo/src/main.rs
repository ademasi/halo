use std::process::ExitCode;

use clap::Parser;
use halo::cli::Cli;
use halo::out::Out;
use halo::theme::Theme;

fn main() -> ExitCode {
    // Before the runtime starts any thread (see `init_local_offset`).
    halo::fmt::init_local_offset();
    let cli = match Cli::try_parse() {
        Ok(cli) => cli,
        Err(e) => {
            let _ = e.print();
            return if e.use_stderr() {
                ExitCode::FAILURE
            } else {
                ExitCode::SUCCESS
            };
        }
    };
    let mut out = Out::terminal(Theme::from_env(), cli.json, cli.quiet);
    let rt = match tokio::runtime::Runtime::new() {
        Ok(rt) => rt,
        Err(e) => {
            out.fail(&format!("cannot start the async runtime: {e}"));
            return ExitCode::FAILURE;
        }
    };
    match rt.block_on(halo::run(cli, &mut out)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            if !e.is::<halo::out::Reported>() {
                out.fail(&format!("{e:#}"));
            }
            ExitCode::FAILURE
        }
    }
}
