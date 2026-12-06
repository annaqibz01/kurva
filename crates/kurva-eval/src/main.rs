//! CLI runner for `kurva-eval` analytical evaluation and Pareto regression gates.
#![forbid(unsafe_code)]

use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use kurva_eval::report::{compare_reports, print_summary_table, run_corpus_eval, EvalReport};
use kurva_eval::EvalError;

enum Action {
    Summary,
    SaveBaseline(PathBuf),
    Compare(PathBuf),
}

fn parse_args() -> Result<(Action, bool), String> {
    let mut args = std::env::args().skip(1);
    let mut quick = false;
    let mut action = Action::Summary;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--quick" => quick = true,
            "--save-baseline" => {
                let p = args
                    .next()
                    .ok_or_else(|| "--save-baseline requires a path".to_string())?;
                action = Action::SaveBaseline(PathBuf::from(p));
            }
            "--compare" => {
                let p = args
                    .next()
                    .ok_or_else(|| "--compare requires a baseline JSON path".to_string())?;
                action = Action::Compare(PathBuf::from(p));
            }
            "--help" | "-h" => {
                println!(
                    "Usage: kurva-eval [--quick] [--save-baseline <path> | --compare <path>]"
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    Ok((action, quick))
}

fn run() -> Result<bool, EvalError> {
    let (action, quick) = match parse_args() {
        Ok(v) => v,
        Err(msg) => {
            eprintln!("error: {msg}");
            return Ok(false);
        }
    };

    let report = run_corpus_eval(quick)?;
    match action {
        Action::Summary => {
            print_summary_table(&report);
            Ok(true)
        }
        Action::SaveBaseline(path) => {
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent)?;
            }
            let json = serde_json::to_string_pretty(&report)?;
            fs::write(&path, format!("{json}\n"))?;
            print_summary_table(&report);
            Ok(true)
        }
        Action::Compare(path) => {
            let raw = fs::read_to_string(&path)?;
            let baseline: EvalReport = serde_json::from_str(&raw)?;
            Ok(compare_reports(&baseline, &report))
        }
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(err) => {
            eprintln!("kurva-eval error: {err}");
            ExitCode::FAILURE
        }
    }
}
