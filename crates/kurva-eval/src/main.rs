//! CLI runner for `kurva-eval` analytical evaluation, Pareto gates, and feature parity dumps.
#![forbid(unsafe_code)]

use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use kurva_eval::dump_features::dump_features_json;
use kurva_eval::report::{compare_reports, print_summary_table, run_corpus_eval, EvalReport};
use kurva_eval::EvalError;

enum Action {
    Summary,
    SaveBaseline(PathBuf),
    Compare(PathBuf),
    DumpFeatures {
        input: Option<PathBuf>,
        output: Option<PathBuf>,
    },
}

fn parse_args() -> Result<(Action, bool), String> {
    let mut args = std::env::args().skip(1);
    let mut quick = false;
    let mut action = Action::Summary;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "dump-features" => {
                let mut input = None;
                let mut output = None;
                while let Some(sub) = args.next() {
                    match sub.as_str() {
                        "--input" | "-i" => {
                            let p = args.next().ok_or("--input requires a file path")?;
                            input = Some(PathBuf::from(p));
                        }
                        "--output" | "-o" => {
                            let p = args.next().ok_or("--output requires a file path")?;
                            output = Some(PathBuf::from(p));
                        }
                        other => return Err(format!("unknown dump-features argument: {other}")),
                    }
                }
                return Ok((Action::DumpFeatures { input, output }, quick));
            }
            "--quick" => quick = true,
            "--save-baseline" => {
                let p = args.next().ok_or("--save-baseline requires a path")?;
                action = Action::SaveBaseline(PathBuf::from(p));
            }
            "--compare" => {
                let p = args
                    .next()
                    .ok_or("--compare requires a baseline JSON path")?;
                action = Action::Compare(PathBuf::from(p));
            }
            "--help" | "-h" => {
                println!(
                    "Usage: kurva-eval [--quick] [--save-baseline <path> | --compare <path>]\n\
                     \x20      kurva-eval dump-features [--input <image>] [--output <json>]"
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

    match action {
        Action::DumpFeatures { input, output } => {
            let json = dump_features_json(input.as_deref(), output.as_deref())?;
            if output.is_none() {
                println!("{json}");
            }
            Ok(true)
        }
        Action::Summary => {
            let report = run_corpus_eval(quick)?;
            print_summary_table(&report);
            Ok(true)
        }
        Action::SaveBaseline(path) => {
            let report = run_corpus_eval(quick)?;
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent)?;
            }
            let json = serde_json::to_string_pretty(&report)?;
            fs::write(&path, format!("{json}\n"))?;
            print_summary_table(&report);
            Ok(true)
        }
        Action::Compare(path) => {
            let report = run_corpus_eval(quick)?;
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
