//! Zero-dependency command-line parser for the `kurva` binary.

use std::path::PathBuf;

use anyhow::{anyhow, bail, Result};

use kurva_export::ExportFormat;
use kurva_types::{DrawStyle, GapFillerMode, GroupByMode, StackingMode};

mod spec;
mod validate;

pub use spec::{Preset, Verbosity, USAGE};
use validate::Raw;

/// Resolved invocation parameters (`None` fields are tuned automatically per image).
#[derive(Debug, Clone)]
pub struct CliConfig {
    pub input: PathBuf,
    pub output: PathBuf,
    pub colors: Option<usize>,
    pub error_threshold: Option<f64>,
    pub corner_threshold: Option<f64>,
    pub epsilon: Option<f64>,
    pub precision: Option<u32>,
    pub preset: Option<Preset>,
    pub stacking: StackingMode,
    pub gap_filler: GapFillerMode,
    pub group_by: GroupByMode,
    pub draw_style: DrawStyle,
    pub format: ExportFormat,
    pub verbosity: Verbosity,
}

/// Outcome of parsing: run the pipeline, or print information and stop.
#[derive(Debug)]
pub enum Command {
    Run(Box<CliConfig>),
    Help,
    Version,
}

fn number<T: std::str::FromStr>(flag: &str, value: &str) -> Result<T>
where
    T::Err: std::fmt::Display,
{
    value
        .parse::<T>()
        .map_err(|error| anyhow!("[ERROR] Invalid value for {flag}: {value} ({error})"))
}

impl CliConfig {
    /// Returns `true` when Auto Mode drives any unset parameters.
    pub fn is_auto(&self) -> bool {
        matches!(self.preset, None | Some(Preset::Auto))
    }

    /// Parse the argument list (excluding the program name).
    pub fn parse(argv: impl IntoIterator<Item = String>) -> Result<Command> {
        let argv: Vec<String> = argv.into_iter().collect();
        let mut raw = Raw::default();
        let mut index = 0;
        while index < argv.len() {
            let flag = argv[index].as_str();
            match flag {
                "-h" | "--help" => return Ok(Command::Help),
                "-V" | "--version" => return Ok(Command::Version),
                "-v" | "--verbose" => {
                    raw.verbose = true;
                    index += 1;
                    continue;
                }
                "-q" | "--quiet" => {
                    raw.quiet = true;
                    index += 1;
                    continue;
                }
                _ => {}
            }
            let value = argv
                .get(index + 1)
                .ok_or_else(|| anyhow!("[ERROR] Missing value for argument: {flag}"))?;
            match flag {
                "-i" | "--input" => raw.input = Some(PathBuf::from(value)),
                "-o" | "--output" => raw.output = Some(PathBuf::from(value)),
                "-c" | "--colors" => raw.colors = Some(number::<usize>(flag, value)?),
                "--error-threshold" => raw.error_threshold = Some(number(flag, value)?),
                "--corner-threshold" => raw.corner_threshold = Some(number(flag, value)?),
                "--epsilon" => raw.epsilon = Some(number(flag, value)?),
                "--precision" => raw.precision = Some(number(flag, value)?),
                "--preset" => raw.preset = Some(Preset::parse(value)?),
                "--stacking" => raw.stacking = spec::parse_stacking(value)?,
                "--gap-filler" => raw.gap_filler = spec::parse_gap_filler(value)?,
                "--group-by" => raw.group_by = spec::parse_group_by(value)?,
                "--draw-style" => raw.draw_style = spec::parse_draw_style(value)?,
                "--format" => raw.format = Some(spec::parse_format(value)?),
                other => bail!("[ERROR] Unknown argument: {other}\n\n{USAGE}"),
            }
            index += 2;
        }
        raw.resolve().map(|config| Command::Run(Box::new(config)))
    }
}

#[cfg(test)]
mod tests;
