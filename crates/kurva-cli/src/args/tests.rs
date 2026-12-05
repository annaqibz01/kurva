//! Parser unit tests: Auto Mode defaults, manual presets, overrides and rejection paths.

use super::{CliConfig, Command, Preset, Verbosity};

fn argv(items: &[&str]) -> Vec<String> {
    items.iter().map(|item| (*item).to_string()).collect()
}

fn config(items: &[&str]) -> CliConfig {
    match CliConfig::parse(argv(items)) {
        Ok(Command::Run(config)) => *config,
        Ok(other) => panic!("expected a run command, got {other:?}"),
        Err(error) => panic!("expected valid arguments, got {error}"),
    }
}

fn parse_error(items: &[&str]) -> String {
    match CliConfig::parse(argv(items)) {
        Err(error) => error.to_string(),
        Ok(_) => panic!("expected a parse error for {items:?}"),
    }
}

#[test]
fn defaults_enable_auto_mode() {
    let args = config(&["-i", "in.png", "-o", "out.svg"]);
    assert!(args.is_auto());
    assert_eq!(args.colors, None);
    assert_eq!(args.error_threshold, None);
    assert_eq!(args.corner_threshold, None);
    assert_eq!(args.epsilon, None);
    assert_eq!(args.precision, None);
    assert_eq!(args.preset, None);
    assert_eq!(args.verbosity, Verbosity::Normal);

    let explicit_auto = config(&["-i", "in.png", "-o", "out.svg", "--preset", "auto"]);
    assert!(explicit_auto.is_auto());
    assert_eq!(explicit_auto.preset, Some(Preset::Auto));
    assert_eq!(explicit_auto.colors, None);
}

#[test]
fn presets_tune_every_parameter() {
    let logo = config(&["-i", "a.png", "-o", "b.svg", "--preset", "logo"]);
    assert!(!logo.is_auto());
    assert_eq!(logo.preset, Some(Preset::Logo));
    assert_eq!(logo.colors, Some(8));
    assert!((logo.error_threshold.expect("logo error") - 1.5).abs() < f64::EPSILON);
    assert!((logo.corner_threshold.expect("logo corner") - 110.0).abs() < f64::EPSILON);
    assert!((logo.epsilon.expect("logo epsilon") - 0.8).abs() < f64::EPSILON);
    assert_eq!(logo.precision, Some(2));

    let illustration = config(&["-i", "a.png", "-o", "b.svg", "--preset", "illustration"]);
    assert_eq!(illustration.colors, Some(16));
    assert!((illustration.error_threshold.expect("ill err") - 2.5).abs() < f64::EPSILON);
    assert!((illustration.corner_threshold.expect("ill corner") - 130.0).abs() < f64::EPSILON);
    assert!((illustration.epsilon.expect("ill eps") - 1.2).abs() < f64::EPSILON);

    let fast = config(&["-i", "a.png", "-o", "b.svg", "--preset", "fast"]);
    assert_eq!(fast.colors, Some(4));
    assert!((fast.error_threshold.expect("fast err") - 3.0).abs() < f64::EPSILON);
    assert!((fast.epsilon.expect("fast eps") - 1.5).abs() < f64::EPSILON);

    let message = parse_error(&["-i", "a.png", "-o", "b.svg", "--preset", "poster"]);
    assert!(message.contains("Unknown preset"), "{message}");
}

#[test]
fn explicit_flags_override_auto_and_preset_in_any_order() {
    let before = config(&[
        "--epsilon",
        "0.1",
        "--preset",
        "logo",
        "-i",
        "a.png",
        "-o",
        "b.svg",
    ]);
    let after = config(&[
        "--preset",
        "logo",
        "--epsilon",
        "0.1",
        "-i",
        "a.png",
        "-o",
        "b.svg",
    ]);
    for args in [before, after] {
        assert!((args.epsilon.expect("epsilon override") - 0.1).abs() < f64::EPSILON);
        assert_eq!(args.colors, Some(8));
    }

    let auto_override = config(&["-i", "a.png", "-o", "b.svg", "-c", "4"]);
    assert!(auto_override.is_auto());
    assert_eq!(auto_override.colors, Some(4));
    assert_eq!(auto_override.epsilon, None);
}

#[test]
fn precision_accepts_two_and_three_only() {
    let strict = config(&["-i", "a.png", "-o", "b.svg", "--precision", "3"]);
    assert_eq!(strict.precision, Some(3));
    let message = parse_error(&["-i", "a.png", "-o", "b.svg", "--precision", "4"]);
    assert!(message.contains("--precision"), "{message}");
    let message = parse_error(&["-i", "a.png", "-o", "b.svg", "--precision", "1"]);
    assert!(message.contains("--precision"), "{message}");
}

#[test]
fn verbosity_flags_are_parsed_and_conflicts_rejected() {
    let quiet = config(&["-i", "a.png", "-o", "b.svg", "-q"]);
    assert_eq!(quiet.verbosity, Verbosity::Quiet);
    let verbose = config(&["-i", "a.png", "-o", "b.svg", "--verbose"]);
    assert_eq!(verbose.verbosity, Verbosity::Verbose);
    let message = parse_error(&["-i", "a.png", "-o", "b.svg", "-q", "-v"]);
    assert!(message.contains("mutually exclusive"), "{message}");
}

#[test]
fn colors_are_clamped_into_the_palette_range() {
    let low = config(&["-i", "a.png", "-o", "b.svg", "-c", "0"]);
    assert_eq!(low.colors, Some(1));
    let high = config(&["-i", "a.png", "-o", "b.svg", "-c", "4096"]);
    assert_eq!(high.colors, Some(256));
    let exact = config(&["--input", "a.png", "--output", "b.svg", "--colors", "16"]);
    assert_eq!(exact.colors, Some(16));
}

#[test]
fn required_arguments_are_enforced() {
    assert!(parse_error(&["-i", "a.png"]).contains("--output"));
    assert!(parse_error(&["-o", "b.svg"]).contains("--input"));
    assert!(parse_error(&[]).contains("required"));
}

#[test]
fn malformed_input_is_rejected() {
    let missing = parse_error(&["-i", "a.png", "-o", "b.svg", "-c"]);
    assert!(missing.contains("Missing value"), "{missing}");
    let invalid = parse_error(&["-i", "a.png", "-o", "b.svg", "--epsilon", "wide"]);
    assert!(invalid.contains("Invalid value"), "{invalid}");
    let unknown = parse_error(&["-i", "a.png", "-o", "b.svg", "--bogus", "1"]);
    assert!(unknown.contains("Unknown argument"), "{unknown}");
}

#[test]
fn help_and_version_short_circuit() {
    assert!(matches!(CliConfig::parse(argv(&["-h"])), Ok(Command::Help)));
    assert!(matches!(
        CliConfig::parse(argv(&["--help"])),
        Ok(Command::Help)
    ));
    assert!(matches!(
        CliConfig::parse(argv(&["-V"])),
        Ok(Command::Version)
    ));
    assert!(matches!(
        CliConfig::parse(argv(&["--version"])),
        Ok(Command::Version)
    ));
}
