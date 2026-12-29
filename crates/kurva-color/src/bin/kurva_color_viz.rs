#![forbid(unsafe_code)]
//! Lightweight CLI tool for visually inspecting `kurva-color` outputs and metrics.

use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use kurva_color::corpus::generate_corpus;
use kurva_color::{
    evaluate_quality, preprocess_rgba, process_rgba, render_contact_sheet, ColorConfig,
    DenoisePolicy,
};
use kurva_types::{ColorMode, DetailLevel};

fn main() {
    if let Err(err) = run() {
        eprintln!("[ERROR] {err}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args.iter().any(|a| a == "--help" || a == "-h") {
        print_usage();
        return Ok(());
    }

    let mut input: Option<PathBuf> = None;
    let mut out_sheet: Option<PathBuf> = None;
    let mut out_json: Option<PathBuf> = None;
    let mut out_preprocessed: Option<PathBuf> = None;
    let mut corpus_dir: Option<PathBuf> = None;
    let mut config = ColorConfig::default();

    let mut i = 0usize;
    while i < args.len() {
        let key = args[i].as_str();
        let next = args.get(i + 1).map(String::as_str);
        match key {
            "--input" => {
                input = Some(PathBuf::from(require_arg(key, next)?));
                i += 2;
            }
            "--out-sheet" => {
                out_sheet = Some(PathBuf::from(require_arg(key, next)?));
                i += 2;
            }
            "--out-json" => {
                out_json = Some(PathBuf::from(require_arg(key, next)?));
                i += 2;
            }
            "--out-preprocessed" => {
                out_preprocessed = Some(PathBuf::from(require_arg(key, next)?));
                i += 2;
            }
            "--generate-corpus" => {
                corpus_dir = Some(PathBuf::from(require_arg(key, next)?));
                i += 2;
            }
            "--mode" => {
                config.mode = parse_mode(require_arg(key, next)?)?;
                i += 2;
            }
            "--level" => {
                config.level = parse_level(require_arg(key, next)?)?;
                i += 2;
            }
            "--denoise" => {
                config.denoise_override = parse_denoise(require_arg(key, next)?)?;
                i += 2;
            }
            "--max-colors" => {
                let raw = require_arg(key, next)?;
                let val: u8 = raw.parse()?;
                config.max_colors_override = Some(val);
                i += 2;
            }
            other => return Err(format!("unknown argument: {other}").into()),
        }
    }

    if let Some(dir) = corpus_dir {
        run_corpus(&dir, &config)?;
        return Ok(());
    }

    let in_path = input.ok_or("missing --input <path> or --generate-corpus <dir>")?;
    let sheet_path = out_sheet.ok_or("missing --out-sheet <path.png>")?;
    let img = image::open(&in_path)?.to_rgba8();
    if let Some(pp_path) = out_preprocessed.as_deref() {
        let (pp_img, _) = preprocess_rgba(&img, &config)?;
        pp_img.save(pp_path)?;
    }
    process_and_save(&img, &config, &sheet_path, out_json.as_deref())?;
    Ok(())
}

fn run_corpus(dir: &PathBuf, config: &ColorConfig) -> Result<(), Box<dyn std::error::Error>> {
    fs::create_dir_all(dir)?;
    let samples = generate_corpus()?;
    println!(
        "[INFO] Generating {} synthetic corpus contact sheets in {}",
        samples.len(),
        dir.display()
    );

    for sample in samples {
        let orig_path = dir.join(format!("{}_orig.png", sample.name));
        let sheet_path = dir.join(format!("{}_sheet.png", sample.name));
        let json_path = dir.join(format!("{}_metrics.json", sample.name));
        sample.image.save(&orig_path)?;
        let report = process_and_save(&sample.image, config, &sheet_path, Some(&json_path))?;
        let diag = report.diagnostics.as_ref();
        let mode = diag
            .map(|d| format!("{:?}", d.resolved_mode))
            .unwrap_or_default();
        let denoise = diag.map(|d| d.denoise_applied).unwrap_or(false);
        println!(
            "[INFO] {} | mode={} denoise={} pal={} reg={} isl={} spk={} tr={} intDE={:.4} bndDE={:.4} ssim={:.4} ms={:.1}",
            sample.name,
            mode,
            denoise,
            report.palette_size,
            report.region_count,
            report.micro_island_count,
            report.speckle_count,
            report.translucent_pixel_count,
            report.interior_de_mean,
            report.boundary_de_mean,
            report.ssim_luma,
            report.elapsed_ms,
        );
    }
    Ok(())
}

fn process_and_save(
    img: &image::RgbaImage,
    config: &ColorConfig,
    sheet_path: &std::path::Path,
    json_path: Option<&std::path::Path>,
) -> Result<kurva_color::ColorQualityReport, Box<dyn std::error::Error>> {
    let t0 = Instant::now();
    let raster = process_rgba(img, config)?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let sheet = render_contact_sheet(img, &raster)?;
    sheet.save(sheet_path)?;

    let report = evaluate_quality(img, &raster, elapsed_ms);
    if let Some(jp) = json_path {
        let json = serde_json::to_string_pretty(&report)?;
        fs::write(jp, json)?;
    }
    Ok(report)
}

fn require_arg<'a>(flag: &str, next: Option<&'a str>) -> Result<&'a str, String> {
    next.ok_or_else(|| format!("missing value for {flag}"))
}

fn parse_mode(raw: &str) -> Result<ColorMode, String> {
    match raw {
        "auto" => Ok(ColorMode::Auto),
        "logo" => Ok(ColorMode::Logo),
        "logo-aa" => Ok(ColorMode::LogoAa),
        "photo" => Ok(ColorMode::Photo),
        _ => Err(format!(
            "invalid --mode '{raw}' (expected auto|logo|logo-aa|photo)"
        )),
    }
}

fn parse_level(raw: &str) -> Result<DetailLevel, String> {
    match raw {
        "low" => Ok(DetailLevel::Low),
        "med" => Ok(DetailLevel::Med),
        "high" => Ok(DetailLevel::High),
        _ => Err(format!("invalid --level '{raw}' (expected low|med|high)")),
    }
}

fn parse_denoise(raw: &str) -> Result<DenoisePolicy, String> {
    match raw {
        "auto" => Ok(DenoisePolicy::Auto),
        "off" => Ok(DenoisePolicy::Off),
        "light" => Ok(DenoisePolicy::Light),
        "strong" => Ok(DenoisePolicy::Strong),
        _ => Err(format!(
            "invalid --denoise '{raw}' (expected auto|off|light|strong)"
        )),
    }
}

fn print_usage() {
    println!("kurva-color-viz --input <image> --out-sheet <sheet.png>");
    println!("                [--out-json <metrics.json>] [--out-preprocessed <prep.png>]");
    println!("                [--mode auto|logo|logo-aa|photo] [--level low|med|high]");
    println!("                [--denoise auto|off|light|strong] [--max-colors 1..255]");
    println!("kurva-color-viz --generate-corpus <dir> [--mode ...] [--level ...]");
}
