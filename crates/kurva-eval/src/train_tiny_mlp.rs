//! Offline trainer entry point for `kurva` int8-quantized Tiny-MLP classifiers.
#![forbid(unsafe_code)]

mod mlp_optim;
mod train_corner_mlp;
mod train_profile_mlp;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let mut model = String::new();
    while let Some(arg) = args.next() {
        if arg == "--model" {
            if let Some(val) = args.next() {
                model = val;
            }
        }
    }

    match model.as_str() {
        "corner" => train_corner_mlp::train_and_export()?,
        "profile" => train_profile_mlp::train_and_export()?,
        other => {
            return Err(
                format!("unknown --model '{other}'; expected 'corner' or 'profile'").into(),
            );
        }
    }
    Ok(())
}
