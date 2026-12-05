# Accessibility Statement

## Commitment

The `kurva` project is committed to making both the command-line tool and its generated SVG documents usable, predictable, and accessible across platforms and assistive technologies.

## Command-Line Accessibility

- **Screen-Reader Friendly Output**: Terminal diagnostics use plain ASCII severity prefixes (`[INFO]`, `[WARN]`, `[ERROR]`) without decorative Unicode symbols, emojis, or reliance on color-only cues.
- **No Interactive Prompts**: Every operation is deterministic and flag-driven, supporting full keyboard-only workflows, scripting, and automated pipelines.
- **Clear Documentation**: Help output (`kurva --help`) and error diagnostics avoid terse abbreviations and provide actionable context.

## Generated SVG Output

- **Explicit Viewport Sizing**: Emitted `<svg>` documents always include explicit `width`, `height`, and `viewBox` attributes for predictable scaling across browsers, screen magnifiers, and vector editors.
- **High-Precision Geometry**: Output vectors scale cleanly without pixelation for low-vision magnification and high-DPI displays.
- **Clean Structural Grouping**: Shapes sharing the same color are grouped into compact, well-formed `<path>` elements with standard `fill` and `fill-rule` attributes.

## Supported Environments

- **Operating Systems**: Windows (`x86_64`), Linux (`x86_64`), and macOS (`aarch64`).
- **Inputs & Outputs**: Standard PNG/JPEG rasters to W3C-compliant SVG 1.1 / SVG 2 documents.

## Known Limitations

- Because `kurva` converts raster images automatically without external semantic metadata, generated `<svg>` files do not automatically include `<title>` or `<desc>` descriptions for screen readers. Users embedding generated SVGs in web applications should add appropriate `<title>`, `<desc>`, or `aria-label` attributes as needed.

## Reporting Accessibility Barriers

If you encounter any accessibility barriers in the CLI, documentation, installers, or generated SVG output, please open an issue on GitHub or contact `nagibmnagib01@gmail.com` so we can investigate and improve support.
