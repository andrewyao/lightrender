//! Compares renders before and after a change: for each pair of PNGs of the
//! same size, how many pixels differ by more than a threshold in any
//! channel, and the largest difference. With `--out`, also writes an image
//! of where they differ.
//!
//! cargo run -p lightrender --example pngdiff -- before.png after.png [--threshold 8] [--out diff.png]
//! cargo run -p lightrender --example pngdiff -- before-dir after-dir [--threshold 8]

use std::error::Error;
use std::path::{Path, PathBuf};

fn read(path: &Path) -> Result<([u32; 2], Vec<u8>), Box<dyn Error>> {
    let mut decoder = png::Decoder::new(std::io::BufReader::new(std::fs::File::open(path)?));
    decoder.set_transformations(
        png::Transformations::normalize_to_color8() | png::Transformations::ALPHA,
    );
    let mut reader = decoder.read_info()?;
    let mut buf = vec![0; reader.output_buffer_size().ok_or("image too large")?];
    let info = reader.next_frame(&mut buf)?;
    buf.truncate(info.buffer_size());
    if info.color_type != png::ColorType::Rgba {
        return Err(format!("{}: not RGBA after expansion", path.display()).into());
    }
    Ok(([info.width, info.height], buf))
}

/// Pixels differing by more than `threshold`, out of all, and the largest
/// channel difference.
fn compare(
    a: &Path,
    b: &Path,
    threshold: u8,
    out: Option<&Path>,
) -> Result<(usize, usize, u8), Box<dyn Error>> {
    let (sa, pa) = read(a)?;
    let (sb, pb) = read(b)?;
    if sa != sb {
        return Err(format!("{} is {sa:?}, {} is {sb:?}", a.display(), b.display()).into());
    }
    let mut changed = 0;
    let mut worst = 0;
    let mut map = Vec::with_capacity(pa.len());
    for (x, y) in pa.chunks_exact(4).zip(pb.chunks_exact(4)) {
        let d = (0..3).map(|c| x[c].abs_diff(y[c])).max().unwrap_or(0);
        worst = worst.max(d);
        if d > threshold {
            changed += 1;
            map.extend([255, 0, 255, 255]);
        } else {
            let grey = (u16::from(x[0]) + u16::from(x[1]) + u16::from(x[2])) / 6;
            map.extend([grey as u8; 3].into_iter().chain([255]));
        }
    }
    if let Some(out) = out {
        lightrender::write_png(out, sa, &map)?;
    }
    Ok((changed, pa.len() / 4, worst))
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    let mut paths: Vec<PathBuf> = Vec::new();
    let mut threshold = 8;
    let mut out = None;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--threshold" => threshold = args.next().ok_or("--threshold needs a value")?.parse()?,
            "--out" => out = Some(PathBuf::from(args.next().ok_or("--out needs a path")?)),
            _ => paths.push(a.into()),
        }
    }
    let [before, after] = <[PathBuf; 2]>::try_from(paths).map_err(|_| "want two paths")?;
    let pairs: Vec<(PathBuf, PathBuf)> = if before.is_dir() {
        let mut names: Vec<PathBuf> = std::fs::read_dir(&before)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|e| e == "png"))
            .collect();
        names.sort();
        names
            .into_iter()
            .filter_map(|p| {
                let other = after.join(p.file_name()?);
                Some((p, other))
            })
            .collect()
    } else {
        vec![(before, after)]
    };
    let mut any = false;
    for (a, b) in &pairs {
        if !b.exists() {
            println!("{}: missing after", a.display());
            any = true;
            continue;
        }
        let (changed, all, worst) = compare(a, b, threshold, out.as_deref())?;
        any |= changed > 0;
        println!(
            "{}: {changed} of {all} pixels ({:.3}%) differ by more than {threshold}; largest {worst}",
            a.file_name()
                .map_or_else(|| a.display().to_string(), |n| n.to_string_lossy().into()),
            100.0 * changed as f64 / all.max(1) as f64
        );
    }
    if any {
        std::process::exit(1);
    }
    Ok(())
}
