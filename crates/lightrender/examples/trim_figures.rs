//! Cuts a version 4 people file (LSFG, see `figure.rs`) down to what a game
//! draws: its first `--bodies` bodies, only the clips it names, and each
//! texture halved `--halve` times.
//!
//! cargo run -p lightrender --example trim_figures -- in.bin out.bin \
//!     --bodies 1 --halve 1 --clips Idle_Loop,Walk_Loop,Jog_Fwd_Loop,Sprint_Loop,Jump_Loop

use std::error::Error;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.at.checked_add(n).filter(|&e| e <= self.bytes.len());
        let out = &self.bytes[self.at..end.ok_or("truncated")?];
        self.at += n;
        Ok(out)
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<usize> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into()?).into())
    }
    fn u32(&mut self) -> Result<usize> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into()?) as usize)
    }
    fn name(&mut self) -> Result<&'a [u8]> {
        let n = self.u8()?.into();
        self.take(n)
    }
}

const REST: usize = 7 * 4;
const INVERSE_BIND: usize = 12 * 4;
const VERTEX: usize = 3 * 4 + 4 + 2 * 2 + 4 + 4;

fn trim(bytes: &[u8], bodies: usize, clips: &[&str], halve: u32) -> Result<Vec<u8>> {
    let mut r = Reader { bytes, at: 0 };
    if r.take(4)? != b"LSFG" || r.u32()? != 4 {
        return Err("not a version 4 LSFG file".into());
    }
    let joints = r.u16()?;
    for _ in 0..joints {
        r.name()?;
        r.take(1 + REST)?;
    }
    let mut out = bytes[..r.at].to_vec();

    let mut kept = Vec::new();
    for _ in 0..r.u8()? {
        let start = r.at;
        let name = r.name()?;
        r.take(8)?;
        let samples = r.u16()?;
        let moves = r.take(joints)?;
        r.take(samples * joints * 8)?;
        for &m in moves {
            r.take(if m != 0 { samples } else { 1 } * 12)?;
        }
        if clips.iter().any(|c| c.as_bytes() == name) {
            kept.push(&bytes[start..r.at]);
        }
    }
    if kept.len() != clips.len() {
        return Err(format!("found {} of the {} clips named", kept.len(), clips.len()).into());
    }
    out.push(kept.len() as u8);
    kept.iter().for_each(|c| out.extend_from_slice(c));

    let count = usize::from(r.u8()?);
    if bodies == 0 || bodies > count {
        return Err(format!("the file has {count} bodies").into());
    }
    out.push(bodies as u8);
    for _ in 0..bodies {
        let start = r.at;
        r.take(4 + joints * (REST + INVERSE_BIND))?;
        let vertices = r.u32()?;
        r.take(vertices * VERTEX)?;
        let indices = r.u32()?;
        r.take(indices * 2)?;
        out.extend_from_slice(&bytes[start..r.at]);
        let n = r.u32()?;
        let png = r.take(n)?;
        let png = shrink(png, halve)?;
        out.extend_from_slice(&(png.len() as u32).to_le_bytes());
        out.extend_from_slice(&png);
    }
    Ok(out)
}

/// The PNG halved `times` times, each texel the mean of the four it covers.
fn shrink(png_bytes: &[u8], times: u32) -> Result<Vec<u8>> {
    if times == 0 {
        return Ok(png_bytes.to_vec());
    }
    let mut decoder = png::Decoder::new(std::io::Cursor::new(png_bytes));
    decoder.set_transformations(
        png::Transformations::normalize_to_color8() | png::Transformations::ALPHA,
    );
    let mut reader = decoder.read_info()?;
    let mut rgba = vec![0; reader.output_buffer_size().ok_or("image too large")?];
    let info = reader.next_frame(&mut rgba)?;
    rgba.truncate(info.buffer_size());
    let (mut w, mut h) = (info.width as usize, info.height as usize);
    for _ in 0..times {
        let (hw, hh) = (w / 2, h / 2);
        let mut half = vec![0u8; hw * hh * 4];
        for y in 0..hh {
            for x in 0..hw {
                for c in 0..4 {
                    let at = |dx: usize, dy: usize| {
                        u32::from(rgba[((2 * y + dy) * w + 2 * x + dx) * 4 + c])
                    };
                    let sum = at(0, 0) + at(1, 0) + at(0, 1) + at(1, 1);
                    half[(y * hw + x) * 4 + c] = ((sum + 2) / 4) as u8;
                }
            }
        }
        (rgba, w, h) = (half, hw, hh);
    }
    let mut out = Vec::new();
    let mut encoder = png::Encoder::new(&mut out, w as u32, h as u32);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.set_compression(png::Compression::High);
    encoder.write_header()?.write_image_data(&rgba)?;
    Ok(out)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .ok_or_else(|| format!("missing {name}"))
    };
    let [input, output] = [0, 1].map(|i| args.get(i).filter(|a| !a.starts_with("--")));
    let (Some(input), Some(output)) = (input, output) else {
        return Err(
            "usage: trim_figures in.bin out.bin --bodies N --halve K --clips A,B,...".into(),
        );
    };
    let bodies = flag("--bodies")?.parse()?;
    let halve = flag("--halve")?.parse()?;
    let clips: Vec<&str> = flag("--clips")?.split(',').collect();
    let bytes = std::fs::read(input)?;
    let out = trim(&bytes, bodies, &clips, halve)?;
    std::fs::write(output, &out)?;
    println!("{} -> {} bytes", bytes.len(), out.len());
    Ok(())
}
