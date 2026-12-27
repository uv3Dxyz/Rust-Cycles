use super::*;

struct Reader<'a>(&'a [u8]);
impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let (part, rest) = self.0.split_at_checked(n).ok_or("truncated image")?;
        self.0 = rest;
        Ok(part)
    }
    fn text(&mut self, delimiter: u8) -> Result<&'a str, String> {
        let len = self
            .0
            .iter()
            .position(|&b| b == delimiter)
            .ok_or("unterminated image header")?;
        std::str::from_utf8(&self.take(len + 1)?[..len]).map_err(|e| e.to_string())
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn byte(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
}

pub(super) fn radiance(data: &[u8]) -> Result<Image, String> {
    let mut r = Reader(data);
    while !r.text(b'\n')?.trim().is_empty() {}
    let layout: Vec<_> = r.text(b'\n')?.split_whitespace().collect();
    let ["-Y", h, "+X", w] = layout[..] else {
        return Err("expected -Y +X RGBE scanlines".into());
    };
    let width = w.parse().map_err(|_| "invalid RGBE width")?;
    let height = h.parse().map_err(|_| "invalid RGBE height")?;
    check_size(width, height)?;
    let mut pixels = vec![];
    let mut row = vec![[0u8; 4]; width];
    for _ in 0..height {
        if (8..=32767).contains(&width) && r.0.starts_with(&[2, 2, (width >> 8) as u8, width as u8])
        {
            r.take(4)?;
            for k in 0..4 {
                let mut x = 0;
                while x < width {
                    let code = r.byte()? as usize;
                    let len = if code > 128 { code - 128 } else { code };
                    if len == 0 || x + len > width {
                        return Err("invalid RGBE run length".into());
                    }
                    let chunk = &mut row[x..x + len];
                    if code > 128 {
                        let value = r.byte()?;
                        for pixel in chunk {
                            pixel[k] = value;
                        }
                    } else {
                        for pixel in chunk {
                            pixel[k] = r.byte()?;
                        }
                    }
                    x += len;
                }
            }
        } else {
            for pixel in &mut row {
                pixel.copy_from_slice(r.take(4)?);
            }
        }
        for &[a, b, c, e] in &row {
            let scale = if e == 0 {
                0.
            } else {
                2f32.powi(e as i32 - 136)
            };
            pixels.push((Vec3(a as f32, b as f32, c as f32) * scale, 1.));
        }
    }
    Ok(Image {
        width,
        height,
        pixels,
    })
}

fn half(bits: u16) -> f32 {
    let sign = if bits >> 15 == 0 { 1. } else { -1. };
    let exponent = (bits >> 10) & 31;
    let mantissa = (bits & 1023) as f32;
    sign * match exponent {
        0 => mantissa * 2f32.powi(-24),
        31 => 0.,
        _ => (1. + mantissa / 1024.) * 2f32.powi(exponent as i32 - 15),
    }
}
fn unzip(bytes: &[u8], size: usize) -> Result<Vec<u8>, String> {
    let mut delta = png::inflate(bytes, size)?;
    for i in 1..size {
        delta[i] = delta[i].wrapping_add(delta[i - 1]).wrapping_sub(128);
    }
    let mut raw = Vec::with_capacity(size);
    for i in 0..size {
        raw.push(delta[i / 2 + (i % 2) * size.div_ceil(2)]);
    }
    Ok(raw)
}

// Single-part RGB(A) scanlines. Tiled, deep and subsampled data are rejected.
pub(super) fn exr(data: &[u8]) -> Result<Image, String> {
    let mut r = Reader(&data[4..]);
    if r.u32()? & !0x400 != 2 {
        return Err("expected single-part scanline EXR".into());
    }
    let mut channels = vec![];
    let mut compression = 255;
    let mut window = None;
    loop {
        let key = r.text(0)?;
        if key.is_empty() {
            break;
        }
        let _kind = r.text(0)?;
        let len = r.u32()? as usize;
        let mut value = Reader(r.take(len)?);
        match key {
            "compression" => compression = value.byte()?,
            "dataWindow" => {
                let mut coord = || value.u32().map(|n| n as i32 as i64);
                window = Some([coord()?, coord()?, coord()?, coord()?]);
            }
            "channels" => loop {
                let name = value.text(0)?;
                if name.is_empty() {
                    break;
                }
                let kind = value.u32()?;
                value.take(4)?;
                if kind > 2 || value.u32()? != 1 || value.u32()? != 1 || channels.len() >= 64 {
                    return Err("unsupported EXR channel layout".into());
                }
                if channels.iter().any(|&(n, _)| n == name) {
                    return Err("duplicate EXR channel".into());
                }
                channels.push((name, kind));
            },
            _ => (),
        }
    }
    if !["R", "G", "B"]
        .iter()
        .all(|key| channels.iter().any(|(n, _)| n == key))
    {
        return Err("EXR requires RGB channels".into());
    }
    let [x0, y0, x1, y1] = window.ok_or("missing EXR data window")?;
    let width = (x1 - x0 + 1) as usize;
    let height = (y1 - y0 + 1) as usize;
    let count = check_size(width, height)?;
    let lines = match compression {
        0 | 2 => 1,
        3 => 16,
        _ => return Err("EXR compression must be NONE, ZIPS or ZIP".into()),
    };
    let bytes_per_pixel: usize = channels
        .iter()
        .map(|&(_, kind)| if kind == 1 { 2 } else { 4 })
        .sum();
    let offsets = r.take(height.div_ceil(lines) * 8)?;
    let mut pixels = vec![(ZERO, 1.); count];
    let mut decoded = vec![false; height];
    for offset in offsets.as_chunks::<8>().0 {
        let address = u64::from_le_bytes(*offset) as usize;
        let mut block = Reader(data.get(address..).ok_or("invalid EXR scanline offset")?);
        let y = (block.u32()? as i32 as i64 - y0) as usize;
        if y >= height {
            return Err("invalid EXR scanline".into());
        }
        let n = block.u32()? as usize;
        let bytes = block.take(n)?;
        let rows = (height - y).min(lines);
        let expected = rows * width * bytes_per_pixel;
        let unpacked;
        let mut raw = if n == expected {
            Reader(bytes)
        } else if compression != 0 && n < expected {
            unpacked = unzip(bytes, expected)?;
            Reader(&unpacked)
        } else {
            return Err("invalid EXR scanline length".into());
        };
        for j in y..y + rows {
            if decoded[j] {
                return Err("duplicate EXR scanline".into());
            }
            decoded[j] = true;
            for &(name, kind) in &channels {
                if !matches!(name, "R" | "G" | "B" | "A") {
                    raw.take(width * if kind == 1 { 2 } else { 4 })?;
                    continue;
                }
                for (p, a) in &mut pixels[j * width..(j + 1) * width] {
                    let v = match kind {
                        1 => half(u16::from_le_bytes(raw.take(2)?.try_into().unwrap())),
                        2 => f32::from_bits(raw.u32()?),
                        _ => raw.u32()? as f32,
                    };
                    let v = if v.is_finite() { v } else { 0. };
                    match name {
                        "R" => p.0 = v,
                        "G" => p.1 = v,
                        "B" => p.2 = v,
                        "A" => *a = v,
                        _ => (),
                    }
                }
            }
        }
    }
    if decoded.contains(&false) {
        return Err("incomplete EXR".into());
    }
    Ok(Image {
        width,
        height,
        pixels,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rgbe_runs_and_half_values() {
        let mut data = b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 8\n".to_vec();
        data.extend([2, 2, 0, 8, 136, 128, 136, 64, 136, 32, 136, 131]);
        let img = radiance(&data).unwrap();
        assert_eq!(img.pixels, vec![(Vec3(4., 2., 1.), 1.); 8]);
        assert_eq!(half(0x3c00), 1.);
        assert_eq!(half(0xc000), -2.);
        assert_eq!(half(1), 2f32.powi(-24));
    }
}
