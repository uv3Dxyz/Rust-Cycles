use crate::math::*;
use std::path::Path;
mod hdr;
mod png;

#[derive(Copy, Clone, PartialEq)]
pub(crate) enum Extension {
    Repeat,
    Extend,
    Mirror,
    Clip,
}
#[derive(Copy, Clone, PartialEq)]
pub(crate) enum Filter {
    Closest,
    Linear,
    Cubic,
}
#[derive(Copy, Clone)]
pub(crate) struct Sampling {
    pub env: bool,
    pub alpha: bool,
    pub x: Extension,
    pub y: Extension,
    pub filter: Filter,
}
/// Decoded, top-down image with RGB and alpha samples in row-major order.
pub struct Image {
    pub width: usize,
    pub height: usize,
    pub pixels: Vec<(Vec3, f32)>,
}
fn linear_channel(x: f32) -> f32 {
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}
fn check_size(w: usize, h: usize) -> Result<usize, String> {
    w.checked_mul(h)
        .filter(|n| (1..=64_000_000).contains(n))
        .ok_or_else(|| "invalid texture dimensions".to_owned())
}
fn token<'a>(bytes: &mut &'a [u8]) -> Result<&'a str, String> {
    loop {
        *bytes = bytes.trim_ascii_start();
        if bytes.first() != Some(&b'#') {
            break;
        }
        let n = bytes
            .iter()
            .position(|x| *x == b'\n')
            .ok_or("unfinished comment")?;
        *bytes = &bytes[n + 1..];
    }
    let n = bytes
        .iter()
        .position(u8::is_ascii_whitespace)
        .unwrap_or(bytes.len());
    if n == 0 {
        return Err("unexpected end of texture".into());
    }
    let (a, b) = bytes.split_at(n);
    *bytes = b;
    std::str::from_utf8(a).map_err(|e| e.to_string())
}
impl Image {
    /// Keep values unchanged when `linear` is set. Otherwise convert 8-bit
    /// color channels from sRGB. Floating-point images are always linear.
    pub fn read(path: &Path, linear: bool) -> Result<Self, String> {
        let data = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::decode(&data, linear).map_err(|e| format!("{}: {e}", path.display()))
    }
    pub(crate) fn decode(data: &[u8], linear: bool) -> Result<Self, String> {
        let mut img = if data.starts_with(b"\x89PNG\r\n\x1a\n") {
            png::decode(data)
        } else if data.starts_with(&[255, 216]) {
            #[cfg(feature = "jpeg")]
            {
                use zune_jpeg::{JpegDecoder, zune_core::bytestream::ZCursor};
                let mut decoder = JpegDecoder::new(ZCursor::new(data));
                decoder.decode_headers().map_err(|e| e.to_string())?;
                let (width, height) = decoder.output_dimensions().ok_or("missing JPEG size")?;
                let len = check_size(width, height)?;
                let raw = decoder.decode().map_err(|e| e.to_string())?;
                let channels = raw.len() / len;
                if !matches!(channels, 1 | 3) || channels * len != raw.len() {
                    return Err("unsupported JPEG color space".into());
                }
                let pixels = raw
                    .chunks_exact(channels)
                    .map(|p| {
                        let c = if channels == 1 {
                            ONE * p[0] as f32
                        } else {
                            Vec3(p[0] as f32, p[1] as f32, p[2] as f32)
                        };
                        (c / 255., 1.)
                    })
                    .collect();
                Ok(Self {
                    width,
                    height,
                    pixels,
                })
            }
            #[cfg(not(feature = "jpeg"))]
            Err("JPEG support requires the jpeg feature".into())
        } else if data.starts_with(b"#?RADIANCE") || data.starts_with(b"#?RGBE") {
            hdr::radiance(data)
        } else if data.starts_with(&[0x76, 0x2f, 0x31, 0x01]) {
            hdr::exr(data)
        } else {
            Self::portable(data)
        }?;
        if !linear
            && (data.starts_with(b"P3")
                || data.starts_with(b"P6")
                || data.starts_with(b"\x89PNG")
                || data.starts_with(&[255, 216]))
        {
            for (p, _) in &mut img.pixels {
                *p = p.map(linear_channel);
            }
        }
        Ok(img)
    }
    fn portable(mut bytes: &[u8]) -> Result<Self, String> {
        let kind = token(&mut bytes)?;
        if !matches!(kind, "PF" | "P3" | "P6") {
            return Err("expected PNG, PPM, RGB PFM, HDR or scanline EXR".into());
        }
        let width = token(&mut bytes)?.parse().map_err(|_| "invalid width")?;
        let height = token(&mut bytes)?.parse().map_err(|_| "invalid height")?;
        let len = check_size(width, height)?;
        let scale_token = token(&mut bytes)?;
        if kind != "PF" && scale_token.parse::<u8>().is_err() {
            return Err("expected 8-bit PPM".into());
        }
        let scale: f32 = scale_token.parse().map_err(|_| "invalid texture scale")?;
        if !scale.is_finite() || scale == 0. {
            return Err("invalid scale".into());
        }
        bytes = bytes
            .strip_prefix(b"\r\n")
            .or_else(|| bytes.get(1..))
            .ok_or("missing pixels")?;
        let mut pixels = vec![];
        if kind == "PF" {
            let bytes = bytes.get(..len * 12).ok_or("truncated PFM")?;
            for row in bytes.chunks_exact(width * 12).rev() {
                for p in row.as_chunks::<12>().0 {
                    let channel = |i: usize| {
                        let a = p[i..i + 4].try_into().unwrap();
                        let x = if scale < 0. {
                            f32::from_le_bytes(a)
                        } else {
                            f32::from_be_bytes(a)
                        };
                        x * scale.abs()
                    };
                    let c = Vec3(channel(0), channel(4), channel(8));
                    if !c.finite() {
                        return Err("non-finite texture".into());
                    }
                    pixels.push((c, 1.));
                }
            }
        } else {
            if !(1. ..=255.).contains(&scale) {
                return Err("expected 8-bit PPM".into());
            }
            let mut channel = || -> Result<f32, String> {
                let x: u8 = if kind == "P3" {
                    token(&mut bytes)?.parse().map_err(|_| "invalid channel")?
                } else {
                    let (&a, b) = bytes.split_first().ok_or("truncated PPM")?;
                    bytes = b;
                    a
                };
                if x as f32 > scale {
                    return Err("PPM channel exceeds maximum".into());
                }
                Ok(x as f32 / scale)
            };
            for _ in 0..len {
                pixels.push((Vec3(channel()?, channel()?, channel()?), 1.));
            }
        }
        Ok(Self {
            width,
            height,
            pixels,
        })
    }
    pub(crate) fn sample(&self, uv: Vec3, s: Sampling) -> Vec3 {
        let map = |t: f32, ext| match ext {
            Extension::Repeat if (0. ..1.).contains(&t) => t,
            Extension::Repeat => t.rem_euclid(1.),
            Extension::Mirror => 1. - (t.rem_euclid(2.) - 1.).abs(),
            Extension::Clip => t.clamp(-1., 2.),
            Extension::Extend => t.clamp(0., 1.),
        };
        let tx = map(uv.0, s.x) * self.width as f32;
        let ty = map(uv.1, s.y);
        let u = tx - 0.5;
        let v = (1. - ty) * self.height as f32 - 0.5;
        let x = u.floor() as i32;
        let y = v.floor() as i32;
        let index = |i: i32, n: usize, ext| {
            let n = n as i32;
            if (0..n).contains(&i) {
                return i;
            }
            match ext {
                Extension::Repeat => i.rem_euclid(n),
                Extension::Mirror => {
                    let t = i.rem_euclid(2 * n);
                    t.min(2 * n - 1 - t)
                }
                Extension::Clip if i < 0 || i >= n => -1,
                _ => i.clamp(0, n - 1),
            }
        };
        let get = |i, j| {
            let col = index(i, self.width, s.x);
            let row = index(j, self.height, s.y);
            if col < 0 || row < 0 {
                return ZERO;
            }
            let (c, a) = self.pixels[row as usize * self.width + col as usize];
            if s.alpha { ONE * a } else { c }
        };
        let (a, b) = (u - x as f32, v - y as f32);
        if s.filter == Filter::Linear
            && !s.alpha
            && x >= 0
            && y >= 0
            && (x as usize) + 1 < self.width
            && (y as usize) + 1 < self.height
        {
            let offset = y as usize * self.width + x as usize;
            let row = |i: usize| self.pixels[i].0.mix(self.pixels[i + 1].0, a);
            return row(offset).mix(row(offset + self.width), b);
        }
        match s.filter {
            // Select the texel in UV space before flipping to top-down storage.
            Filter::Closest => get(
                tx.floor() as i32,
                self.height as i32 - 1 - (ty * self.height as f32).floor() as i32,
            ),
            Filter::Linear => {
                let row = |j| get(x, j).mix(get(x + 1, j), a);
                row(y).mix(row(y + 1), b)
            }
            Filter::Cubic => {
                let weights = |t: f32| {
                    [
                        (1. - t).powi(3) / 6.,
                        (4. - 6. * t * t + 3. * t * t * t) / 6.,
                        (1. + 3. * t + 3. * t * t - 3. * t * t * t) / 6.,
                        t * t * t / 6.,
                    ]
                };
                let mut color = ZERO;
                for (j, wy) in weights(b).into_iter().enumerate() {
                    for (i, wx) in weights(a).into_iter().enumerate() {
                        color += get(x + i as i32 - 1, y + j as i32 - 1) * (wx * wy);
                    }
                }
                color
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn closest_texels_have_consistent_lower_edges() {
        let image = Image::portable(b"P3\n2 2\n1\n1 0 0  0 1 0\n0 0 1  1 1 1\n").unwrap();
        let sample = |u, v, ext| {
            image.sample(
                Vec3(u, v, 0.),
                Sampling {
                    env: false,
                    alpha: false,
                    x: ext,
                    y: ext,
                    filter: Filter::Closest,
                },
            )
        };
        use Extension::*;
        assert_eq!(sample(0., 0., Repeat), Z);
        assert_eq!(sample(0.5, 0.5, Clip), Y);
        assert_eq!(sample(0., 1., Clip), ZERO);
        assert_eq!(sample(0., 1., Repeat), Z);
        assert_eq!(sample(0., 1., Mirror), X);
        assert_eq!(sample(-0.25, -0.25, Repeat), Y);
        assert_eq!(sample(1., 0., Extend), ONE);
    }
    #[test]
    fn invalid_ppm_range_is_rejected() {
        assert!(Image::portable(b"P3 1 1 2.5 0 1 0").is_err());
        assert!(Image::portable(b"P6 1 1 2\n\x02\x03\x01").is_err());
    }
}
