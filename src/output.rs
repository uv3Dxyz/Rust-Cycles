use crate::{Film, Pixel, math::*};
use std::{
    fs::File,
    io::{self, BufWriter, Write},
    path::Path,
};

#[derive(Default, Clone, Copy, Debug, PartialEq)]
pub enum Pass {
    #[default]
    Combined,
    /// Full RGBA plus named auxiliary layers. Requires an EXR destination.
    All,
    Direct,
    Indirect,
    Emission,
    Environment,
    Albedo,
    Normal,
    Depth,
    Variance,
    Samples,
    Alpha,
    Uv,
    Object,
    Material,
}
#[derive(Default, Clone, Copy, Debug)]
pub enum View {
    #[default]
    Standard,
    Filmic,
    Reinhard,
    Linear,
}

pub(crate) fn srgb(v: f32) -> f32 {
    if v <= 0.0031308 {
        12.92 * v
    } else {
        1.055 * v.powf(1. / 2.4) - 0.055
    }
}
impl Pass {
    fn color(self, p: &Pixel) -> Vec3 {
        match self {
            Self::Combined | Self::All => p.color,
            Self::Direct => p.direct,
            Self::Indirect => p.indirect,
            Self::Emission => p.emission,
            Self::Environment => p.environment,
            Self::Albedo => p.albedo,
            Self::Normal => p.normal.unit(),
            Self::Depth => ONE * p.depth,
            Self::Variance => ONE * p.variance(),
            Self::Samples => ONE * p.samples as f32,
            Self::Alpha => ONE * p.alpha,
            Self::Uv => p.uv,
            Self::Object => ONE * p.object as f32,
            Self::Material => ONE * p.material as f32,
        }
    }
    fn display(self, p: &Pixel, view: View, gain: f32) -> [u8; 4] {
        let mut c = self.color(p);
        let mut alpha = 1.;
        match self {
            Self::Depth => c = ONE / (1. + p.depth),
            Self::Normal => c = (c + ONE) * 0.5,
            Self::Alpha | Self::Samples | Self::Variance | Self::Uv => (),
            Self::Object | Self::Material => {
                let id = if self == Self::Object {
                    p.object
                } else {
                    p.material
                };
                let [r, g, b, _] = id.wrapping_mul(0x9e3779b9).to_le_bytes();
                c = Vec3(r as f32, g as f32, b as f32) / 255.;
            }
            Self::Albedo => c = c.map(srgb),
            _ => {
                if self == Self::Combined {
                    alpha = p.alpha;
                    if alpha > 0. {
                        c = c / alpha;
                    }
                }
                c = (c * gain).max(ZERO);
                c = match view {
                    View::Linear => c,
                    View::Standard => c.map(srgb),
                    View::Reinhard => (c / (1. + c.luminance())).map(srgb),
                    View::Filmic => {
                        c.map(|x| srgb((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)))
                    }
                };
            }
        }
        let byte = |x: f32| (255. * x.clamp(0., 1.) + 0.5) as u8;
        [byte(c.0), byte(c.1), byte(c.2), byte(alpha)]
    }
}

const CRC_TABLE: [u32; 256] = {
    let mut table = [0; 256];
    let mut i = 0;
    while i < 256 {
        let mut v = i as u32;
        let mut j = 0;
        while j < 8 {
            v = (v >> 1) ^ (0xedb88320 & (v & 1).wrapping_neg());
            j += 1;
        }
        table[i] = v;
        i += 1;
    }
    table
};

// Slice eight bytes at a time so the CPU can overlap independent table
// lookups. Each successive table advances a byte's contribution by one zero.
static CRC_SLICES: [[u32; 256]; 8] = {
    let mut t = [CRC_TABLE; 8];
    let mut n = 1;
    while n < 8 {
        let mut i = 0;
        while i < 256 {
            let v = t[n - 1][i];
            t[n][i] = (v >> 8) ^ CRC_TABLE[(v as u8) as usize];
            i += 1;
        }
        n += 1;
    }
    t
};
fn crc_update(mut state: u32, bytes: &[u8]) -> u32 {
    let (blocks, tail) = bytes.as_chunks::<8>();
    for &[a, b, c, d, e, f, g, h] in blocks {
        let [a, b, c, d] = (state ^ u32::from_le_bytes([a, b, c, d])).to_le_bytes();
        state = CRC_SLICES[7][a as usize]
            ^ CRC_SLICES[6][b as usize]
            ^ CRC_SLICES[5][c as usize]
            ^ CRC_SLICES[4][d as usize]
            ^ CRC_SLICES[3][e as usize]
            ^ CRC_SLICES[2][f as usize]
            ^ CRC_SLICES[1][g as usize]
            ^ CRC_SLICES[0][h as usize];
    }
    for &b in tail {
        state = (state >> 8) ^ CRC_TABLE[(state as u8 ^ b) as usize];
    }
    state
}

pub(crate) fn crc(bytes: &[u8]) -> u32 {
    !crc_update(!0, bytes)
}

pub(crate) fn adler(data: &[u8]) -> u32 {
    adler_update(1, data)
}
fn adler_update(state: u32, data: &[u8]) -> u32 {
    let (mut a, mut b) = (state & 65535, state >> 16);
    for chunk in data.chunks(5552) {
        for &v in chunk {
            a += v as u32;
            b += a;
        }
        a %= 65521;
        b %= 65521;
    }
    (b << 16) | a
}
fn chunk(w: &mut impl Write, tag: &[u8; 4], data: &[u8]) -> io::Result<()> {
    w.write_all(&(data.len() as u32).to_be_bytes())?;
    w.write_all(tag)?;
    w.write_all(data)?;
    w.write_all(&(!crc_update(crc_update(!0, tag), data)).to_be_bytes())
}

impl Film {
    /// HDR formats retain linear floating point values, including negative normals.
    pub fn save(
        &self,
        path: impl AsRef<Path>,
        pass: Pass,
        view: View,
        exposure: f32,
    ) -> io::Result<()> {
        let path = path.as_ref();
        let ext = path
            .extension()
            .and_then(|x| x.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if !matches!(ext.as_str(), "png" | "ppm" | "pfm" | "exr") {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "expected .png, .ppm, .pfm or .exr",
            ));
        }
        if pass == Pass::All && ext != "exr" {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "all passes require an .exr file",
            ));
        }
        let gain = exposure.exp2();
        let mut w = BufWriter::with_capacity(256 * 1024, File::create(path)?);
        match ext.as_str() {
            "png" => self.png(&mut w, pass, view, gain, 8 * 1024 * 1024)?,
            "exr" => self.exr(&mut w, pass)?,
            "ppm" => {
                writeln!(w, "P6\n{} {}\n255", self.width, self.height)?;
                for p in &self.pixels {
                    w.write_all(&pass.display(p, view, gain)[..3])?;
                }
            }
            _ => {
                writeln!(w, "PF\n{} {}\n-1.0", self.width, self.height)?;
                for row in self.pixels.chunks(self.width as usize).rev() {
                    for p in row {
                        let c = pass.color(p);
                        for v in [c.0, c.1, c.2] {
                            w.write_all(&v.to_le_bytes())?;
                        }
                    }
                }
            }
        }
        w.flush()
    }

    fn png(
        &self,
        w: &mut impl Write,
        pass: Pass,
        view: View,
        gain: f32,
        strip_bytes: usize,
    ) -> io::Result<()> {
        w.write_all(b"\x89PNG\r\n\x1a\n")?;
        let mut hdr = self.width.to_be_bytes().to_vec();
        hdr.extend(self.height.to_be_bytes());
        hdr.extend([8, 6, 0, 0, 0]);
        chunk(w, b"IHDR", &hdr)?;
        let width = self.width as usize;
        let stride = 4 * width + 1;
        // Encode whole scanlines in bounded strips, even for long renders.
        // A stored DEFLATE block may end between any two bytes.
        let height = self.height as usize;
        let rows = height.min((strip_bytes / stride).max(1));
        let mut pixels = vec![0; stride * rows];
        let blocks = (height / rows) * pixels.len().div_ceil(65535)
            + ((height % rows) * stride).div_ceil(65535);
        let len = 6 + stride * height + 5 * blocks;
        let len = u32::try_from(len).map_err(|_| io::Error::other("PNG too large"))?;
        w.write_all(&len.to_be_bytes())?;
        let mut state = !0;
        let mut emit = |bytes: &[u8]| {
            state = crc_update(state, bytes);
            w.write_all(bytes)
        };
        emit(b"IDAT")?;
        emit(&[0x78, 0x01])?;
        let mut sum = 1;
        for (index, src) in self.pixels.chunks(width * rows).enumerate() {
            let count = src.len() / width;
            let strip = &mut pixels[..stride * count];
            crate::film::parallel_aligned(
                strip,
                0,
                256 * 1024,
                stride,
                256 * 1024,
                |start, dst| {
                    let src = &src[(start / stride) * width..];
                    for (row, values) in dst.chunks_exact_mut(stride).zip(src.chunks_exact(width)) {
                        for (rgba, p) in row[1..].as_chunks_mut::<4>().0.iter_mut().zip(values) {
                            *rgba = pass.display(p, view, gain);
                        }
                    }
                },
            );
            sum = adler_update(sum, strip);
            let last = index * rows + count == height;
            let mut blocks = strip.chunks(65535).peekable();
            while let Some(block) = blocks.next() {
                let [lo, hi] = (block.len() as u16).to_le_bytes();
                emit(&[u8::from(last && blocks.peek().is_none()), lo, hi, !lo, !hi])?;
                emit(block)?;
            }
        }
        emit(&sum.to_be_bytes())?;
        w.write_all(&(!state).to_be_bytes())?;
        chunk(w, b"IEND", &[])
    }

    fn exr(&self, w: &mut impl Write, pass: Pass) -> io::Result<()> {
        // Single-part scanline OpenEXR with uncompressed float channels.
        let mut header = vec![0x76, 0x2f, 0x31, 0x01, 2, 0, 0, 0];
        let mut attr = |name: &str, ty: &str, data: &[u8]| {
            header.extend(format!("{name}\0{ty}\0").as_bytes());
            header.extend((data.len() as u32).to_le_bytes());
            header.extend(data);
        };
        let mut layout = vec![
            ("A".into(), Pass::Alpha, 0),
            ("R".into(), pass, 0),
            ("G".into(), pass, 1),
            ("B".into(), pass, 2),
        ];
        if pass == Pass::All {
            for (name, layer) in [
                ("Albedo", Pass::Albedo),
                ("Direct", Pass::Direct),
                ("Indirect", Pass::Indirect),
                ("Emission", Pass::Emission),
                ("Environment", Pass::Environment),
                ("Normal", Pass::Normal),
            ] {
                let labels = if layer == Pass::Normal {
                    ["X", "Y", "Z"]
                } else {
                    ["R", "G", "B"]
                };
                for (i, key) in labels.into_iter().enumerate() {
                    layout.push((format!("{name}.{key}"), layer, i));
                }
            }
            layout.extend([
                ("Depth.Z".into(), Pass::Depth, 0),
                ("UV.U".into(), Pass::Uv, 0),
                ("UV.V".into(), Pass::Uv, 1),
                ("IndexOB.X".into(), Pass::Object, 0),
                ("IndexMA.X".into(), Pass::Material, 0),
                ("Variance.Y".into(), Pass::Variance, 0),
                ("Samples.Y".into(), Pass::Samples, 0),
            ]);
        }
        layout.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        let mut channels = vec![];
        for (name, _, _) in &layout {
            channels.extend(name.as_bytes());
            channels.extend([0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]);
        }
        channels.push(0);
        attr("channels", "chlist", &channels);
        attr("compression", "compression", &[0]);
        let mut window = vec![0; 8];
        window.extend((self.width - 1).to_le_bytes());
        window.extend((self.height - 1).to_le_bytes());
        attr("dataWindow", "box2i", &window);
        attr("displayWindow", "box2i", &window);
        attr("lineOrder", "lineOrder", &[0]);
        attr("pixelAspectRatio", "float", &1f32.to_le_bytes());
        attr("screenWindowCenter", "v2f", &[0; 8]);
        attr("screenWindowWidth", "float", &1f32.to_le_bytes());
        header.push(0);
        w.write_all(&header)?;
        let start = header.len() as u64 + 8 * self.height as u64;
        let size = self
            .width
            .checked_mul(layout.len() as u32 * 4)
            .filter(|&n| n < i32::MAX as u32)
            .ok_or_else(|| io::Error::other("EXR scanline too large"))?;
        for y in 0..self.height {
            w.write_all(&(start + y as u64 * (size + 8) as u64).to_le_bytes())?;
        }
        // The common RGBA layout sorts to A, B, G, R. Gather all four
        // planes while each film pixel is hot and write one complete row.
        // Very wide rows use the bounded channel encoder below.
        let width = self.width as usize;
        if pass == Pass::Combined && width <= 65536 {
            let mut line = vec![[0u8; 4]; 2 + width * 4];
            line[1] = size.to_le_bytes();
            for (y, row) in self.pixels.chunks_exact(width).enumerate() {
                line[0] = (y as u32).to_le_bytes();
                let (alpha, rest) = line[2..].split_at_mut(width);
                let (blue, rest) = rest.split_at_mut(width);
                let (green, red) = rest.split_at_mut(width);
                for (i, p) in row.iter().enumerate() {
                    alpha[i] = p.alpha.to_le_bytes();
                    blue[i] = p.color.2.to_le_bytes();
                    green[i] = p.color.1.to_le_bytes();
                    red[i] = p.color.0.to_le_bytes();
                }
                w.write_all(line.as_flattened())?;
            }
            return Ok(());
        }
        // EXR stores one plane per channel per scanline. Select the pass
        // once per plane and fill a bounded buffer of little-endian floats.
        fn encode(bytes: &mut [[u8; 4]], row: &[Pixel], sample: impl Fn(&Pixel) -> f32) {
            for (dest, p) in bytes.iter_mut().zip(row) {
                *dest = sample(p).to_le_bytes();
            }
        }
        let mut channel_bytes = vec![[0u8; 4]; (self.width as usize).min(65536)];
        for (y, row) in self.pixels.chunks(self.width as usize).enumerate() {
            w.write_all(&(y as u32).to_le_bytes())?;
            w.write_all(&size.to_le_bytes())?;
            for (name, layer, channel) in &layout {
                let opaque = name == "A" && !matches!(pass, Pass::Combined | Pass::All);
                let i = *channel;
                for src in row.chunks(channel_bytes.len()) {
                    let dst = &mut channel_bytes[..src.len()];
                    match layer {
                        Pass::Combined | Pass::All => encode(dst, src, |p| p.color[i]),
                        Pass::Albedo => encode(dst, src, |p| p.albedo[i]),
                        Pass::Direct => encode(dst, src, |p| p.direct[i]),
                        Pass::Indirect => encode(dst, src, |p| p.indirect[i]),
                        Pass::Emission => encode(dst, src, |p| p.emission[i]),
                        Pass::Environment => encode(dst, src, |p| p.environment[i]),
                        Pass::Normal => encode(dst, src, |p| p.normal.unit()[i]),
                        Pass::Depth => encode(dst, src, |p| p.depth),
                        Pass::Variance => encode(dst, src, Pixel::variance),
                        Pass::Samples => encode(dst, src, |p| p.samples as f32),
                        Pass::Alpha if opaque => dst.fill(1f32.to_le_bytes()),
                        Pass::Alpha => encode(dst, src, |p| p.alpha),
                        Pass::Uv => encode(dst, src, |p| p.uv[i]),
                        Pass::Object => encode(dst, src, |p| p.object as f32),
                        Pass::Material => encode(dst, src, |p| p.material as f32),
                    }
                    w.write_all(dst.as_flattened())?;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn combined_exr_channels_survive_both_scanline_paths() {
        for width in [7, 65536, 65537] {
            let film = Film {
                width,
                height: 2,
                pixels: (0..width * 2)
                    .map(|i| Pixel {
                        color: Vec3(i as f32, -0.5, 3.25),
                        alpha: (i % 5) as f32 * 0.25,
                        ..Default::default()
                    })
                    .collect(),
            };
            let mut bytes = vec![];
            film.exr(&mut bytes, Pass::Combined).unwrap();
            let decoded = crate::Image::decode(&bytes, true).unwrap();
            assert_eq!(decoded.pixels.len(), film.pixels.len());
            for (&pixel, src) in decoded.pixels.iter().zip(&film.pixels) {
                assert_eq!(pixel, (src.color, src.alpha));
            }
        }
    }

    #[test]
    fn png_checksums_and_strip_boundaries() {
        assert_eq!(crc(b"123456789"), 0xcbf43926);
        let film = Film {
            width: 321,
            height: 241,
            pixels: (0..321 * 241)
                .map(|i| Pixel {
                    color: Vec3((i % 256) as f32 / 255., (i / 321) as f32 / 255., 1.),
                    alpha: 1.,
                    ..Default::default()
                })
                .collect(),
        };
        for budget in [1, 67500, 512 * 1024] {
            let mut data = Vec::new();
            film.png(&mut data, Pass::Combined, View::Linear, 1., budget)
                .unwrap();
            let img = crate::Image::decode(&data, true).unwrap();
            for ((c, a), p) in img.pixels.iter().zip(&film.pixels) {
                assert!((*c - p.color).length() < 1e-6);
                assert_eq!(*a, 1.);
            }
        }
    }
}
