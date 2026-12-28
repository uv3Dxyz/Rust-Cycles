use super::*;

use crate::output::{adler, crc};

struct Bits<'a> {
    data: &'a [u8],
    pos: usize,
}
impl Bits<'_> {
    #[inline]
    fn read(&mut self, n: usize) -> Result<usize, String> {
        debug_assert!(n <= 16);
        let shift = self.pos % 8;
        let bytes = &self.data[self.pos / 8..];
        if bytes.len() < (shift + n).div_ceil(8) {
            return Err("truncated DEFLATE block".into());
        }
        let word = match bytes {
            [a, b, c, ..] => u32::from_le_bytes([*a, *b, *c, 0]),
            [a, b] => u32::from_le_bytes([*a, *b, 0, 0]),
            [a] => u32::from(*a),
            [] => 0,
        };
        self.pos += n;
        Ok((word as usize >> shift) & ((1 << n) - 1))
    }
}
const FAST_BITS: usize = 9;
struct Codes {
    // Low four bits hold the length. Zero falls back to the full tree.
    prefix: [u16; 1 << FAST_BITS],
    count: [usize; 16],
    symbols: Vec<usize>,
}
impl Codes {
    fn new(lengths: &[usize]) -> Result<Self, String> {
        let mut count = [0; 16];
        let mut symbols = vec![];
        let mut left = 1;
        for (size, n) in count.iter_mut().enumerate().skip(1) {
            for (i, &l) in lengths.iter().enumerate() {
                if l == size {
                    *n += 1;
                    symbols.push(i);
                }
            }
            left *= 2;
            if *n > left {
                return Err("invalid Huffman tree".into());
            }
            left -= *n;
        }
        let mut prefix = [0; 1 << FAST_BITS];
        let (mut code, mut offset) = (0usize, 0);
        for (len, &n) in count.iter().enumerate().take(FAST_BITS + 1).skip(1) {
            for &symbol in &symbols[offset..offset + n] {
                let slot = code.reverse_bits() >> (usize::BITS as usize - len);
                for entry in prefix[slot..].iter_mut().step_by(1 << len) {
                    *entry = ((symbol << 4) | len) as u16;
                }
                code += 1;
            }
            code <<= 1;
            offset += n;
        }
        Ok(Self {
            prefix,
            count,
            symbols,
        })
    }
    #[inline]
    fn decode(&self, b: &mut Bits) -> Result<usize, String> {
        if let [lo, hi, ..] = b.data[b.pos / 8..] {
            let bits = u16::from_le_bytes([lo, hi]) as usize >> (b.pos % 8);
            let packed = self.prefix[bits & (self.prefix.len() - 1)] as usize;
            if packed != 0 {
                b.pos += packed & 15;
                return Ok(packed >> 4);
            }
        }
        let (mut index, mut code) = (0, 0);
        for &n in &self.count[1..] {
            code = code * 2 + b.read(1)?;
            if code < n {
                return Ok(self.symbols[index + code]);
            }
            code -= n;
            index += n;
        }
        Err("invalid Huffman symbol".into())
    }
}
fn tables(b: &mut Bits, mode: usize) -> Result<(Codes, Codes), String> {
    if mode == 1 {
        let mut lens = [8; 288];
        lens[144..256].fill(9);
        lens[256..280].fill(7);
        return Ok((Codes::new(&lens)?, Codes::new(&[5; 32])?));
    }
    let lit = 257 + b.read(5)?;
    if lit > 286 {
        return Err("reserved DEFLATE literal count".into());
    }
    let dist = 1 + b.read(5)?;
    let n = 4 + b.read(4)?;
    let mut sizes = [0; 19];
    for i in [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ]
    .into_iter()
    .take(n)
    {
        sizes[i] = b.read(3)?;
    }
    let codes = Codes::new(&sizes)?;
    let mut lens = vec![];
    while lens.len() < lit + dist {
        let (size, n) = match codes.decode(b)? {
            16 => (*lens.last().ok_or("missing previous code")?, 3 + b.read(2)?),
            17 => (0, 3 + b.read(3)?),
            18 => (0, 11 + b.read(7)?),
            v => (v, 1),
        };
        lens.resize(lens.len() + n, size);
    }
    if lens.len() != lit + dist || lens[256] == 0 {
        return Err("invalid code lengths".into());
    }
    Ok((Codes::new(&lens[..lit])?, Codes::new(&lens[lit..])?))
}
fn be(data: &[u8]) -> u32 {
    u32::from_be_bytes(data[..4].try_into().unwrap())
}
pub(super) fn inflate(data: &[u8], expected: usize) -> Result<Vec<u8>, String> {
    if data.len() < 6
        || data[0] & 15 != 8
        || data[0] >> 4 > 7
        || data[1] & 32 != 0
        || !(data[0] as u16 * 256 + data[1] as u16).is_multiple_of(31)
    {
        return Err("unsupported zlib stream".into());
    }
    let mut b = Bits {
        data: &data[2..data.len() - 4],
        pos: 0,
    };
    let mut out = Vec::new();
    loop {
        let last = b.read(1)?;
        match b.read(2)? {
            0 => {
                b.pos = b.pos.next_multiple_of(8);
                let len = b.read(16)?;
                if len ^ b.read(16)? != 65535 || out.len() + len > expected {
                    return Err("bad stored block".into());
                }
                out.extend_from_slice(
                    b.data
                        .get(b.pos / 8..b.pos / 8 + len)
                        .ok_or("truncated stored block")?,
                );
                b.pos += 8 * len;
            }
            3 => return Err("reserved DEFLATE block".into()),
            mode => {
                let (lit, dist) = tables(&mut b, mode)?;
                loop {
                    let v = lit.decode(&mut b)?;
                    if v == 256 {
                        break;
                    }
                    if out.len() >= expected {
                        return Err("excess image data".into());
                    }
                    if v < 256 {
                        out.push(v as u8);
                        continue;
                    }
                    if v > 285 {
                        return Err("invalid length".into());
                    }
                    let length = if v == 285 {
                        258
                    } else if v <= 264 {
                        v - 254
                    } else {
                        let shift = (v - 261) / 4;
                        3 + ((4 + (v - 265) % 4) << shift) + b.read(shift)?
                    };
                    let d = dist.decode(&mut b)?;
                    if d >= 30 {
                        return Err("invalid distance".into());
                    }
                    let distance = if d <= 3 {
                        d + 1
                    } else {
                        let shift = d / 2 - 1;
                        1 + ((2 + d % 2) << shift) + b.read(shift)?
                    };
                    if out.len() < distance || out.len() + length > expected {
                        return Err("invalid back reference".into());
                    }
                    let start = out.len() - distance;
                    if distance == 1 {
                        out.resize(out.len() + length, out[start]);
                    } else {
                        // Overlapping runs repeat the prefix we just wrote.
                        // Each copy doubles the available source length.
                        let mut remaining = length;
                        while remaining > 0 {
                            let n = remaining.min(out.len() - start);
                            out.extend_from_within(start..start + n);
                            remaining -= n;
                        }
                    }
                }
            }
        }
        if last == 1 {
            break;
        }
    }
    if b.pos.div_ceil(8) != b.data.len()
        || out.len() != expected
        || adler(&out) != be(&data[data.len() - 4..])
    {
        return Err("corrupt zlib data".into());
    }
    Ok(out)
}

fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let (a1, b1, c1) = (a as i32, b as i32, c as i32);
    let p = a1 + b1 - c1;
    let da = (p - a1).abs();
    let db = (p - b1).abs();
    let dc = (p - c1).abs();
    if da <= db && da <= dc {
        a
    } else if db <= dc {
        b
    } else {
        c
    }
}

pub(super) fn decode(bytes: &[u8]) -> Result<Image, String> {
    let mut input = &bytes[8..];
    let (mut width, mut height, mut channels, mut kind) = (0, 0, 0, 0);
    let (mut started, mut ended) = (false, false);
    let mut data = vec![];
    let (mut palette, mut transparency) = (&[][..], &[][..]);
    loop {
        if input.len() < 12 {
            return Err("truncated PNG".into());
        }
        let n = be(input) as usize;
        if n > input.len() - 12 || crc(&input[4..8 + n]) != be(&input[8 + n..]) {
            return Err("bad PNG chunk".into());
        }
        let part = &input[8..8 + n];
        let tag = &input[4..8];
        if channels == 0 && tag != b"IHDR" {
            return Err("missing PNG header".into());
        }
        if started && tag != b"IDAT" {
            ended = true;
        }
        match tag {
            b"IHDR" => {
                if channels != 0 || n != 13 || part[8] != 8 || part[10..] != [0, 0, 0] {
                    return Err("expected non-interlaced 8-bit PNG".into());
                }
                width = be(part) as usize;
                height = be(&part[4..]) as usize;
                kind = part[9];
                channels = match kind {
                    0 | 3 => 1,
                    2 => 3,
                    4 => 2,
                    6 => 4,
                    _ => return Err("bad PNG color type".into()),
                };
            }
            b"PLTE" => {
                if started
                    || !palette.is_empty()
                    || !transparency.is_empty()
                    || matches!(kind, 0 | 4)
                    || !(3..=768).contains(&n)
                    || !n.is_multiple_of(3)
                {
                    return Err("invalid PNG palette".into());
                }
                palette = part;
            }
            b"tRNS" => {
                let valid = match kind {
                    0 => n == 2 && part[0] == 0,
                    2 => n == 6 && part.iter().step_by(2).all(|&b| b == 0),
                    3 => n > 0 && n <= palette.len() / 3,
                    _ => false,
                };
                if started || !valid || !transparency.is_empty() {
                    return Err("invalid PNG transparency".into());
                }
                transparency = part;
            }
            b"IDAT" => {
                if ended || (kind == 3 && palette.is_empty()) {
                    return Err("invalid PNG data order".into());
                }
                started = true;
                data.extend_from_slice(part);
            }
            b"IEND" if started && n == 0 => break,
            _ if tag[0] & 32 == 0 => return Err("invalid or unsupported critical PNG chunk".into()),
            _ => (),
        }
        input = &input[n + 12..];
    }
    let len = check_size(width, height)?;
    let stride = width * channels + 1;
    let mut raw = inflate(&data, stride * height)?;
    let mut pixels = Vec::with_capacity(len);
    for y in 0..height {
        let start = y * stride + 1;
        if raw[start - 1] != 0 {
            for i in start..start + stride - 1 {
                let a = if i >= start + channels {
                    raw[i - channels]
                } else {
                    0
                };
                let b = if y > 0 { raw[i - stride] } else { 0 };
                let c = if y > 0 && i >= start + channels {
                    raw[i - stride - channels]
                } else {
                    0
                };
                let v = match raw[start - 1] {
                    1 => a,
                    2 => b,
                    3 => ((a as u16 + b as u16) / 2) as u8,
                    4 => paeth(a, b, c),
                    _ => return Err("unknown PNG filter".into()),
                };
                raw[i] = raw[i].wrapping_add(v);
            }
        }
        for p in raw[start..start + stride - 1].chunks_exact(channels) {
            let rgb = |v: &[u8]| Vec3(v[0] as f32, v[1] as f32, v[2] as f32);
            let (color, a) = match kind {
                0 => (
                    ONE * p[0] as f32,
                    if transparency == [0, p[0]] { 0 } else { 255 },
                ),
                2 => (
                    rgb(p),
                    if transparency == [0, p[0], 0, p[1], 0, p[2]] {
                        0
                    } else {
                        255
                    },
                ),
                4 => (ONE * p[0] as f32, p[1]),
                3 => {
                    let i = p[0] as usize;
                    (
                        rgb(palette.get(i * 3..i * 3 + 3).ok_or("bad palette index")?),
                        transparency.get(i).copied().unwrap_or(255),
                    )
                }
                _ => (rgb(p), p.get(3).copied().unwrap_or(255)),
            };
            pixels.push((color / 255., a as f32 / 255.));
        }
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
    fn huffman_prefix_and_long_codes_at_any_bit_offset() {
        let lengths = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 15];
        let codes = Codes::new(&lengths).unwrap();
        for (symbol, &len) in lengths.iter().enumerate() {
            for start in 0..8 {
                // This tree assigns successive runs of ones followed by a
                // zero, with the last leaf made entirely of ones.
                let bytes = (((1u32 << symbol) - 1) << start).to_le_bytes();
                let mut bits = Bits {
                    data: &bytes,
                    pos: start,
                };
                assert_eq!(codes.decode(&mut bits).unwrap(), symbol);
                assert_eq!(bits.pos, start + len);
                let short = &bytes[..(start + len - 1) / 8];
                assert!(
                    codes
                        .decode(&mut Bits {
                            data: short,
                            pos: start
                        })
                        .is_err()
                );
            }
        }
    }

    #[cfg(feature = "blend-compression")]
    #[test]
    fn overlapping_back_references_and_dynamic_trees() {
        use std::io::Write;
        let mut data = vec![47; 32000];
        data.extend((0..70000).map(|i| (i % 37) as u8));
        data.extend((0..50000u32).map(|i| (i.wrapping_mul(2654435761) >> 24) as u8));
        let mut encoder =
            flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
        encoder.write_all(&data).unwrap();
        let compressed = encoder.finish().unwrap();
        assert_eq!(inflate(&compressed, data.len()).unwrap(), data);
        assert!(inflate(&compressed, data.len() - 1).is_err());
    }

    #[test]
    fn zlib_fixed_and_dynamic_codes() {
        let hello = [
            0x78, 0x9c, 0xcb, 0x48, 0xcd, 0xc9, 0xc9, 0x07, 0x00, 0x06, 0x2c, 0x02, 0x15,
        ];
        assert_eq!(inflate(&hello, 5).unwrap(), b"hello");
        assert!(inflate(&hello, 4).is_err());
        // Dynamic table with one-bit codes for 'A' and end-of-block.
        let mut data = vec![0x78, 0x01];
        let mut pos = 0;
        let mut emit = |v: usize, n: usize| {
            for i in 0..n {
                if pos % 8 == 0 {
                    data.push(0);
                }
                let bit = ((v >> i) & 1) as u8;
                *data.last_mut().unwrap() |= bit << (pos % 8);
                pos += 1;
            }
        };
        emit(5, 3);
        emit(0, 5);
        emit(0, 5);
        emit(14, 4);
        for i in 0..18 {
            emit(usize::from(i == 3 || i == 17), 3);
        }
        for i in 0..258 {
            emit(usize::from(matches!(i, 65 | 256 | 257)), 1);
        }
        emit(0, 4);
        emit(1, 1);
        data.extend(adler(b"AAAA").to_be_bytes());
        assert_eq!(inflate(&data, 4).unwrap(), b"AAAA");
    }

    fn keyed(kind: u8, key: &[u8], samples: &[u8]) -> Vec<u8> {
        let mut bytes = b"\x89PNG\r\n\x1a\n".to_vec();
        let mut push = |tag: &[u8; 4], data: &[u8]| {
            bytes.extend((data.len() as u32).to_be_bytes());
            let start = bytes.len();
            bytes.extend(tag);
            bytes.extend(data);
            bytes.extend(crc(&bytes[start..]).to_be_bytes());
        };
        push(b"IHDR", &[0, 0, 0, 2, 0, 0, 0, 1, 8, kind, 0, 0, 0]);
        push(b"tRNS", key);
        let len = samples.len() as u8;
        let mut z = vec![0x78, 1, 1, len, 0, !len, 255];
        z.extend(samples);
        z.extend(adler(samples).to_be_bytes());
        push(b"IDAT", &z);
        push(b"IEND", &[]);
        bytes
    }
    #[test]
    fn png_color_keys_use_exact_samples() {
        for bytes in [
            keyed(0, &[0, 42], &[0, 42, 41]),
            keyed(2, &[0, 1, 0, 2, 0, 3], &[0, 1, 2, 3, 1, 2, 4]),
        ] {
            let image = decode(&bytes).unwrap();
            assert_eq!(image.pixels[0].1, 0.);
            assert_eq!(image.pixels[1].1, 1.);
        }
        assert!(decode(&keyed(0, &[42], &[0, 42, 41])).is_err());
    }
}
