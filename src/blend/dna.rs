//! A read-only view over the file's own structure DNA. Old addresses are
//! keys in a block table. No file data is ever cast to a Rust pointer.
use std::collections::{HashMap, HashSet};
type Res<T> = Result<T, String>;

#[derive(Clone, Copy)]
struct Layout {
    big: bool,
    ptr: usize,
}
impl Layout {
    fn number(self, bytes: &[u8]) -> u64 {
        if self.big {
            bytes.iter().fold(0, |n, &b| n << 8 | b as u64)
        } else {
            bytes.iter().rev().fold(0, |n, &b| n << 8 | b as u64)
        }
    }
}
struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
    layout: Layout,
}
impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Res<&'a [u8]> {
        let end = self.pos.checked_add(n).ok_or("offset overflow")?;
        let data = self
            .bytes
            .get(self.pos..end)
            .ok_or_else(|| format!("truncated blend data at byte {}", self.pos))?;
        self.pos = end;
        Ok(data)
    }
    fn num(&mut self, n: usize) -> Res<u64> {
        Ok(self.layout.number(self.take(n)?))
    }
    fn size(&mut self, n: usize) -> Res<usize> {
        self.num(n)?
            .try_into()
            .map_err(|_| "blend size overflow".into())
    }
    fn tag(&mut self, t: &[u8]) -> Res<()> {
        self.pos = self.pos.next_multiple_of(4);
        if self.take(t.len())? != t {
            return Err(format!(
                "invalid SDNA section, expected {}",
                String::from_utf8_lossy(t)
            ));
        }
        Ok(())
    }
    fn names(&mut self) -> Res<Vec<String>> {
        let count = self.size(4)?;
        if count > 1_000_000 {
            return Err("excessive SDNA name count".into());
        }
        (0..count)
            .map(|_| {
                let n = self.bytes[self.pos..]
                    .iter()
                    .position(|&b| b == 0)
                    .ok_or("unterminated SDNA string")?;
                Ok(String::from_utf8_lossy(&self.take(n + 1)?[..n]).into_owned())
            })
            .collect()
    }
}
struct Field {
    offset: usize,
    size: usize,
    ty: usize,
    pointer: bool,
}
struct Type {
    name: String,
    size: usize,
    fields: HashMap<String, Field>,
}
struct Schema {
    types: Vec<Type>,
    structs: Vec<usize>,
}
impl Schema {
    fn parse(bytes: &[u8], layout: Layout) -> Res<Self> {
        let mut c = Cursor {
            bytes,
            pos: 0,
            layout,
        };
        c.tag(b"SDNANAME")?;
        let names = c.names()?;
        c.tag(b"TYPE")?;
        let mut types: Vec<_> = c
            .names()?
            .into_iter()
            .map(|name| Type {
                name,
                size: 0,
                fields: HashMap::new(),
            })
            .collect();
        c.tag(b"TLEN")?;
        for ty in &mut types {
            ty.size = c.size(2)?;
        }
        c.tag(b"STRC")?;
        let count = c.size(4)?;
        if count > types.len() {
            return Err("invalid SDNA structure count".into());
        }
        let mut structs = vec![];
        for _ in 0..count {
            let id = c.size(2)?;
            let stride = types.get(id).ok_or("unknown SDNA type")?.size;
            let mut offset = 0usize;
            for _ in 0..c.size(2)? {
                let ty = c.size(2)?;
                let width = types.get(ty).ok_or("unknown SDNA field type")?.size;
                let name = names.get(c.size(2)?).ok_or("bad SDNA field name")?;
                let pointer = name.starts_with('*') || name.starts_with("(*");
                let mut size = if pointer { layout.ptr } else { width };
                for dim in name.split('[').skip(1) {
                    let count = dim
                        .split(']')
                        .next()
                        .unwrap_or("")
                        .parse::<usize>()
                        .map_err(|_| "bad SDNA dimension")?;
                    size = size.checked_mul(count).ok_or("SDNA size overflow")?;
                }
                let key = name
                    .trim_start_matches(['(', '*'])
                    .split(['[', '(', ')'])
                    .next()
                    .unwrap_or("");
                types[id].fields.insert(
                    key.to_owned(),
                    Field {
                        offset,
                        size,
                        ty,
                        pointer,
                    },
                );
                offset = offset.checked_add(size).ok_or("SDNA field overflow")?;
                if offset > stride {
                    return Err(format!("invalid SDNA layout for {}", types[id].name));
                }
            }
            structs.push(id);
        }
        Ok(Self { types, structs })
    }
}
struct Block {
    offset: usize,
    len: usize,
    addr: u64,
    sdna: usize,
    count: usize,
    code: [u8; 4],
    owner: usize,
}
pub(super) struct Document {
    pub version: u32,
    bytes: Vec<u8>,
    layout: Layout,
    schema: Schema,
    blocks: Vec<Block>,
    lookup: HashMap<u64, usize>,
    direct: HashMap<(usize, u64), usize>,
}
#[derive(Clone, Copy)]
pub(super) struct Record<'a> {
    pub doc: &'a Document,
    pub address: u64,
    pub bytes: &'a [u8],
    ty: usize,
    count: usize,
    owner: usize,
}
fn digits(b: &[u8]) -> Res<u32> {
    std::str::from_utf8(b)
        .ok()
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| "invalid .blend version".into())
}

impl Document {
    pub fn parse(bytes: Vec<u8>) -> Res<Self> {
        if !bytes.starts_with(b"BLENDER") || bytes.len() < 12 {
            return Err("missing Blender header".into());
        }
        let large = bytes[7].is_ascii_digit();
        let (pos, ptr, order, version) = if large {
            if bytes.len() < 17 || &bytes[7..12] != b"17-01" {
                return Err("unsupported extended Blender header".into());
            }
            (17, 8, bytes[12], digits(&bytes[13..17])?)
        } else {
            let ptr = match bytes[7] {
                b'-' => 8,
                b'_' => 4,
                _ => return Err("invalid blend pointer width".into()),
            };
            (12, ptr, bytes[8], digits(&bytes[9..12])?)
        };
        let big = match order {
            b'v' => false,
            b'V' => true,
            _ => return Err(format!("unsupported blend byte order {order}")),
        };
        let layout = Layout { big, ptr };
        let mut c = Cursor {
            bytes: &bytes,
            pos,
            layout,
        };
        let mut schema = None;
        let mut blocks = vec![];
        let mut lookup = HashMap::new();
        let mut direct = HashMap::new();
        let mut owner = 0;
        loop {
            let code: [u8; 4] = c.take(4)?.try_into().unwrap();
            let first = c.size(4)?;
            let addr = c.num(ptr)?;
            let (len, sdna, count) = if large {
                (c.size(8)?, first, c.size(8)?)
            } else {
                (first, c.size(4)?, c.size(4)?)
            };
            if code == *b"ENDB" {
                if len != 0 {
                    return Err("invalid blend end block".into());
                }
                break;
            }
            let offset = c.pos;
            let payload = c.take(len)?;
            if code == *b"DNA1" {
                if schema.is_some() {
                    return Err("duplicate DNA1 schema".into());
                }
                schema = Some(Schema::parse(payload, layout)?);
            }
            // Temporary DATA addresses may be reused while serializing the
            // next ID. ID references are global, direct data is owner-local.
            if code != *b"DATA" {
                owner = blocks.len();
                if addr != 0 {
                    lookup.insert(addr, owner);
                }
            } else if addr != 0 {
                direct.insert((owner, addr), blocks.len());
            }
            if blocks.len() >= 4_000_000 {
                return Err("too many blend blocks".into());
            }
            blocks.push(Block {
                offset,
                len,
                addr,
                sdna,
                count,
                code,
                owner,
            });
        }
        let schema = schema.ok_or("no embedded DNA1 schema")?;
        Ok(Self {
            bytes,
            layout,
            schema,
            blocks,
            lookup,
            version,
            direct,
        })
    }
    fn record(&self, b: &Block) -> Option<Record<'_>> {
        let ty = *self.schema.structs.get(b.sdna)?;
        Some(Record {
            doc: self,
            address: b.addr,
            bytes: self.bytes.get(b.offset..b.offset + b.len)?,
            ty,
            count: b.count,
            owner: b.owner,
        })
    }
    pub fn records(&self, code: &[u8]) -> impl Iterator<Item = Record<'_>> {
        self.blocks
            .iter()
            .filter(move |b| b.code.starts_with(code))
            .filter_map(|b| self.record(b))
    }
    pub fn resolve(&self, address: u64) -> Option<Record<'_>> {
        self.record(&self.blocks[*self.lookup.get(&address)?])
    }
    pub fn pointer_at(&self, data: &[u8], index: usize) -> Option<u64> {
        let width = self.layout.ptr;
        let start = index.checked_mul(width)?;
        Some(
            self.layout
                .number(data.get(start..start.checked_add(width)?)?),
        )
    }
    pub fn int_at(&self, data: &[u8], i: usize) -> Option<i32> {
        let j = i.checked_mul(4)?;
        Some(self.layout.number(data.get(j..j.checked_add(4)?)?) as i32)
    }
    pub fn float_at(&self, data: &[u8], i: usize) -> Option<f32> {
        let f = f32::from_bits(self.int_at(data, i)? as u32);
        f.is_finite().then_some(f)
    }
}
impl<'a> Record<'a> {
    fn ty(self) -> &'a Type {
        &self.doc.schema.types[self.ty]
    }
    pub fn kind(self) -> &'a str {
        &self.ty().name
    }
    pub fn len(self) -> usize {
        self.count.min(self.bytes.len() / self.ty().size.max(1))
    }
    pub fn at(self, i: usize) -> Option<Self> {
        if i >= self.len() {
            return None;
        }
        let size = self.ty().size;
        Some(Self {
            bytes: self.bytes.get(i * size..(i + 1) * size)?,
            count: 1,
            ..self
        })
    }
    fn field(self, name: &str) -> Option<&'a Field> {
        self.ty().fields.get(name)
    }
    pub fn raw(self, name: &str) -> Option<&'a [u8]> {
        let f = self.field(name)?;
        self.bytes.get(f.offset..f.offset + f.size)
    }
    pub fn sub(self, name: &str) -> Option<Self> {
        let f = self.field(name)?;
        if f.pointer {
            return None;
        }
        Some(Self {
            ty: f.ty,
            bytes: self.raw(name)?,
            count: f.size / self.doc.schema.types[f.ty].size.max(1),
            ..self
        })
    }
    pub fn ptr(self, name: &str) -> u64 {
        let Some(f) = self.field(name) else {
            return 0;
        };
        if !f.pointer || f.size != self.doc.layout.ptr {
            return 0;
        }
        self.raw(name).map_or(0, |b| self.doc.layout.number(b))
    }
    pub fn link(self, name: &str) -> Option<Self> {
        let addr = self.ptr(name);
        if let Some(&i) = self.doc.direct.get(&(self.owner, addr)) {
            self.doc.record(&self.doc.blocks[i])
        } else {
            self.doc.resolve(addr)
        }
    }
    pub fn text(self, name: &str) -> String {
        let bytes = if self.field(name).is_some_and(|f| f.pointer) {
            self.link(name).map(|v| v.bytes)
        } else {
            self.raw(name)
        };
        let bytes = bytes
            .unwrap_or_default()
            .split(|&b| b == 0)
            .next()
            .unwrap_or_default();
        String::from_utf8_lossy(bytes).into_owned()
    }
    pub fn name(self) -> String {
        let name = self.sub("id").unwrap_or(self).text("name");
        name.get(2..).unwrap_or(&name).to_owned()
    }
    pub fn int(self, name: &str) -> Option<i32> {
        let b = self.raw(name)?;
        if b.len() > 8 {
            return None;
        }
        let n = self.doc.layout.number(b);
        match b.len() {
            1 => Some(n as i32),
            2 => Some(n as i16 as i32),
            4 | 8 => Some(n as i32),
            _ => None,
        }
    }
    pub fn float(self, name: &str) -> Option<f32> {
        self.doc.float_at(self.raw(name)?, 0)
    }
    pub fn array<const N: usize>(self, name: &str) -> Option<[f32; N]> {
        let bytes = self.raw(name)?;
        let mut out = [0.; N];
        for (i, v) in out.iter_mut().enumerate() {
            *v = self.doc.float_at(bytes, i)?;
        }
        Some(out)
    }
    pub fn list(self, name: &str) -> Vec<Self> {
        let mut next = self.sub(name).and_then(|b| b.link("first"));
        let mut seen = HashSet::new();
        let mut items = vec![];
        while let Some(item) = next {
            if !seen.insert(item.address) {
                break;
            }
            items.push(item);
            next = item
                .link("next")
                .or_else(|| item.sub("modifier").and_then(|r| r.link("next")))
                .or_else(|| item.sub("link").and_then(|r| r.link("next")));
        }
        items
    }
}
