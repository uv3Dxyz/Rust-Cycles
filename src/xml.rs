use crate::math::*;
use std::{collections::BTreeMap, str::FromStr};

#[derive(Debug)]
pub(crate) struct Element {
    pub tag: String,
    pub attrs: BTreeMap<String, String>,
    pub children: Vec<Element>,
}

pub(crate) fn numbers<T: FromStr>(input: &str) -> Result<Vec<T>, String> {
    input
        .split(|c: char| c.is_whitespace() || c == ',')
        .filter(|s| !s.is_empty())
        .map(|s| s.parse().map_err(|_| format!("invalid number '{s}'")))
        .collect()
}
pub(crate) fn floats(input: &str) -> Result<Vec<f32>, String> {
    let v = numbers::<f32>(input)?;
    if v.iter().any(|a| !a.is_finite()) {
        return Err("non-finite number".into());
    }
    Ok(v)
}
pub(crate) fn vector(input: &str) -> Result<Vec3, String> {
    match floats(input)?.as_slice() {
        [a] => Ok(Vec3::splat(*a)),
        [a, b, c] => Ok(Vec3(*a, *b, *c)),
        _ => Err(format!("expected a scalar or 3 components in '{input}'")),
    }
}
impl Element {
    pub fn get(&self, key: &str) -> Option<&str> {
        self.attrs.get(key).map(String::as_str)
    }
    pub fn req(&self, key: &str) -> Result<&str, String> {
        self.get(key)
            .ok_or_else(|| format!("<{}> requires '{key}'", self.tag))
    }
    pub fn vec(&self, key: &str, d: Vec3) -> Result<Vec3, String> {
        self.get(key).map_or(Ok(d), vector)
    }
    pub fn float(&self, key: &str, d: f32) -> Result<f32, String> {
        match self.get(key) {
            None => Ok(d),
            Some(s) => s
                .parse::<f32>()
                .ok()
                .filter(|n| n.is_finite())
                .ok_or_else(|| format!("invalid {key}='{s}'")),
        }
    }
    pub fn int(&self, key: &str, d: u32) -> Result<u32, String> {
        self.get(key).map_or(Ok(d), |s| {
            s.parse().map_err(|_| format!("invalid {key}='{s}'"))
        })
    }
    pub fn flag(&self, key: &str, d: bool) -> Result<bool, String> {
        match self.get(key) {
            None => Ok(d),
            Some("1" | "true" | "yes") => Ok(true),
            Some("0" | "false" | "no") => Ok(false),
            Some(s) => Err(format!("invalid {key}='{s}'")),
        }
    }
}

// Restricted scene XML. No DTD, external entities or free-form character data.
struct Parser<'a> {
    rest: &'a str,
}
impl<'a> Parser<'a> {
    fn take(&mut self, pattern: &str) -> bool {
        if let Some(t) = self.rest.strip_prefix(pattern) {
            self.rest = t;
            true
        } else {
            false
        }
    }
    fn until(&mut self, pattern: &str) -> Result<&'a str, String> {
        let (a, b) = self
            .rest
            .split_once(pattern)
            .ok_or_else(|| format!("missing '{pattern}'"))?;
        self.rest = b;
        Ok(a)
    }
    fn space(&mut self) -> Result<(), String> {
        loop {
            self.rest = self.rest.trim_start();
            if self.take("<!--") {
                self.until("-->")?;
            } else if self.take("<?") {
                self.until("?>")?;
            } else {
                return Ok(());
            }
        }
    }
    fn name(&mut self) -> Result<String, String> {
        let n = self
            .rest
            .bytes()
            .take_while(|c| c.is_ascii_alphanumeric() || b"_.:-".contains(c))
            .count();
        if n == 0 {
            return Err("expected XML name".into());
        }
        let (a, b) = self.rest.split_at(n);
        self.rest = b;
        Ok(a.to_ascii_lowercase())
    }
    fn element(&mut self, depth: usize) -> Result<Element, String> {
        if depth > 64 {
            return Err("XML nesting limit exceeded".into());
        }
        self.space()?;
        if !self.take("<") {
            return Err("expected opening tag".into());
        }
        let tag = self.name()?;
        let mut e = Element {
            tag,
            attrs: BTreeMap::new(),
            children: vec![],
        };
        loop {
            self.space()?;
            if self.take("/>") {
                return Ok(e);
            }
            if self.take(">") {
                break;
            }
            let key = self.name()?;
            self.space()?;
            if !self.take("=") {
                return Err(format!("expected '=' after {key}"));
            }
            self.space()?;
            let quote = if self.take("\"") {
                "\""
            } else if self.take("'") {
                "'"
            } else {
                return Err("expected quoted attribute".into());
            };
            let raw = self.until(quote)?;
            let s = if raw.contains('&') {
                raw.replace("&quot;", "\"")
                    .replace("&apos;", "'")
                    .replace("&lt;", "<")
                    .replace("&gt;", ">")
                    .replace("&amp;", "&")
            } else {
                raw.to_owned()
            };
            if e.attrs.insert(key.clone(), s).is_some() {
                return Err(format!("duplicate attribute '{key}'"));
            }
        }
        loop {
            self.space()?;
            if self.take("</") {
                if self.name()? != e.tag {
                    return Err(format!("mismatched closing tag for <{}>", e.tag));
                }
                self.space()?;
                if !self.take(">") {
                    return Err("expected '>'".into());
                }
                return Ok(e);
            }
            e.children.push(self.element(depth + 1)?);
        }
    }
}
pub(crate) fn parse(text: &str) -> Result<Element, String> {
    let mut parser = Parser {
        rest: text.trim_start_matches('\u{feff}'),
    };
    let root = parser.element(0).map_err(|err| {
        format!(
            "line {}: {err}",
            1 + text[..text.len() - parser.rest.len()].matches('\n').count()
        )
    })?;
    parser.space()?;
    if root.tag != "cycles" || !parser.rest.is_empty() {
        return Err("expected one <cycles> root".into());
    }
    Ok(root)
}
