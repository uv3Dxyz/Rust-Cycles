mod dna;
mod mesh;
mod nodes;
use crate::*;
use dna::{Document, Record};
use std::path::Path;
use std::{
    collections::{HashMap, HashSet},
    f32::consts::PI,
    sync::Arc,
};
type Res<T> = Result<T, String>;
const MAX_BYTES: usize = 2_000_000_000;
fn unpack(bytes: Vec<u8>) -> Res<Vec<u8>> {
    if bytes.starts_with(b"BLENDER") {
        return Ok(bytes);
    }
    #[cfg(feature = "blend-compression")]
    {
        use std::io::Read;
        let mut out = vec![];
        let mut append = |input: &mut dyn Read| -> Res<()> {
            input
                .take((MAX_BYTES + 1 - out.len()) as u64)
                .read_to_end(&mut out)
                .map_err(|e| format!("compressed .blend: {e}"))?;
            if out.len() > MAX_BYTES {
                return Err("decompressed blend exceeds 2 GB".into());
            }
            Ok(())
        };
        if bytes.starts_with(&[31, 139]) {
            append(&mut flate2::read::MultiGzDecoder::new(bytes.as_slice()))?;
        } else {
            let mut input = bytes.as_slice();
            while !input.is_empty() {
                let magic = input
                    .first_chunk::<4>()
                    .copied()
                    .map(u32::from_le_bytes)
                    .ok_or("truncated compressed blend")?;
                if (0x184d2a50..=0x184d2a5f).contains(&magic) {
                    let len = u32::from_le_bytes(
                        *input[4..]
                            .first_chunk::<4>()
                            .ok_or("truncated Zstandard seek table")?,
                    ) as usize;
                    input = input.get(8 + len..).ok_or("invalid Zstandard seek table")?;
                } else if magic == 0xfd2fb528 {
                    let mut frame = ruzstd::decoding::StreamingDecoder::new(&mut input)
                        .map_err(|e| format!("Zstandard frame: {e}"))?;
                    append(&mut frame)?;
                } else {
                    return Err("expected a Blender, gzip or Zstandard file".into());
                }
            }
        }
        Ok(out)
    }
    #[cfg(not(feature = "blend-compression"))]
    Err("expected BLENDER header, compressed files require the blend-compression feature".into())
}
fn read(path: &Path) -> Res<Document> {
    if std::fs::metadata(path).map_err(|e| e.to_string())?.len() > MAX_BYTES as u64 {
        return Err("blend exceeds 2 GB".into());
    }
    Document::parse(unpack(std::fs::read(path).map_err(|e| e.to_string())?)?)
}
#[cfg(test)]
mod tests;

/// Diagnostics from importing the stored scene, before path tracing.
#[derive(Debug)]
pub struct BlendReport {
    pub version: u32,
    pub scene_name: String,
    pub warnings: Vec<String>,
}

fn vector(r: Record, key: &str, default: Vec3) -> Vec3 {
    r.array(key)
        .map(|[x, y, z]| Vec3(x, y, z))
        .unwrap_or(default)
}
fn rgb(r: Record) -> Vec3 {
    Vec3(
        r.float("r").unwrap_or(1.),
        r.float("g").unwrap_or(1.),
        r.float("b").unwrap_or(1.),
    )
}
fn matrix(r: Record, name: &str) -> Option<Transform> {
    let m = r.array::<16>(name)?;
    let col = |i: usize| Vec3(m[i], m[i + 1], m[i + 2]);
    let t = Transform {
        x: col(0),
        y: col(4),
        z: col(8),
        t: col(12),
    };
    t.inverse().ok().map(|_| t)
}
fn rotation(o: Record, delta: bool) -> Transform {
    let mode = o.int("rotmode").unwrap_or(1);
    if mode == 0 {
        let [w, x, y, z] = o
            .array(if delta { "dquat" } else { "quat" })
            .unwrap_or([1., 0., 0., 0.]);
        let v = Vec3(x, y, z);
        if v.length() < 1e-10 {
            return Transform::default();
        }
        return Transform::rotation(v, 2. * v.length().atan2(w));
    }
    if mode < 0 || mode == 255 {
        let axis = vector(o, if delta { "drotAxis" } else { "rotAxis" }, Z);
        if axis == ZERO {
            return Transform::default();
        }
        return Transform::rotation(
            axis,
            o.float(if delta { "drotAngle" } else { "rotAngle" })
                .unwrap_or(0.),
        );
    }
    let e = vector(o, if delta { "drot" } else { "rot" }, ZERO);
    let order = match mode {
        2 => [0, 2, 1],
        3 => [1, 0, 2],
        4 => [1, 2, 0],
        5 => [2, 0, 1],
        6 => [2, 1, 0],
        _ => [0, 1, 2],
    };
    order.into_iter().fold(Transform::default(), |m, i| {
        Transform::rotation([X, Y, Z][i], e[i]) * m
    })
}
fn transform(o: Record, depth: usize) -> Res<Transform> {
    if depth > 64 {
        return Err("cyclic or excessive parent hierarchy".into());
    }
    if let Some(m) = matrix(o, "obmat").or_else(|| matrix(o, "object_to_world")) {
        return Ok(m);
    }
    let pos = vector(o, "loc", ZERO) + vector(o, "dloc", ZERO);
    let scale = vector(o, "size", vector(o, "scale", ONE)) * vector(o, "dscale", ONE);
    let local = Transform::translation(pos)
        * rotation(o, true)
        * rotation(o, false)
        * Transform::scale(scale);
    if let Some(p) = o.link("parent") {
        Ok(transform(p, depth + 1)? * matrix(o, "parentinv").unwrap_or_default() * local)
    } else {
        Ok(local)
    }
}
fn camera(o: Record, s: &Settings) -> Res<Camera> {
    let data = o.link("data").ok_or("missing camera data")?;
    let m = transform(o, 0)?;
    let mut c = Camera::default();
    c.look_at(m.t, m.t - m.z.unit(), m.y.unit())?;
    // Blender cameras look down local -Z. Preserve local +X as screen right
    // when converting to the ray generator's +Z forward frame.
    c.transform.x = -c.transform.x;
    let (w, h) = (s.width as f32, s.height as f32);
    let fit = data.int("sensor_fit").unwrap_or(0);
    let sensor = if fit == 2 { "sensor_y" } else { "sensor_x" };
    let sensor = data.float(sensor).unwrap_or(36.);
    let lens = data.float("lens").unwrap_or(50.);
    if lens <= 0. || sensor <= 0. {
        return Err("invalid camera lens".into());
    }
    let fit = match fit {
        1 => w,
        2 => h,
        _ => w.max(h),
    };
    let scale = w.min(h) / fit;
    c.fov = 2. * (0.5 * sensor * scale / lens).atan();
    c.ortho_scale = data.float("ortho_scale").unwrap_or(6.) * scale;
    c.projection = match data.int("type") {
        Some(1) => Projection::Orthographic,
        Some(2) => Projection::Equirectangular,
        _ => Projection::Perspective,
    };
    c.near = data.float("clipsta").unwrap_or(0.01).max(0.);
    c.far = data.float("clipend").unwrap_or(1000.);
    c.shift_x = data.float("shiftx").unwrap_or(0.) * fit / w;
    c.shift_y = data.float("shifty").unwrap_or(0.) * fit / h;
    if let Some(d) = data.sub("dof")
        && d.int("flag").unwrap_or(0) & 1 != 0
    {
        c.focus_distance = if let Some(f) = d.link("focus_object") {
            (transform(f, 0)?.t - m.t).dot(c.transform.z).abs()
        } else {
            d.float("focus_distance").unwrap_or(10.)
        }
        .max(1e-4);
        c.aperture = lens * 0.0005 / d.float("aperture_fstop").unwrap_or(2.8).max(0.01);
    }
    Ok(c)
}
fn light(b: &mut SceneBuilder, l: Record, m: Transform) -> Res<()> {
    let position = m.t;
    let direction = -m.z.unit();
    let power = rgb(l)
        * l.float("energy_new")
            .or_else(|| l.float("energy"))
            .unwrap_or(10.)
        * l.float("exposure").unwrap_or(0.).exp2();
    let kind = match l.int("type") {
        Some(1) => Light::Sun {
            direction,
            irradiance: power,
            angle: l.float("sun_angle").unwrap_or(0.),
        },
        Some(2) => Light::Spot {
            position,
            direction,
            power,
            angle: l.float("spotsize").unwrap_or(PI / 4.),
            blend: l.float("spotblend").unwrap_or(0.15),
        },
        Some(4) => {
            let width = l.float("area_size").unwrap_or(1.);
            let height = if matches!(l.int("area_shape"), Some(1 | 5)) {
                l.float("area_sizey").unwrap_or(width)
            } else {
                width
            };
            let (x, y) = (m.x * (0.5 * width), -m.y * (0.5 * height));
            let shape = Geometry::quad([-x - y, x - y, x + y, -x + y])?;
            let mat = b.material(Shader::emission(power / (PI * shape.area())));
            b.instance(shape, Transform::translation(position), mat, ZERO)?;
            let obj = b.objects.last_mut().unwrap();
            obj.one_sided = true;
            obj.camera_visible = false;
            return Ok(());
        }
        _ => {
            let radius = l
                .float("radius")
                .or_else(|| l.float("area_size"))
                .unwrap_or(0.);
            if radius > 0. && radius.is_finite() {
                Light::Sphere {
                    position,
                    power,
                    radius,
                }
            } else {
                Light::Point { position, power }
            }
        }
    };
    b.lights.push(kind);
    Ok(())
}
fn collection<'a>(root: Record<'a>) -> Vec<Record<'a>> {
    let mut todo = vec![root];
    let mut seen = HashSet::new();
    let mut objects = vec![];
    while let Some(c) = todo.pop() {
        if !seen.insert(c.address) || c.int("flag").unwrap_or(0) & 8 != 0 {
            continue;
        }
        for item in c.list("gobject") {
            if let Some(o) = item.link("ob")
                && seen.insert(o.address)
            {
                objects.push(o);
            }
        }
        todo.extend(
            c.list("children")
                .into_iter()
                .rev()
                .filter_map(|ch| ch.link("collection")),
        );
    }
    objects
}

// Expand collection duplicators in instance space. A path-local set allows
// the same collection at multiple locations but rejects recursive instances.
fn placements<'a>(objects: &[Record<'a>]) -> Res<Vec<(Record<'a>, Transform, bool)>> {
    fn expand<'a>(
        objects: &[Record<'a>],
        parent: Transform,
        visible: bool,
        stack: &mut HashSet<u64>,
        out: &mut Vec<(Record<'a>, Transform, bool)>,
        budget: &mut usize,
    ) -> Res<()> {
        for &o in objects {
            *budget = budget.checked_sub(1).ok_or("too many Blender instances")?;
            let flags = o.int("restrictflag").unwrap_or(0);
            if flags & 4 != 0 {
                continue;
            }
            let m = parent * transform(o, 0)?;
            let visible = visible && flags & 8 == 0;
            if o.int("transflag").unwrap_or(0) & 256 != 0
                && let Some(c) = o
                    .link("instance_collection")
                    .or_else(|| o.link("dup_group"))
            {
                if stack.len() >= 32 || !stack.insert(c.address) {
                    return Err("recursive or excessively nested collection instance".into());
                }
                let offset = vector(c, "instance_offset", vector(c, "dupli_ofs", ZERO));
                expand(
                    &collection(c),
                    m * Transform::translation(-offset),
                    visible,
                    stack,
                    out,
                    budget,
                )?;
                stack.remove(&c.address);
            }
            if o.ptr("data") != 0 {
                out.push((o, m, visible));
            }
        }
        Ok(())
    }
    let mut out = vec![];
    let mut budget = 1_000_000;
    expand(
        objects,
        Transform::default(),
        true,
        &mut HashSet::new(),
        &mut out,
        &mut budget,
    )?;
    Ok(out)
}

fn properties<'a>(scene: Record<'a>, key: &str) -> Vec<Record<'a>> {
    let Some(id) = scene.sub("id") else {
        return vec![];
    };
    for field in ["system_properties", "properties"] {
        if let Some(root) = id.link(field).and_then(|r| r.sub("data")) {
            for entry in root.list("group") {
                if entry.text("name") == key
                    && let Some(data) = entry.sub("data")
                {
                    return data.list("group");
                }
            }
        }
    }
    vec![]
}
fn settings(scene: Record) -> Settings {
    let mut s = Settings::default();
    if let Some(r) = scene.sub("r") {
        let pct = r.int("size").unwrap_or(100).clamp(1, 10000) as u32;
        let dim = |key, default| {
            r.int(key).map_or(default, |n| {
                ((n.max(1) as u32).saturating_mul(pct) / 100).max(1)
            })
        };
        s.width = dim("xsch", s.width);
        s.height = dim("ysch", s.height);
        s.transparent = r.int("alphamode") == Some(1);
    }
    if let Some(v) = scene.sub("view_settings") {
        s.exposure = v.float("exposure").unwrap_or(0.);
    }
    for p in properties(scene, "cycles") {
        let Some(n) = p.sub("data").and_then(|v| v.int("val")) else {
            continue;
        };
        let n = n.max(0) as u32;
        match p.text("name").as_str() {
            "samples" if n > 0 => s.samples = n,
            "max_bounces" => s.max_bounces = n,
            "transparent_max_bounces" => s.transparent_bounces = n,
            "volume_bounces" => s.volume_bounces = n,
            "seed" => s.seed = n,
            _ => (),
        }
    }
    s
}
fn material<'a>(o: Record<'a>, m: Record<'a>, index: usize) -> Option<Record<'a>> {
    let use_object = o
        .link("matbits")
        .and_then(|r| r.bytes.get(index))
        .is_some_and(|&v| v != 0);
    let r = if use_object { o } else { m };
    if index >= r.int("totcol")?.max(0) as usize {
        return None;
    }
    let pointers = r.link("mat")?.bytes;
    r.doc.resolve(r.doc.pointer_at(pointers, index)?)
}
/// Overrides applied before resolving camera framing and compiling materials.
#[derive(Clone, Copy, Debug, Default)]
pub struct BlendOptions<'a> {
    pub scene: Option<&'a str>,
    pub camera: Option<&'a str>,
    pub width: Option<u32>,
    pub height: Option<u32>,
}
/// Enumerate stored scene names without resolving image files or shaders.
pub fn blend_scenes(path: impl AsRef<Path>) -> Res<Vec<String>> {
    Ok(read(path.as_ref())?
        .records(b"SC")
        .map(Record::name)
        .collect())
}

/// Load a Blender scene directly from disk. No evaluation of drivers,
/// embedded scripts or executable data is performed.
pub fn load_blend(path: impl AsRef<Path>) -> Res<(Scene, Settings, BlendReport)> {
    load_blend_with(path, BlendOptions::default())
}
/// Choose a scene or camera by its exact data-block name.
pub fn load_blend_with(
    path: impl AsRef<Path>,
    options: BlendOptions<'_>,
) -> Res<(Scene, Settings, BlendReport)> {
    let path = path.as_ref();
    let d = read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    import(&d, path.parent().unwrap_or(Path::new(".")), options)
}
fn import(
    d: &Document,
    base: &Path,
    options: BlendOptions<'_>,
) -> Res<(Scene, Settings, BlendReport)> {
    let scene = if let Some(name) = options.scene {
        d.records(b"SC")
            .find(|s| s.name() == name)
            .ok_or_else(|| format!("Blender scene '{name}' not found"))?
    } else {
        d.records(b"GLOB")
            .find_map(|r| r.link("curscene"))
            .or_else(|| d.records(b"SC").next())
            .ok_or("no scene in Blender file")?
    };
    let mut report = BlendReport {
        version: d.version,
        scene_name: scene.name(),
        warnings: vec![],
    };
    let mut b = SceneBuilder::default();
    let mut s = settings(scene);
    s.width = options.width.unwrap_or(s.width);
    s.height = options.height.unwrap_or(s.height);
    if s.width == 0 || s.height == 0 {
        return Err("invalid image dimensions".into());
    }
    if d.records(b"LI").next().is_some() {
        report
            .warnings
            .push("linked .blend libraries are not resolved".into());
    }
    if d.records(b"AC").next().is_some() {
        report
            .warnings
            .push("using saved values without evaluating animation or drivers".into());
    }
    let objects = if let Some(root) = scene.link("master_collection") {
        collection(root)
    } else {
        d.records(b"OB").collect()
    };
    let cameras = || {
        objects
            .iter()
            .copied()
            .filter(|r| r.int("type") == Some(11))
    };
    let cam = if let Some(name) = options.camera {
        Some(
            cameras()
                .find(|o| o.name() == name)
                .ok_or_else(|| format!("camera '{name}' not found in '{}'", report.scene_name))?,
        )
    } else {
        scene.link("camera").or_else(|| cameras().next())
    };
    if let Some(o) = cam {
        b.camera = camera(o, &s)?;
    }
    let mut images = HashMap::new();
    if let Some(world) = scene.link("world") {
        b.world = nodes::compile(world, base, None, &b.camera, &s, scene, &mut images)?.0;
    }
    let mut meshes = HashMap::<(u64, Vec<crate::loader::Subdivision>), mesh::Parts>::new();
    let mut materials = HashMap::new();
    for (instance, (o, m, visible)) in placements(&objects)?.into_iter().enumerate() {
        let Some(data) = o.link("data") else {
            report
                .warnings
                .push(format!("missing data for '{}'", o.name()));
            continue;
        };
        if !o.list("constraints").is_empty() {
            report.warnings.push(format!(
                "using saved transform for constrained object '{}'",
                o.name()
            ));
        }
        if m.inverse().is_err() {
            report.warnings.push(format!("{} has zero scale", o.name()));
            continue;
        }
        match data.kind() {
            "Mesh" => {
                let mut levels = vec![];
                for modifier in o.list("modifiers") {
                    let header = modifier.sub("modifier").unwrap_or(modifier);
                    if header.int("mode").unwrap_or(2) & 2 == 0 {
                        continue;
                    }
                    if modifier.kind() == "SubsurfModifierData" {
                        let count = modifier
                            .int("renderLevels")
                            .or_else(|| modifier.int("render_levels"))
                            .or_else(|| modifier.int("levels"))
                            .unwrap_or(0);
                        if !(0..=12).contains(&count) || levels.len() + count as usize > 12 {
                            return Err(format!("excessive subdivision on {}", o.name()));
                        }
                        let smooth = modifier
                            .int("subdivType")
                            .or_else(|| modifier.int("subdiv_type"))
                            != Some(1);
                        for level in 0..count {
                            levels.push(crate::loader::Subdivision {
                                smooth,
                                corners: modifier.int("boundary_smooth") == Some(1),
                                smooth_uv: modifier.int("uv_smooth").unwrap_or(1) != 0,
                                limit: smooth
                                    && level + 1 == count
                                    && modifier.int("flags").unwrap_or(0) & 64 == 0,
                            });
                        }
                    } else {
                        report.warnings.push(format!(
                            "{} skips modifier '{}' ({})",
                            o.name(),
                            header.text("name"),
                            modifier.kind()
                        ));
                    }
                }
                let parts = match meshes.entry((data.address, levels)) {
                    std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
                    std::collections::hash_map::Entry::Vacant(e) => {
                        let parts = mesh::read(data, &e.key().1)
                            .map_err(|e| format!("mesh '{}': {e}", data.name()))?;
                        e.insert(parts)
                    }
                };
                for (slot, source) in parts.iter() {
                    let id = if let Some(mat) = material(o, data, *slot) {
                        // Only specialize graphs whose connected nodes use this instance.
                        // A shared shader may also appear inside several material slots.
                        let shared = (mat.address, None);
                        if let Some(&id) = materials
                            .get(&shared)
                            .or_else(|| materials.get(&(mat.address, Some(instance))))
                        {
                            id
                        } else {
                            let (shader, dependent) = nodes::compile(
                                mat,
                                base,
                                Some((o, m)),
                                &b.camera,
                                &s,
                                scene,
                                &mut images,
                            )
                            .map_err(|e| format!("material '{}': {e}", mat.name()))?;
                            let id = b.material(shader);
                            materials.insert((mat.address, dependent.then_some(instance)), id);
                            id
                        }
                    } else {
                        0
                    };
                    let geometry = if b.shaders[id].displaced() {
                        crate::loader::displace(source, &b.shaders[id], m, &b.camera, &s)?
                    } else {
                        Arc::clone(source)
                    };
                    b.instance(geometry, m, id, ZERO)?;
                    b.objects.last_mut().unwrap().camera_visible = visible;
                }
            }
            "Lamp" | "Light" => light(&mut b, data, m)?,
            "Camera" | "Armature" | "LightProbe" => (),
            other => report
                .warnings
                .push(format!("skipped {} ({other})", o.name())),
        }
    }
    if cam.is_none() {
        let mut bounds = crate::bvh::Bounds::default();
        for obj in &b.objects {
            let bx = obj.bounds();
            bounds.grow(bx.lo);
            bounds.grow(bx.hi);
        }
        if !b.objects.is_empty() {
            let center = (bounds.lo + bounds.hi) * 0.5;
            b.camera.look_at(
                center + Vec3(0.9, -1.2, 0.7) * (bounds.hi - bounds.lo).length(),
                center,
                Z,
            )?;
            report
                .warnings
                .push("no camera, framing the imported geometry".into());
        }
    }
    if b.objects.is_empty() {
        report
            .warnings
            .push("no renderable surface geometry in the selected scene".into());
    }
    Ok((b.build(), s, report))
}
