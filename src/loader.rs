use crate::{
    xml::{self, Element, floats},
    *,
};
use std::{collections::HashMap, f32::consts::PI, path::Path, sync::Arc};
mod curves;
mod displacement;
mod mesh;
pub(crate) use mesh::{Subdivision, refine};

#[derive(Clone, Default)]
struct State {
    transform: Transform,
    material: usize,
    smooth: bool,
    motion: Vec3,
    name: Option<String>,
    hidden: bool,
    caster: bool,
    receiver: bool,
    dicing: Option<(f32, u32)>,
}
#[derive(Default)]
struct Loader {
    builder: SceneBuilder,
    settings: Settings,
    materials: HashMap<String, usize>,
    geometry: HashMap<String, (Arc<Geometry>, usize)>,
    object_states: HashMap<String, State>,
}
fn transform(e: &Element) -> Result<Transform, String> {
    let mut m = Transform::default();
    if let Some(s) = e.get("matrix") {
        let v = floats(s)?;
        if v.len() != 16 || v[3] != 0. || v[7] != 0. || v[11] != 0. || v[15] != 1. {
            return Err("expected a column-major affine 4x4 matrix".into());
        }
        let col = |i: usize| Vec3(v[i], v[i + 1], v[i + 2]);
        m = Transform {
            x: col(0),
            y: col(4),
            z: col(8),
            t: col(12),
        };
    }
    m = m * Transform::translation(e.vec("translate", ZERO)?);
    if let Some(s) = e.get("rotate") {
        let r = floats(s)?;
        let [a, x, y, z] = r[..] else {
            return Err("rotate needs degrees and axis".into());
        };
        let axis = Vec3(x, y, z);
        if axis == ZERO {
            return Err("zero rotation axis".into());
        }
        m = m * Transform::rotation(axis, a.to_radians());
    }
    m = m * Transform::scale(e.vec("scale", ONE)?);
    m.inverse()?;
    Ok(m)
}
impl Loader {
    fn camera(&mut self, e: &Element, state: &State) -> Result<(), String> {
        let c = &mut self.builder.camera;
        let s = &mut self.settings;
        s.width = e.int("width", e.int("full_width", s.width)?)?;
        s.height = e.int("height", e.int("full_height", s.height)?)?;
        c.transform = state.transform;
        c.motion = e.vec("motion", state.motion)?;
        if e.get("target").is_some() {
            c.look_at(
                state.transform.point(e.vec("position", ZERO)?),
                state.transform.point(e.vec("target", ZERO)?),
                state.transform.vector(e.vec("up", Y)?),
            )?;
        } else if e.get("position").is_some() {
            c.transform.t = state.transform.point(e.vec("position", ZERO)?);
        }
        if let Some(kind) = e.get("type") {
            c.projection = match kind {
                "perspective" => Projection::Perspective,
                "orthographic" => Projection::Orthographic,
                "panorama" | "equirectangular" => {
                    match e.get("panorama_type").unwrap_or("equirectangular") {
                        "equirectangular" => Projection::Equirectangular,
                        "fisheye_equidistant" => Projection::Fisheye,
                        p => return Err(format!("unsupported panorama '{p}'")),
                    }
                }
                "fisheye" => Projection::Fisheye,
                _ => return Err(format!("unsupported camera '{kind}'")),
            };
        }
        c.fov = e.float("fov", c.fov)?;
        if e.get("fov_degrees").is_some() {
            c.fov = e.float("fov_degrees", 45.)?.to_radians();
        }
        c.ortho_scale = e.float("ortho_scale", c.ortho_scale)?;
        c.aperture = e.float("aperturesize", e.float("aperture", c.aperture)?)?;
        c.focus_distance = e.float(
            "focaldistance",
            e.float("focus_distance", c.focus_distance)?,
        )?;
        c.near = e.float("nearclip", c.near)?;
        c.far = e.float("farclip", c.far)?;
        c.shift_x = e.float("shift_x", c.shift_x)?;
        c.shift_y = e.float("shift_y", c.shift_y)?;
        c.validate()
    }
    fn integrator(&mut self, e: &Element) -> Result<(), String> {
        let s = &mut self.settings;
        self.builder.caustic_photons = e.int("caustic_photons", self.builder.caustic_photons)?;
        self.builder.caustic_radius = e.float("caustic_radius", self.builder.caustic_radius)?;
        if self.builder.caustic_photons > 10_000_000 || self.builder.caustic_radius < 1e-6 {
            return Err("invalid caustic sample count or radius".into());
        }
        s.samples = e.int("samples", s.samples)?;
        s.seed = e.int("seed", s.seed)?;
        s.max_bounces = e.int("max_bounce", e.int("max_bounces", s.max_bounces)?)?;
        s.rr_start = e.int("min_bounce", s.rr_start)?;
        s.volume_step = e.float("volume_step_size", s.volume_step)?;
        s.volume_bounces = e.int("max_volume_bounce", s.volume_bounces)?;
        s.transparent_bounces = e.int("transparent_max_bounce", s.transparent_bounces)?;
        s.clamp_direct = e.float("sample_clamp_direct", s.clamp_direct)?;
        s.clamp_indirect = e.float("sample_clamp_indirect", s.clamp_indirect)?;
        s.adaptive_min_samples = e.int("adaptive_min_samples", s.adaptive_min_samples)?;
        s.adaptive_threshold = if e.flag(
            "use_adaptive_sampling",
            e.get("adaptive_threshold").is_some(),
        )? {
            e.float("adaptive_threshold", 0.01)?
        } else {
            0.
        };
        Ok(())
    }
    fn light(&mut self, e: &Element, state: &State) -> Result<(), String> {
        let mut m = state.transform;
        if let Some(tfm) = e.get("tfm") {
            let a = floats(tfm)?;
            if a.len() != 12 {
                return Err("light tfm requires 3 rows of 4 numbers".into());
            }
            let col = |i: usize| Vec3(a[i], a[i + 4], a[i + 8]);
            m = m * Transform {
                x: col(0),
                y: col(1),
                z: col(2),
                t: col(3),
            };
        }
        let position = m.point(e.vec("position", e.vec("co", ZERO)?)?);
        let direction = m.vector(e.vec("direction", e.vec("dir", -Z)?)?).unit();
        let mut power = e.vec("strength", ONE)? * e.vec("color", ONE)?;
        if state.material != 0 {
            let shader = &self.builder.shaders[state.material];
            if shader.emissive() {
                power *= shader.background(direction, 0);
            }
        }
        let size = e.float("size", 1.)?;
        let kind = e
            .get("light_type")
            .or(e.get("type"))
            .ok_or("missing light_type")?;
        if direction == ZERO {
            return Err("light direction must be nonzero".into());
        }
        let light = match kind {
            "background" => return Ok(()),
            "sun" | "distant" => Light::Sun {
                direction,
                irradiance: power,
                angle: e.float("angle", 0.)?,
            },
            "point" => {
                if e.flag("use_caustics", false)? && self.builder.caustic_photons == 0 {
                    self.builder.caustic_photons = 1_000_000;
                }
                Light::Point { position, power }
            }
            "spot" => Light::Spot {
                position,
                direction,
                power,
                angle: e.float("spot_angle", PI / 4.)?,
                blend: e.float("spot_smooth", 0.15)?,
            },
            "area" => {
                let x = if let Some(axis) = e.get("axisu") {
                    m.vector(xml::vector(axis)?).unit()
                } else if e.get("direction").or(e.get("dir")).is_some() {
                    direction.tangent()
                } else {
                    m.x.unit()
                };
                let y = direction.cross(x).unit();
                let a = x * (size * e.float("sizeu", 1.)? * m.x.length() * 0.5);
                let b = y * (size * e.float("sizev", 1.)? * m.y.length() * 0.5);
                let geometry = Geometry::quad([-a - b, a - b, a + b, -a + b])?;
                let radiance = if e.flag("normalize", true)? {
                    power / (PI * geometry.area())
                } else {
                    power
                };
                let id = self.builder.material(Shader::emission(radiance));
                self.builder.instance(
                    geometry,
                    Transform::translation(position),
                    id,
                    state.motion,
                )?;
                let obj = self.builder.objects.last_mut().unwrap();
                obj.camera_visible = e.flag("visible", false)?;
                obj.one_sided = true;
                return Ok(());
            }
            _ => return Err(format!("unknown light type '{kind}'")),
        };
        self.builder.lights.push(light);
        Ok(())
    }
    fn visit(
        &mut self,
        nodes: &[Element],
        base: &Path,
        state: &State,
        depth: usize,
    ) -> Result<(), String> {
        if depth > 64 {
            return Err("scene nesting limit exceeded, check includes".into());
        }
        for e in nodes {
            let mut s = state.clone();
            if let Some(name) = e.get("shader") {
                s.material = *self
                    .materials
                    .get(name)
                    .ok_or_else(|| format!("unknown shader '{name}'"))?;
            }
            s.motion = e.vec("motion", s.motion)?;
            if e.get("dicing_rate").is_some() || e.get("max_dicing_level").is_some() {
                let (rate, levels) = s.dicing.unwrap_or((8., 7));
                let rate = e.float("dicing_rate", rate)?;
                let levels = e.int("max_dicing_level", levels)?;
                if rate <= 0. || levels > 10 {
                    return Err(
                        "dicing_rate must be positive and max_dicing_level at most 10".into(),
                    );
                }
                s.dicing = Some((rate, levels));
            }
            match e.tag.as_str() {
                "camera" => self.camera(e, &s)?,
                "integrator" => self.integrator(e)?,
                "film" => {
                    let exposure = e.float("exposure", 1.)?;
                    if exposure <= 0. {
                        return Err("film exposure must be positive".into());
                    }
                    self.settings.exposure = exposure.log2();
                    self.settings.transparent = e.flag("transparent", self.settings.transparent)?;
                }
                "background" => {
                    self.settings.transparent = e.flag("transparent", self.settings.transparent)?;
                    self.builder.world = Shader::compile(e, base)?;
                }
                "shader" => {
                    let name = e.req("name")?;
                    let mat = Shader::compile(e, base)
                        .map_err(|err| format!("shader '{name}': {err}"))?;
                    let id = self.builder.material(mat);
                    if self.materials.insert(name.into(), id).is_some() {
                        return Err(format!("duplicate shader '{name}'"));
                    }
                }
                "light" => self.light(e, &s)?,
                "include" => {
                    let path = base.join(e.req("src")?);
                    self.file(&path, &s, depth + 1)?;
                }
                "transform" | "object" | "state" => {
                    if e.tag == "transform" {
                        s.transform = s.transform * transform(e)?;
                    }
                    if let Some(interp) = e.get("interpolation") {
                        s.smooth = match interp {
                            "flat" => false,
                            "smooth" => true,
                            _ => return Err(format!("unknown interpolation '{interp}'")),
                        };
                    }
                    if e.tag == "object" {
                        s.name = e.get("name").map(String::from);
                        s.hidden = !e.flag("camera_visible", true)?;
                        s.caster = e.flag("is_caustics_caster", false)?;
                        s.receiver = e.flag("is_caustics_receiver", false)?;
                        if let Some(name) = &s.name {
                            self.object_states.insert(name.clone(), s.clone());
                        }
                    } else if let Some(name) = e.get("object") {
                        let obj = self
                            .object_states
                            .get(name)
                            .ok_or_else(|| format!("unknown object '{name}'"))?;
                        s.name = obj.name.clone();
                        s.hidden = obj.hidden;
                        s.caster = obj.caster;
                        s.receiver = obj.receiver;
                    }
                    self.visit(&e.children, base, &s, depth + 1)?;
                }
                "mesh" | "obj" | "sphere" | "lathe" | "instance" | "curve" | "hair" => {
                    let geometry = match e.tag.as_str() {
                        "sphere" => {
                            let r = e.float("radius", 1.)?;
                            if r <= 0. {
                                return Err("sphere radius must be positive".into());
                            }
                            s.transform = s.transform
                                * Transform::translation(e.vec("center", ZERO)?)
                                * Transform::scale(ONE * r);
                            Geometry::unit_sphere()
                        }
                        "lathe" => mesh::lathe(e)?,
                        "curve" | "hair" => curves::read(e)?,
                        "instance" => {
                            let name = e.req("ref")?;
                            let (geometry, material) = self
                                .geometry
                                .get(name)
                                .ok_or_else(|| format!("unknown geometry '{name}'"))?;
                            if s.material == 0 {
                                s.material = *material;
                            }
                            geometry.clone()
                        }
                        _ => mesh::read(e, base, s.smooth)?,
                    };
                    let shader = &self.builder.shaders[s.material];
                    let geometry = if shader.displaced() && e.tag != "instance" {
                        displacement::dice(
                            &geometry,
                            shader,
                            &s,
                            &self.builder.camera,
                            &self.settings,
                        )?
                    } else {
                        geometry
                    };
                    if let Some(name) = e.get("name").or(s.name.as_deref()) {
                        self.geometry
                            .insert(name.into(), (geometry.clone(), s.material));
                    }
                    self.builder
                        .instance(geometry, s.transform, s.material, s.motion)?;
                    let obj = self.builder.objects.last_mut().unwrap();
                    obj.camera_visible = e.flag("camera_visible", !s.hidden)?;
                    obj.caustics_caster = s.caster;
                    obj.caustics_receiver = s.receiver;
                }
                tag => return Err(format!("unsupported scene element <{tag}>")),
            }
        }
        Ok(())
    }
    fn file(&mut self, path: &Path, state: &State, depth: usize) -> Result<(), String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let root = xml::parse(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        self.visit(
            &root.children,
            path.parent().unwrap_or(Path::new(".")),
            state,
            depth,
        )
        .map_err(|e| format!("{}: {e}", path.display()))
    }
}

/// Load a scene and its render settings. Assets resolve relative to the file
/// containing each reference. Only load trusted scenes.
pub fn load(path: impl AsRef<Path>) -> Result<(Scene, Settings), String> {
    let path = path.as_ref();
    if path
        .extension()
        .is_some_and(|s| s.eq_ignore_ascii_case("blend"))
    {
        let (scene, settings, report) = crate::load_blend(path)?;
        for warning in report.warnings {
            eprintln!("{}: {warning}", report.scene_name);
        }
        return Ok((scene, settings));
    }
    let mut loader = Loader::default();
    loader.file(path, &State::default(), 0)?;
    Ok((loader.builder.build(), loader.settings))
}
pub(crate) fn displace(
    geometry: &Geometry,
    shader: &Shader,
    transform: Transform,
    camera: &Camera,
    s: &Settings,
) -> Result<Arc<Geometry>, String> {
    displacement::dice(
        geometry,
        shader,
        &State {
            transform,
            smooth: true,
            ..Default::default()
        },
        camera,
        s,
    )
}
/// Parse a scene string, resolving relative asset and include paths under `base`.
pub fn parse_scene(xml: &str, base: impl AsRef<Path>) -> Result<(Scene, Settings), String> {
    let root = xml::parse(xml)?;
    let mut loader = Loader::default();
    loader.visit(&root.children, base.as_ref(), &State::default(), 0)?;
    Ok((loader.builder.build(), loader.settings))
}
