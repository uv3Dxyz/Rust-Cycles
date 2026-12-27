use super::ops::{Blend, Extra, Function, Gradient, Interpolation};
use super::*;
use crate::xml::{Element, vector};
use std::{
    cell::{Cell, RefCell},
    collections::HashMap,
    path::{Path, PathBuf},
};

fn socket(s: &str) -> String {
    s.to_ascii_lowercase().replace(['_', ' '], "")
}
fn endpoint(s: &str) -> Result<(&str, String), String> {
    let (name, port) = s
        .trim()
        .split_once(char::is_whitespace)
        .ok_or_else(|| format!("invalid socket '{s}'"))?;
    Ok((name, socket(port)))
}
struct Graph<'a> {
    nodes: HashMap<&'a str, &'a Element>,
    links: HashMap<(String, String), (&'a str, String)>,
    base: &'a Path,
    images: RefCell<HashMap<(PathBuf, bool), Arc<Image>>>,
    count: Cell<usize>,
    normal: RefCell<Option<Input>>,
    subsurface: RefCell<Option<Volume>>,
}

impl<'a> Graph<'a> {
    fn lookup(&self, name: &str, depth: usize) -> Result<&'a Element, String> {
        self.count.set(self.count.get() + 1);
        if depth > 40 || self.count.get() > 1024 {
            return Err(format!("cyclic or oversized shader graph at '{name}'"));
        }
        self.nodes
            .get(name)
            .copied()
            .ok_or_else(|| format!("unknown shader node '{name}'"))
    }
    fn link(&self, name: &str, keys: &[&str]) -> Option<(&'a str, &str)> {
        keys.iter().find_map(|k| {
            self.links
                .get(&(name.to_owned(), socket(k)))
                .map(|(n, p)| (*n, p.as_str()))
        })
    }
    fn input(
        &self,
        e: &Element,
        keys: &[&str],
        default: Value,
        depth: usize,
    ) -> Result<Input, String> {
        if let Some((node, port)) = self.link(e.get("name").unwrap_or(""), keys) {
            return self.value(node, port, depth + 1);
        }
        for k in keys {
            if let Some(s) = e.get(k) {
                return Ok(constant(vector(s)?));
            }
        }
        Ok(Arc::new(default))
    }
    fn value(&self, name: &str, port: &str, depth: usize) -> Result<Input, String> {
        let e = self.lookup(name, depth)?;
        let get = |keys: &[&str], v| self.input(e, keys, Value::Constant(v), depth);
        let coord = |default| {
            self.input(
                e,
                &["vector"],
                Value::Coord(if e.get("generated") == Some("true") {
                    Coord::Generated
                } else {
                    default
                }),
                depth,
            )
        };
        let scale = || get(&["scale"], ONE * 5.);
        let op = match e.tag.as_str() {
            "rgb" | "color" => Value::Constant(e.vec("value", e.vec("color", ONE)?)?),
            "value" => Value::Constant(ONE * e.float("value", 0.)?),
            "wavelength" => Value::Function(
                Function::Wavelength,
                [
                    get(&["wavelength"], ONE * 500.)?,
                    constant(ZERO),
                    constant(ZERO),
                ],
                false,
            ),
            "white_noise_texture" => {
                let n = e.int("dimensions", 3)?;
                if !(1..=4).contains(&n) {
                    return Err("white noise dimensions must be in 1..=4".into());
                }
                Value::Function(
                    Function::WhiteNoise(n as usize, port == "color"),
                    [coord(Coord::Local)?, get(&["w"], ZERO)?, constant(ZERO)],
                    false,
                )
            }
            "normal" => {
                let direction = e.vec("direction", Z)?.unit();
                if port == "dot" {
                    let n = self.input(e, &["normal"], Value::Coord(Coord::Normal), depth)?;
                    Value::Math(Math::Dot, n, constant(direction), false)
                } else {
                    Value::Constant(direction)
                }
            }
            "float_curve" | "vector_curves" | "rgb_curves" => {
                let n = match e.tag.as_str() {
                    "float_curve" => 1,
                    "vector_curves" => 3,
                    _ => 4,
                };
                let mut channels = vec![];
                for i in 0..n {
                    let raw = crate::xml::floats(e.req(&format!("curve{i}"))?)?;
                    if !raw.len().is_multiple_of(2) || !(4..=512).contains(&raw.len()) {
                        return Err("a curve requires 2 to 256 xy pairs".into());
                    }
                    let mut points = raw
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|&[x, y]| (x, y))
                        .collect::<Vec<_>>();
                    points.sort_by(|a, b| a.0.total_cmp(&b.0));
                    channels.push(points);
                }
                Value::Function(
                    Function::Curves(channels),
                    [
                        get(&["color", "vector", "value"], ZERO)?,
                        get(&["fac", "factor"], ONE)?,
                        constant(ZERO),
                    ],
                    false,
                )
            }
            "camera_data" => {
                let m = Transform {
                    x: e.vec("axis_x", X)?,
                    y: e.vec("axis_y", Y)?,
                    z: e.vec("axis_z", Z)?,
                    t: e.vec("offset", ZERO)?,
                };
                let p = Value::into_input(Value::Mapping(
                    Value::into_input(Value::Coord(Coord::Position)),
                    m,
                ));
                match port {
                    "viewvector" | "viewdistance" => Value::Function(
                        Function::Extra(if port == "viewvector" {
                            Extra::Normalize
                        } else {
                            Extra::Length
                        }),
                        [p, constant(ZERO), constant(ZERO)],
                        false,
                    ),
                    "viewzdepth" | "viewdepth" => Value::Channel(p, 2),
                    "window" => Value::Function(
                        Function::Window(e.flag("orthographic", false)?),
                        [
                            p,
                            get(&["window_scale"], ONE)?,
                            get(&["window_origin"], ONE * 0.5)?,
                        ],
                        false,
                    ),
                    "camera" => return Ok(p),
                    _ => return Err(format!("unsupported camera socket '{port}'")),
                }
            }
            "geometry" | "texture_coordinate" | "tex_coord" | "uv_map" | "light_path" => {
                Value::Coord(match port {
                    "uv" => Coord::Uv,
                    "object" => Coord::Local,
                    "generated" => Coord::Generated,
                    "position" | "camera" => Coord::Position,
                    "normal" => Coord::Normal,
                    "truenormal" => Coord::Geometric,
                    "tangent" => Coord::Tangent,
                    "incoming" => Coord::Incoming,
                    "reflection" => Coord::Reflection,
                    "backfacing" => Coord::Backface,
                    "iscameraray" => Coord::Camera,
                    "raydepth" => Coord::Depth,
                    "isshadowray" => Coord::Path(PathSocket::Shadow),
                    "isdiffuseray" => Coord::Path(PathSocket::Diffuse),
                    "isglossyray" => Coord::Path(PathSocket::Glossy),
                    "issingularray" => Coord::Path(PathSocket::Singular),
                    "isreflectionray" => Coord::Path(PathSocket::Reflection),
                    "istransmissionray" => Coord::Path(PathSocket::Transmission),
                    "isvolumescatterray" => Coord::Path(PathSocket::Volume),
                    "diffusedepth" => Coord::Path(PathSocket::DiffuseDepth),
                    "glossydepth" => Coord::Path(PathSocket::GlossyDepth),
                    "transmissiondepth" => Coord::Path(PathSocket::TransmissionDepth),
                    "transparentdepth" => Coord::Path(PathSocket::TransparentDepth),
                    "volumedepth" => Coord::Path(PathSocket::VolumeDepth),
                    "raylength" => Coord::Path(PathSocket::Length),
                    _ => return Err(format!("unsupported coordinate '{port}'")),
                })
            }
            "magic_texture" => Value::Function(
                Function::Magic(e.int("depth", 2)?.min(10), port == "fac"),
                [coord(Coord::Local)?, scale()?, get(&["distortion"], ONE)?],
                false,
            ),
            "brick_texture" => {
                let params = Value::into_input(Value::Combine(
                    scale()?,
                    get(&["brick_width"], ONE * 0.5)?,
                    get(&["row_height"], ONE * 0.25)?,
                ));
                let mortar = Value::into_input(Value::Combine(
                    get(&["mortar_size"], ONE * 0.02)?,
                    get(&["mortar_smooth"], ZERO)?,
                    get(&["bias"], ZERO)?,
                ));
                let brick = Value::into_input(Value::Function(
                    Function::Brick {
                        offset: e.float("offset", 0.5)?,
                        offset_freq: e.int("offset_freq", 2)?,
                        squash: e.float("squash", 1.)?,
                        squash_freq: e.int("squash_freq", 2)?,
                    },
                    [coord(Coord::Local)?, params, mortar],
                    false,
                ));
                if port == "fac" {
                    Value::Channel(brick, 1)
                } else {
                    // The tint and mortar channels share one lattice lookup.
                    Value::BrickColor(
                        brick,
                        [
                            get(&["color1"], ONE * 0.8)?,
                            get(&["color2"], ONE * 0.2)?,
                            get(&["mortar"], ZERO)?,
                        ],
                    )
                }
            }
            "checker_texture" => {
                let (a, b) = if port == "fac" {
                    (constant(ZERO), constant(ONE))
                } else {
                    (
                        get(&["color1", "color_1"], ONE * 0.8)?,
                        get(&["color2", "color_2"], ONE * 0.2)?,
                    )
                };
                Value::Checker(coord(Coord::Local)?, a, b, scale()?)
            }
            "noise_texture" => {
                let dimensions = e.int("dimensions", 3)? as usize;
                if !(1..=4).contains(&dimensions) {
                    return Err("noise dimensions must be in 1..=4".into());
                }
                Value::Noise(noise::Noise {
                    dimensions,
                    color: port == "color",
                    normalize: e.flag("normalize", true)?,
                    inputs: [
                        coord(Coord::Local)?,
                        get(&["w"], ZERO)?,
                        scale()?,
                        get(&["detail"], ONE * 2.)?,
                        get(&["roughness"], ONE * 0.5)?,
                        get(&["lacunarity"], ONE * 2.)?,
                        get(&["distortion"], ZERO)?,
                    ],
                })
            }
            "voronoi_texture" => Value::Voronoi(coord(Coord::Local)?, scale()?),
            "wave_texture" => {
                let rings = e.get("wave_type") == Some("rings");
                let direction = match e.get(if rings {
                    "rings_direction"
                } else {
                    "bands_direction"
                }) {
                    Some("x") => 0,
                    Some("y") => 1,
                    Some("z") => 2,
                    Some("diagonal" | "spherical") => 3,
                    _ => {
                        if rings {
                            3
                        } else {
                            0
                        }
                    }
                };
                let profile = match e.get("wave_profile") {
                    Some("saw") => 1,
                    Some("triangle") => 2,
                    _ => 0,
                };
                let p = Value::into_input(Value::Math(
                    Math::Scale,
                    coord(Coord::Local)?,
                    scale()?,
                    false,
                ));
                let dist = get(&["distortion"], ZERO)?;
                let offset = if matches!(&*dist,Value::Constant(v) if *v==ZERO) {
                    dist
                } else {
                    let noise = Value::into_input(Value::Noise(noise::Noise {
                        dimensions: 3,
                        color: false,
                        normalize: true,
                        inputs: [
                            p.clone(),
                            constant(ZERO),
                            get(&["detail_scale"], ONE)?,
                            get(&["detail"], ONE * 2.)?,
                            get(&["detail_roughness"], ONE * 0.5)?,
                            constant(ONE * 2.),
                            constant(ZERO),
                        ],
                    }));
                    let centered = Value::into_input(Value::Math(
                        Math::Subtract,
                        noise,
                        constant(ONE * 0.5),
                        false,
                    ));
                    Value::Math(Math::Multiply, dist, centered, false).into()
                };
                Value::Function(
                    Function::Wave {
                        rings,
                        direction,
                        profile,
                    },
                    [p, offset, get(&["phase_offset"], ZERO)?],
                    false,
                )
            }
            "vector_transform" => {
                let m = Transform {
                    x: e.vec("axis_x", X)?,
                    y: e.vec("axis_y", Y)?,
                    z: e.vec("axis_z", Z)?,
                    t: e.vec("offset", ZERO)?,
                };
                let mapped = Value::Mapping(coord(Coord::Local)?, m);
                if e.flag("normalize", false)? {
                    Value::Function(
                        Function::Extra(Extra::Normalize),
                        [Arc::new(mapped), constant(ZERO), constant(ZERO)],
                        false,
                    )
                } else {
                    mapped
                }
            }
            "vector_rotate" => {
                let kind = e.get("rotation_type").unwrap_or("axis");
                let axis = match kind {
                    "x" => constant(X),
                    "y" => constant(Y),
                    "z" => constant(Z),
                    "axis" => get(&["axis"], Z)?,
                    "euler" => get(&["rotation"], ZERO)?,
                    _ => return Err(format!("invalid rotation type '{kind}'")),
                };
                let center = get(&["center"], ZERO)?;
                let v = Value::into_input(Value::Math(
                    Math::Subtract,
                    coord(Coord::Local)?,
                    center.clone(),
                    false,
                ));
                let r = Value::Function(
                    Function::Rotation {
                        euler: kind == "euler",
                        invert: e.flag("invert", false)?,
                    },
                    [v, axis, get(&["angle"], ZERO)?],
                    false,
                );
                Value::Math(Math::Add, center, Arc::new(r), false)
            }
            "mapping" => {
                let v = coord(Coord::Local)?;
                let translation = get(&["location", "translation"], ZERO)?;
                let scale = get(&["scale"], ONE)?;
                let rotation = get(&["rotation"], ZERO)?;
                let op = |op, a, b| Value::into_input(Value::Math(op, a, b, false));
                let rotate = |v, invert| {
                    Value::into_input(Value::Function(
                        Function::Rotation {
                            euler: true,
                            invert,
                        },
                        [v, rotation, constant(ZERO)],
                        false,
                    ))
                };
                return Ok(match e.get("vector_type").unwrap_or("point") {
                    "point" => op(
                        Math::Add,
                        rotate(op(Math::Multiply, v, scale), false),
                        translation,
                    ),
                    "vector" => rotate(op(Math::Multiply, v, scale), false),
                    "texture" => op(
                        Math::Divide,
                        rotate(op(Math::Subtract, v, translation), true),
                        scale,
                    ),
                    "normal" => Value::into_input(Value::Function(
                        Function::Extra(Extra::Normalize),
                        [
                            rotate(op(Math::Divide, v, scale), false),
                            constant(ZERO),
                            constant(ZERO),
                        ],
                        false,
                    )),
                    x => return Err(format!("unsupported mapping type '{x}'")),
                });
            }
            "sky_texture" => Value::Sky(
                e.vec("sun_direction", Vec3(-0.45, 0.65, 0.4))?.unit(),
                e.float("turbidity", 2.)?.max(0.1),
            ),
            "image_texture" | "environment_texture" => {
                let env = e.tag == "environment_texture";
                let path = self.base.join(e.req("filename")?);
                let linear = matches!(
                    e.get("colorspace")
                        .unwrap_or("")
                        .to_ascii_lowercase()
                        .as_str(),
                    "linear" | "raw" | "non-color" | "non_color"
                );
                let mut cache = self.images.borrow_mut();
                let key = (path.clone(), linear);
                if !cache.contains_key(&key) {
                    cache.insert(key.clone(), Arc::new(Image::read(&path, linear)?));
                }
                let image = cache[&key].clone();
                drop(cache);
                use crate::texture::{Extension, Filter, Sampling};
                let x = match e.get("extension").unwrap_or("repeat") {
                    "repeat" => Extension::Repeat,
                    "clip" => Extension::Clip,
                    "mirror" => Extension::Mirror,
                    "extend" => Extension::Extend,
                    mode => return Err(format!("unknown image extension '{mode}'")),
                };
                let filter = match e.get("interpolation").unwrap_or("linear") {
                    "linear" => Filter::Linear,
                    "closest" | "nearest" => Filter::Closest,
                    "cubic" | "smart" => Filter::Cubic,
                    mode => return Err(format!("unknown image interpolation '{mode}'")),
                };
                let mut v = coord(if env { Coord::Position } else { Coord::Uv })?;
                if env && e.flag("z_up", false)? {
                    v = Value::into_input(Value::Mapping(
                        v,
                        Transform {
                            x: Z,
                            y: -X,
                            z: Y,
                            t: ZERO,
                        },
                    ));
                }
                Value::Image(
                    image,
                    v,
                    Sampling {
                        env,
                        alpha: port == "alpha",
                        x,
                        y: if env { Extension::Extend } else { x },
                        filter,
                    },
                )
            }
            "mix" | "mix_rgb" | "mix_color" => Value::Function(
                Function::Mix {
                    mode: Blend::parse(e.get("blend_type").unwrap_or("mix"))?,
                    clamp_factor: e.flag("clamp_factor", true)?,
                    vector_factor: e.flag("vector_factor", false)?,
                },
                [
                    get(&["color1", "color_1", "a"], ZERO)?,
                    get(&["color2", "color_2", "b"], ONE)?,
                    get(&["fac", "factor"], ONE * 0.5)?,
                ],
                e.flag("use_clamp", false)?,
            ),
            "gradient_texture" => Value::Function(
                Function::Gradient(Gradient::parse(e.get("gradient_type").unwrap_or("linear"))?),
                [coord(Coord::Local)?, constant(ZERO), constant(ZERO)],
                false,
            ),
            "color_ramp" => {
                let raw = crate::xml::floats(e.req("stops")?)?;
                if !raw.len().is_multiple_of(5) || !(5..=160).contains(&raw.len()) {
                    return Err("color ramp requires 1 to 32 position/RGBA stops".into());
                }
                let mut stops: Vec<_> = raw
                    .as_chunks::<5>()
                    .0
                    .iter()
                    .map(|&[p, r, g, b, a]| {
                        (
                            p,
                            if port == "alpha" {
                                ONE * a
                            } else {
                                Vec3(r, g, b)
                            },
                        )
                    })
                    .collect();
                stops.sort_by(|a, b| a.0.total_cmp(&b.0));
                let mode = match e.get("interpolation").unwrap_or("linear") {
                    "linear" => Interpolation::Linear,
                    "constant" => Interpolation::Constant,
                    "ease" => Interpolation::Ease,
                    name => return Err(format!("unknown ramp interpolation '{name}'")),
                };
                Value::Function(
                    Function::Ramp(stops, mode),
                    [
                        get(&["fac", "factor"], ONE * 0.5)?,
                        constant(ZERO),
                        constant(ZERO),
                    ],
                    false,
                )
            }
            "hue_saturation" => {
                let hsv = Value::Combine(
                    get(&["hue"], ONE * 0.5)?,
                    get(&["saturation"], ONE)?,
                    get(&["value"], ONE)?,
                );
                Value::Function(
                    Function::Hsv,
                    [
                        get(&["color"], ZERO)?,
                        Arc::new(hsv),
                        get(&["fac", "factor"], ONE)?,
                    ],
                    false,
                )
            }
            "brightness_contrast" | "bright_contrast" => Value::Function(
                Function::BrightContrast,
                [
                    get(&["color"], ZERO)?,
                    get(&["contrast"], ZERO)?,
                    get(&["bright", "brightness"], ZERO)?,
                ],
                false,
            ),
            "rgb_to_bw" => Value::Function(
                Function::Luminance,
                [get(&["color"], ZERO)?, constant(ZERO), constant(ZERO)],
                false,
            ),
            "blackbody" => Value::Function(
                Function::Blackbody,
                [
                    get(&["temperature"], ONE * 6500.)?,
                    constant(ZERO),
                    constant(ZERO),
                ],
                false,
            ),
            "layer_weight" => {
                let blend = get(&["blend"], ONE * 0.5)?;
                if port == "fresnel" {
                    let inv =
                        Value::into_input(Value::Math(Math::Subtract, constant(ONE), blend, false));
                    Value::Fresnel(Value::into_input(Value::Math(
                        Math::Divide,
                        constant(ONE),
                        Value::into_input(Value::Math(
                            Math::Max,
                            inv,
                            constant(ONE * 0.001),
                            false,
                        )),
                        false,
                    )))
                } else {
                    Value::Function(
                        Function::Facing,
                        [
                            Value::into_input(Value::Coord(Coord::Facing)),
                            blend,
                            constant(ZERO),
                        ],
                        false,
                    )
                }
            }
            "displacement" => {
                let delta = Value::into_input(Value::Math(
                    Math::Subtract,
                    get(&["height"], ZERO)?,
                    get(&["midlevel"], ONE * 0.5)?,
                    false,
                ));
                Value::Math(Math::Multiply, delta, get(&["scale"], ONE)?, false)
            }
            "gamma" => Value::Math(
                Math::Gamma,
                get(&["color"], ONE)?,
                get(&["gamma"], ONE)?,
                false,
            ),
            "invert" => {
                let color = get(&["color"], ONE)?;
                let inv = Value::into_input(Value::Math(
                    Math::Subtract,
                    constant(ONE),
                    color.clone(),
                    false,
                ));
                Value::Function(
                    Function::Blend(Blend::Mix),
                    [color, inv, get(&["fac", "factor"], ONE)?],
                    false,
                )
            }
            "clamp" => {
                let low = Value::into_input(Value::Math(
                    Math::Max,
                    get(&["value"], ZERO)?,
                    get(&["min"], ZERO)?,
                    false,
                ));
                Value::Math(Math::Min, low, get(&["max"], ONE)?, false)
            }
            "map_range" => {
                let op = |op, a, b| Value::into_input(Value::Math(op, a, b, false));
                let low = get(&["from_min"], ZERO)?;
                let start = get(&["to_min"], ZERO)?;
                let t = Value::into_input(Value::Math(
                    Math::Divide,
                    op(Math::Subtract, get(&["value"], ZERO)?, low.clone()),
                    op(Math::Subtract, get(&["from_max"], ONE)?, low),
                    false,
                ));
                let mode = match e.get("interpolation") {
                    Some("stepped") => Interpolation::Stepped,
                    Some("smoothstep") => Interpolation::Ease,
                    Some("smootherstep") => Interpolation::Smoother,
                    _ => Interpolation::Linear,
                };
                let t = Value::into_input(Value::Function(
                    Function::Range(mode),
                    [t, get(&["steps"], ONE * 4.)?, constant(ZERO)],
                    e.flag("clamp", true)?,
                ));
                Value::Math(
                    Math::Add,
                    start.clone(),
                    op(
                        Math::Multiply,
                        t,
                        op(Math::Subtract, get(&["to_max"], ONE)?, start),
                    ),
                    false,
                )
            }
            "math" | "vector_math" => {
                let op = match e
                    .get("math_type")
                    .or(e.get("type"))
                    .or(e.get("operation"))
                    .unwrap_or("add")
                    .to_ascii_lowercase()
                    .as_str()
                {
                    "add" => Math::Add,
                    "subtract" => Math::Subtract,
                    "multiply" => Math::Multiply,
                    "divide" => Math::Divide,
                    "power" => Math::Power,
                    "minimum" => Math::Min,
                    "maximum" => Math::Max,
                    "sine" => Math::Sin,
                    "cosine" => Math::Cos,
                    "absolute" => Math::Abs,
                    "less_than" => Math::Less,
                    "greater_than" => Math::Greater,
                    "dot_product" => Math::Dot,
                    "cross_product" => Math::Cross,
                    "scale" => Math::Scale,
                    s => {
                        let op = Extra::parse(s)?;
                        let last = if op == Extra::Refract {
                            get(&["scale", "ior"], ONE)?
                        } else {
                            get(&["value3", "value_3", "vector3", "vector_3", "c"], ZERO)?
                        };
                        return Ok(Value::into_input(Value::Function(
                            Function::Extra(op),
                            [
                                get(
                                    &[
                                        "value1", "value_1", "vector1", "vector_1", "a", "value",
                                        "vector",
                                    ],
                                    ZERO,
                                )?,
                                get(&["value2", "value_2", "vector2", "vector_2", "b"], ZERO)?,
                                last,
                            ],
                            e.flag("use_clamp", false)?,
                        )));
                    }
                };
                Value::Math(
                    op,
                    get(
                        &[
                            "value1", "value_1", "vector1", "vector_1", "a", "value", "vector",
                        ],
                        ZERO,
                    )?,
                    if matches!(op, Math::Scale) {
                        get(&["scale", "b"], ONE)?
                    } else {
                        get(&["value2", "value_2", "vector2", "vector_2", "b"], ZERO)?
                    },
                    e.flag("use_clamp", false)?,
                )
            }
            "fresnel" => Value::Fresnel(get(&["ior"], ONE * 1.45)?),
            "bump" => Value::Bump(get(&["height"], ZERO)?, {
                let sign = if e.flag("invert", false)? { -1. } else { 1. };
                let scale = Value::into_input(Value::Math(
                    Math::Multiply,
                    get(&["distance"], ONE * 0.1)?,
                    get(&["strength"], ONE)?,
                    false,
                ));
                Value::into_input(Value::Math(
                    Math::Multiply,
                    scale,
                    constant(ONE * sign),
                    false,
                ))
            }),
            "normal_map" => Value::Normal(
                match e
                    .get("space")
                    .unwrap_or("tangent")
                    .to_ascii_lowercase()
                    .as_str()
                {
                    "tangent" => NormalSpace::Tangent,
                    "object" => NormalSpace::Object,
                    "world" => NormalSpace::World,
                    s => return Err(format!("invalid normal map space '{s}'")),
                },
                get(&["color"], Vec3(0.5, 0.5, 1.))?,
                get(&["strength"], ONE)?,
            ),
            "separate_xyz" | "separate_rgb" | "separate_color" | "combine_xyz" | "combine_rgb"
            | "combine_color" => {
                let combine = e.tag.starts_with("combine");
                let input = if combine {
                    Value::into_input(Value::Combine(
                        get(&["x", "r", "red", "hue"], ZERO)?,
                        get(&["y", "g", "green", "saturation"], ZERO)?,
                        get(&["z", "b", "blue", "value", "lightness"], ZERO)?,
                    ))
                } else {
                    get(&["vector", "image", "color"], ZERO)?
                };
                let v = match e.get("mode").unwrap_or("rgb") {
                    "rgb" => input,
                    mode @ ("hsv" | "hsl") => Value::into_input(Value::Function(
                        Function::ColorSpace {
                            to_rgb: combine,
                            hsl: mode == "hsl",
                        },
                        [input, constant(ZERO), constant(ZERO)],
                        false,
                    )),
                    mode => return Err(format!("unsupported color mode '{mode}'")),
                };
                if combine {
                    return Ok(v);
                }
                Value::Channel(
                    v,
                    match port {
                        "x" | "r" | "red" | "hue" => 0,
                        "y" | "g" | "green" | "saturation" => 1,
                        "z" | "b" | "blue" | "value" | "lightness" => 2,
                        _ => return Err(format!("unknown channel '{port}'")),
                    },
                )
            }
            tag => return Err(format!("unsupported value node <{tag}>")),
        };
        Ok(op.into_input())
    }
    fn surface(&self, name: &str, depth: usize) -> Result<Node, String> {
        let e = self.lookup(name, depth)?;
        let get = |keys: &[&str], v| self.input(e, keys, Value::Constant(v), depth);
        let color = || get(&["color"], ONE * 0.8);
        let rough = |r| get(&["roughness"], ONE * r);
        let ior = || get(&["ior"], ONE * 1.5);
        let distribution = match e.get("distribution").unwrap_or("ggx") {
            "beckmann" => Distribution::Beckmann,
            "ggx" | "multi_ggx" | "sharp" => Distribution::Ggx,
            d => return Err(format!("unsupported distribution '{d}'")),
        };
        if let Some((node, port)) = self.link(name, &["normal"]) {
            let normal = self.value(node, port, depth + 1)?;
            *self.normal.borrow_mut() = Some(normal);
        }
        let stretch = |default: f32| -> Result<_, String> {
            let keys = &["anisotropy", "anisotropic", "anisotropic_ior_level"];
            if default == 0.
                && self.link(name, keys).is_none()
                && keys.iter().all(|key| e.get(key).is_none())
            {
                return Ok(None);
            }
            Ok(Some((
                get(keys, ONE * default)?,
                get(&["rotation", "anisotropic_rotation"], ZERO)?,
            )))
        };
        let surface = match e.tag.as_str() {
            "holdout" => Node::Holdout,
            "metallic_bsdf" => Node::Metallic(
                get(&["base_color", "color"], ONE * 0.8)?,
                rough(0.2)?,
                distribution,
                stretch(0.)?,
            ),
            "sheen_bsdf" | "velvet_bsdf" => Node::Sheen(Sheen {
                color: color()?,
                rough: get(&["roughness", "sigma"], ONE * 0.5)?,
                weight: constant(ONE),
            }),
            "toon_bsdf" => Node::Toon(
                color()?,
                get(&["size"], ONE * 0.5)?,
                get(&["smooth"], ZERO)?,
                e.get("component") == Some("glossy"),
            ),
            "subsurface_scattering" | "subsurface_bsdf" => Node::Transparent(constant(ONE)),
            "hair_bsdf" | "principled_hair_bsdf" => {
                let tint = color()?;
                let rough = rough(0.3)?;
                let pigment = Node::Mix(
                    Some(get(&["transmission"], ONE * 0.35)?),
                    Box::new(Node::Diffuse(tint.clone(), rough.clone(), false)),
                    Box::new(Node::Diffuse(tint, rough.clone(), true)),
                );
                Node::Mix(
                    Some(get(&["reflection"], ONE * 0.18)?),
                    Box::new(pigment),
                    Box::new(Node::Glossy(
                        constant(ONE),
                        rough,
                        Distribution::Ggx,
                        stretch(0.7)?,
                    )),
                )
            }
            "diffuse_bsdf" | "translucent_bsdf" => {
                Node::Diffuse(color()?, rough(0.)?, e.tag == "translucent_bsdf")
            }
            "glossy_bsdf" | "anisotropic_bsdf" => {
                Node::Glossy(color()?, rough(0.2)?, distribution, stretch(0.)?)
            }
            "glass_bsdf" | "refraction_bsdf" => Node::Glass(
                get(&["color"], ONE)?,
                rough(0.)?,
                ior()?,
                distribution,
                e.tag == "refraction_bsdf",
            ),
            "transparent_bsdf" => Node::Transparent(get(&["color"], ONE)?),
            "emission" | "background" | "background_shader" => {
                Node::Emission(get(&["color"], ONE)?, get(&["strength"], ONE)?)
            }
            "principled_bsdf" => Node::Principled {
                multi_ggx: e.get("distribution") != Some("ggx"),
                anisotropy: stretch(0.)?,
                base: get(&["base_color", "basecolor", "color"], ONE * 0.8)?,
                rough: rough(0.5)?,
                metal: get(&["metallic"], ZERO)?,
                ior: ior()?,
                transmission: get(
                    &["transmission_weight", "transmissionweight", "transmission"],
                    ZERO,
                )?,
                alpha: get(&["alpha"], ONE)?,
                emission: get(&["emission_color", "emissioncolor", "emission"], ZERO)?,
                strength: get(&["emission_strength", "emissionstrength"], ONE)?,
                sheen: if self.link(name, &["sheen_weight", "sheen"]).is_some()
                    || e.float("sheen_weight", e.float("sheen", 0.)?)? > 0.
                {
                    Some(Sheen {
                        color: get(&["sheen_tint"], ONE)?,
                        rough: get(&["sheen_roughness"], ONE * 0.5)?,
                        weight: get(&["sheen_weight", "sheen"], ZERO)?,
                    })
                } else {
                    None
                },
                coat_ior: get(&["coat_ior"], ONE * 1.5)?,
                coat_tint: get(&["coat_tint"], ONE)?,
                spec_tint: get(&["specular_tint"], ONE)?,
                coat: get(&["coat_weight", "coatweight", "clearcoat"], ZERO)?,
                coat_roughness: get(
                    &["coat_roughness", "coatroughness", "clearcoat_roughness"],
                    ONE * 0.03,
                )?,
                specular: get(
                    &["specular_ior_level", "speculariorlevel", "specular"],
                    ONE * 0.5,
                )?,
            },
            "mix_closure" | "add_closure" | "mix_shader" | "add_shader" => {
                let child = |keys: &[&str]| {
                    let n = self
                        .link(name, keys)
                        .ok_or_else(|| format!("missing {} on '{name}'", keys[0]))?
                        .0;
                    self.surface(n, depth + 1).map(Box::new)
                };
                let f = if e.tag.starts_with("mix") {
                    Some(get(&["fac", "factor"], ONE * 0.5)?)
                } else {
                    None
                };
                Node::Mix(
                    f,
                    child(&["closure1", "shader1"])?,
                    child(&["closure2", "shader2"])?,
                )
            }
            tag => return Err(format!("unsupported surface node <{tag}>")),
        };
        let pure = matches!(e.tag.as_str(), "subsurface_scattering" | "subsurface_bsdf");
        if pure
            || (e.tag == "principled_bsdf"
                && (e.float("subsurface_weight", e.float("subsurface", 0.)?)? > 0.
                    || self
                        .link(name, &["subsurface_weight", "subsurface"])
                        .is_some()))
        {
            let radius = e.vec("subsurface_radius", e.vec("radius", ONE)?)?;
            let scale = e.float("subsurface_scale", e.float("scale", 0.1)?)?;
            if radius.map(f32::abs) != radius || radius.peak() <= 0. || scale <= 0. {
                return Err("invalid subsurface radius or scale".into());
            }
            let density = 1. / (scale * radius.peak()).max(1e-5);
            let absorption = radius.map(|r| (1. / (r * scale).max(1e-5) - density).max(0.));
            let color = get(&["base_color", "basecolor", "color"], ONE * 0.8)?;
            let volume = Volume {
                emit: false,
                color,
                density: constant(ONE * density),
                scatter: true,
                g: get(&["subsurface_anisotropy", "anisotropy"], ZERO)?,
                absorption: constant(absorption),
            };
            if self.subsurface.borrow_mut().replace(volume).is_some() {
                return Err("only one subsurface medium per material is supported".into());
            }
            if pure {
                return Ok(surface);
            }
            return Ok(Node::Mix(
                Some(get(&["subsurface_weight", "subsurface"], ZERO)?),
                Box::new(surface),
                Box::new(Node::Transparent(constant(ONE))),
            ));
        }
        Ok(surface)
    }
    fn medium(&self, name: &str, depth: usize, volumes: &mut Vec<Volume>) -> Result<(), String> {
        let e = self.lookup(name, depth)?;
        let scatter = match e.tag.as_str() {
            "add_closure" | "add_shader" | "mix_closure" | "mix_shader" => {
                let factor = if e.tag.starts_with("mix") {
                    Some(self.input(e, &["fac", "factor"], Value::Constant(ONE * 0.5), depth)?)
                } else {
                    None
                };
                for port in ["closure1", "closure2"] {
                    let Some((node, _)) = self.link(name, &[port]) else {
                        continue;
                    };
                    let start = volumes.len();
                    self.medium(node, depth + 1, volumes)?;
                    if let Some(f) = &factor {
                        let (a, b) = if port == "closure1" {
                            (ONE, ZERO)
                        } else {
                            (ZERO, ONE)
                        };
                        let weight = match &**f {
                            Value::Constant(t) => constant(a.mix(b, t.luminance().clamp(0., 1.))),
                            _ => Value::into_input(Value::Function(
                                Function::Blend(Blend::Mix),
                                [constant(a), constant(b), f.clone()],
                                false,
                            )),
                        };
                        for v in &mut volumes[start..] {
                            for val in [&mut v.density, &mut v.absorption] {
                                *val = match (&**val, &*weight) {
                                    (Value::Constant(x), Value::Constant(y)) => constant(*x * *y),
                                    _ => Value::into_input(Value::Math(
                                        Math::Multiply,
                                        val.clone(),
                                        weight.clone(),
                                        false,
                                    )),
                                };
                            }
                        }
                    }
                }
                return Ok(());
            }
            "emission" => {
                volumes.push(Volume {
                    emit: true,
                    density: self.input(e, &["strength"], Value::Constant(ONE), depth)?,
                    color: self.input(e, &["color"], Value::Constant(ONE), depth)?,
                    scatter: false,
                    g: constant(ZERO),
                    absorption: constant(ZERO),
                });
                return Ok(());
            }
            "absorption_volume" | "volume_absorption" => false,
            "scatter_volume" | "volume_scatter" | "principled_volume" => true,
            tag => return Err(format!("unsupported volume node <{tag}>")),
        };
        if e.tag == "principled_volume" {
            volumes.push(Volume {
                emit: true,
                density: self.input(e, &["emission_strength"], Value::Constant(ZERO), depth)?,
                color: self.input(e, &["emission_color"], Value::Constant(ONE), depth)?,
                scatter: false,
                g: constant(ZERO),
                absorption: constant(ZERO),
            });
        }
        volumes.push(Volume {
            emit: false,
            density: self.input(e, &["density"], Value::Constant(ONE), depth)?,
            color: self.input(e, &["color"], Value::Constant(ONE * 0.8), depth)?,
            scatter,
            g: self.input(e, &["anisotropy"], Value::Constant(ZERO), depth)?,
            absorption: self.input(e, &["absorption"], Value::Constant(ZERO), depth)?,
        });
        Ok(())
    }
}

impl Shader {
    pub(crate) fn compile(e: &Element, base: &Path) -> Result<Self, String> {
        Self::compile_images(e, base, HashMap::new())
    }
    pub(crate) fn compile_images(
        e: &Element,
        base: &Path,
        images: HashMap<(PathBuf, bool), Arc<Image>>,
    ) -> Result<Self, String> {
        let mut g = Graph {
            nodes: HashMap::new(),
            links: HashMap::new(),
            base,
            count: Cell::new(0),
            normal: RefCell::new(None),
            subsurface: RefCell::new(None),
            images: RefCell::new(images),
        };
        for node in &e.children {
            if node.tag == "connect" {
                let from = endpoint(node.req("from")?)?;
                let to = endpoint(node.req("to")?)?;
                if g.links.insert((to.0.into(), to.1), from).is_some() {
                    return Err("duplicate input connection".into());
                }
            } else {
                let name = node.get("name").unwrap_or(&node.tag);
                if g.nodes.insert(name, node).is_some() {
                    return Err(format!("duplicate shader node '{name}'"));
                }
            }
        }
        for ((target, _), (source, _)) in &g.links {
            if !g.nodes.contains_key(*source)
                || (*target != "output" && !g.nodes.contains_key(target.as_str()))
            {
                return Err(format!("unknown node in '{source}' to '{target}'"));
            }
        }
        let mut volume = vec![];
        if let Some((n, _)) = g.link("output", &["volume"]) {
            g.medium(n, 0, &mut volume)?;
        }
        let root = if let Some((n, _)) = g.link("output", &["surface"]) {
            g.surface(n, 0)?
        } else if !volume.is_empty() {
            if e.tag == "background" {
                Node::Emission(constant(ZERO), constant(ONE))
            } else {
                Node::Transparent(constant(ONE))
            }
        } else if g.nodes.len() == 1 {
            g.surface(g.nodes.keys().next().unwrap(), 0)?
        } else if g.nodes.is_empty() && e.tag == "background" {
            Node::Emission(
                constant(e.vec("color", ZERO)?),
                constant(ONE * e.float("strength", 1.)?),
            )
        } else {
            return Err("shader requires a connection to 'output surface'".into());
        };
        if let Some(sss) = g.subsurface.take() {
            volume.push(sss);
        }
        if root.lobes() > MAX_LOBES {
            return Err(format!("material exceeds {MAX_LOBES} scattering lobes"));
        }
        let mut displacement = None;
        if let Some((name, port)) = g.link("output", &["displacement"]) {
            let height = g.value(name, port, 0)?;
            let method = e.get("displacement_method").unwrap_or("bump");
            if matches!(method, "bump" | "both") {
                *g.normal.borrow_mut() = Some(Value::into_input(Value::Bump(
                    height.clone(),
                    constant(ONE * 0.06),
                )));
            }
            match method {
                "true" | "displacement" | "both" => {
                    displacement = Some((
                        height,
                        e.float("displacement_scale", 1.)?,
                        e.float("midlevel", 0.)?,
                    ))
                }
                "bump" => (),
                _ => return Err(format!("unknown displacement method '{method}'")),
            }
        }
        let mut compiled = Self {
            displacement,
            root,
            normal: g.normal.into_inner(),
            medium: Medium::default(),
            volume,
        };
        if compiled.volume.iter().all(|v| {
            [&v.density, &v.color, &v.g, &v.absorption]
                .iter()
                .all(|input| matches!(***input, Value::Constant(_)))
        }) {
            compiled.medium = compiled.medium_at(ZERO, ZERO, ZERO);
            if e.tag == "background" && compiled.medium.emission.peak() > 0. {
                return Err("volume emission requires a bounded object".into());
            }
            compiled.volume.clear();
        } else if e.tag == "background" {
            return Err("spatially varying volumes need closed mesh or sphere bounds".into());
        }
        Ok(compiled)
    }
}
