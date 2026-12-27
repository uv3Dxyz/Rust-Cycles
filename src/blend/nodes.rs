//! Translate reachable Blender sockets into the same graph as the XML front
//! end. Only connected nodes are compiled. Each group instance owns its inputs.
use super::*;
use crate::{texture::Image, xml::Element};
use std::path::PathBuf;

const MATH: &str = "add subtract multiply divide sine cosine tangent arcsine arccosine arctangent power logarithm minimum maximum round less_than greater_than modulo absolute arctan2 floor ceil fraction sqrt inverse_sqrt sign exponent radians degrees sinh cosh tanh truncate snap wrap compare multiply_add pingpong smooth_min smooth_max floored_modulo";
const VECTOR: &str = "add subtract multiply divide cross_product project reflect dot_product distance length scale normalize snap floor ceil modulo fraction absolute minimum maximum wrap sine cosine tangent refract faceforward multiply_add";
const MIX: &str = "mix add multiply subtract screen divide difference darken lighten overlay dodge burn hue saturation value color soft_light linear_light exclusion";

fn element(tag: &str) -> Element {
    Element {
        tag: tag.into(),
        attrs: Default::default(),
        children: vec![],
    }
}
fn attr(e: &mut Element, key: &str, v: impl ToString) {
    e.attrs.insert(key.into(), v.to_string());
}
fn triple([x, y, z]: [f32; 3]) -> String {
    format!("{x} {y} {z}")
}
fn value(socket: Record) -> Option<String> {
    let d = socket.link("default_value")?;
    match d.kind() {
        "bNodeSocketValueFloat" => Some(d.float("value")?.to_string()),
        "bNodeSocketValueInt" | "bNodeSocketValueBoolean" => Some(d.int("value")?.to_string()),
        "bNodeSocketValueVector" | "bNodeSocketValueRGBA" => Some(triple(d.array("value")?)),
        _ => None,
    }
}
fn tag(id: &str) -> Option<&'static str> {
    Some(match id.strip_prefix("ShaderNode").unwrap_or(id) {
        "BsdfPrincipled" => "principled_bsdf",
        "BsdfDiffuse" => "diffuse_bsdf",
        "BsdfGlossy" | "BsdfAnisotropic" => "glossy_bsdf",
        "BsdfSheen" => "sheen_bsdf",
        "BsdfVelvet" => "velvet_bsdf",
        "BsdfToon" => "toon_bsdf",
        "BsdfMetallic" => "metallic_bsdf",
        "BsdfTranslucent" => "translucent_bsdf",
        "BsdfGlass" => "glass_bsdf",
        "BsdfRefraction" => "refraction_bsdf",
        "BsdfTransparent" => "transparent_bsdf",
        "BsdfHair" => "hair_bsdf",
        "BsdfHairPrincipled" => "principled_hair_bsdf",
        "SubsurfaceScattering" => "subsurface_scattering",
        "Emission" => "emission",
        "Background" => "background",
        "Holdout" => "holdout",
        "TexBrick" => "brick_texture",
        "TexMagic" => "magic_texture",
        "Wavelength" => "wavelength",
        "TexWhiteNoise" => "white_noise_texture",
        "CameraData" => "camera_data",
        "Normal" => "normal",
        "VectorCurve" => "vector_curves",
        "RGBCurve" => "rgb_curves",
        "FloatCurve" => "float_curve",
        "GeometryNodeInputSceneTime" => "value",
        "VectorTransform" => "vector_transform",
        "ObjectInfo" => "rgb",
        "MixShader" => "mix_shader",
        "AddShader" => "add_shader",
        "VolumeAbsorption" => "absorption_volume",
        "VolumeScatter" => "scatter_volume",
        "VolumePrincipled" => "principled_volume",
        "RGB" => "rgb",
        "Value" => "value",
        "TexCoord" => "texture_coordinate",
        "NewGeometry" => "geometry",
        "UVMap" => "uv_map",
        "LightPath" => "light_path",
        "TexChecker" => "checker_texture",
        "TexNoise" => "noise_texture",
        "TexVoronoi" => "voronoi_texture",
        "TexWave" => "wave_texture",
        "TexSky" => "sky_texture",
        "TexImage" => "image_texture",
        "TexEnvironment" => "environment_texture",
        "Mapping" => "mapping",
        "VectorRotate" => "vector_rotate",
        "MixRGB" | "Mix" => "mix_rgb",
        "Displacement" => "displacement",
        "Gamma" => "gamma",
        "Invert" => "invert",
        "Clamp" => "clamp",
        "MapRange" => "map_range",
        "Math" => "math",
        "VectorMath" => "vector_math",
        "Fresnel" => "fresnel",
        "Bump" => "bump",
        "NormalMap" => "normal_map",
        "SeparateXYZ" => "separate_xyz",
        "SeparateRGB" => "separate_rgb",
        "SeparateColor" => "separate_color",
        "CombineXYZ" => "combine_xyz",
        "CombineRGB" => "combine_rgb",
        "CombineColor" => "combine_color",
        "ValToRGB" => "color_ramp",
        "TexGradient" => "gradient_texture",
        "LayerWeight" => "layer_weight",
        "BrightContrast" => "brightness_contrast",
        "RGBToBW" => "rgb_to_bw",
        "HueSaturation" => "hue_saturation",
        "Blackbody" => "blackbody",
        _ => return None,
    })
}
fn identifier(s: Record) -> String {
    let id = s.text("identifier");
    if id.is_empty() { s.text("name") } else { id }
}
fn key(s: &str) -> String {
    s.to_ascii_lowercase().replace([' ', '.', '-'], "_")
}
fn input_key(node: Record, tag: &str, socket: Record, i: usize) -> Option<String> {
    let id = key(&identifier(socket));
    let name = key(&socket.text("name"));
    let k = match tag {
        "math" => *["a", "b", "c"].get(i)?,
        "vector_math" => {
            if name == "scale" {
                "scale"
            } else {
                *["a", "b", "c"].get(i)?
            }
        }
        "map_range" => {
            let vector = matches!(
                node.link("storage").and_then(|s| s.int("data_type")),
                Some(1 | 48)
            );
            if vector {
                if id == "vector" {
                    "value"
                } else {
                    id.strip_suffix("_float3")?
                }
            } else if i >= 6 {
                return None;
            } else {
                &id
            }
        }
        "mix_shader" => *["fac", "closure1", "closure2"].get(i)?,
        "add_shader" => *["closure1", "closure2"].get(i)?,
        "mix_rgb" if node.text("idname") == "ShaderNodeMix" => {
            let ty = node
                .link("storage")
                .and_then(|s| s.int("data_type"))
                .unwrap_or(0);
            let suffix = match ty {
                0 => "float",
                1 => "vector",
                2 => "color",
                _ => return None,
            };
            let non_uniform =
                ty == 1 && node.link("storage").and_then(|r| r.int("factor_mode")) == Some(1);
            if id
                == if non_uniform {
                    "factor_vector"
                } else {
                    "factor_float"
                }
            {
                "fac"
            } else if id.ends_with(suffix) && name == "a" {
                "color1"
            } else if id.ends_with(suffix) && name == "b" {
                "color2"
            } else {
                return None;
            }
        }
        "mix_rgb" => *["fac", "color1", "color2"].get(i)?,
        "principled_bsdf" => match id.as_str() {
            "specular" => "specular_ior_level",
            "transmission" => "transmission_weight",
            "clearcoat" => "coat_weight",
            "clearcoat_roughness" => "coat_roughness",
            "subsurface" => "subsurface_weight",
            "emission" => "emission_color",
            "anisotropic" => "anisotropy",
            _ => &id,
        },
        "separate_color" | "combine_color" => &name,
        // Blender returns Color1 at factor one, Color2 at factor zero.
        "checker_texture" if i == 1 => "color2",
        "checker_texture" if i == 2 => "color1",
        _ => &id,
    };
    Some(k.to_owned())
}
fn operation(list: &'static str, index: i32) -> Res<&'static str> {
    list.split_ascii_whitespace()
        .nth(index as usize)
        .ok_or_else(|| format!("unsupported node operation {index}"))
}
struct Frame<'a> {
    caller: Option<(usize, Record<'a>)>,
    links: HashMap<u64, (Record<'a>, Record<'a>)>,
}
impl<'a> Frame<'a> {
    fn new(tree: Record<'a>, caller: Option<(usize, Record<'a>)>) -> Self {
        let mut links = HashMap::new();
        for l in tree.list("links") {
            if l.int("flag").unwrap_or(0) & 16 != 0 {
                continue;
            }
            if let (Some(node), Some(sock)) = (l.link("fromnode"), l.link("fromsock")) {
                links.insert(l.ptr("tosock"), (node, sock));
            }
        }
        Self { caller, links }
    }
}
type Images = HashMap<(PathBuf, bool), Arc<Image>>;
struct Graph<'a, 'cache> {
    object: Option<(Record<'a>, Transform)>,
    object_dependent: bool,
    camera: Camera,
    size: (u32, u32),
    scene: Record<'a>,
    material_index: i32,
    root: Element,
    frames: Vec<Frame<'a>>,
    images: Images,
    cache: &'cache mut Images,
    base: PathBuf,
    count: usize,
}
enum Source {
    Link(String),
    Default(String),
}
impl<'a> Graph<'a, '_> {
    fn image(&mut self, node: Record, e: &mut Element) -> Res<()> {
        let image = node.link("id").ok_or("image texture has no image")?;
        let space = image
            .sub("colorspace_settings")
            .map(|s| s.text("name"))
            .unwrap_or_default();
        let linear = matches!(
            space.to_ascii_lowercase().as_str(),
            "non-color" | "raw" | "linear" | "linear rec.709"
        );
        let packed = image
            .link("packedfile")
            .or_else(|| image.list("packedfiles").first()?.link("packedfile"));
        let filename = if image.int("source") == Some(4) && packed.is_none() {
            let tag = format!("__generated_image_{}", image.address);
            let key = (self.base.join(&tag), linear);
            self.cache.entry(key).or_insert_with(|| {
                let width = image.int("gen_x").unwrap_or(1024).clamp(1, 2048) as usize;
                let height = image.int("gen_y").unwrap_or(1024).clamp(1, 2048) as usize;
                let fill = vector(image, "gen_color", ZERO);
                let mode = image.int("gen_type").unwrap_or(0);
                let pixels = (0..width * height)
                    .map(|i| {
                        let (x, y) = (i % width, i / width);
                        let check = (x / 32 + y / 32) % 2;
                        let color = match mode {
                            0 => fill,
                            1 if ((x % 32 == 16 && (y % 32).abs_diff(16) < 5)
                                || (y % 32 == 16 && (x % 32).abs_diff(16) < 5)) =>
                            {
                                [X, Y, Z][(x / 32 + y / 64) % 3]
                            }
                            1 => ONE * if check == 0 { 0.12 } else { 0.45 },
                            _ => Vec3(
                                x as f32 / width as f32,
                                1. - y as f32 / height as f32,
                                check as f32 * 0.5 + 0.2,
                            ),
                        };
                        (color, 1.)
                    })
                    .collect();
                Arc::new(Image {
                    width,
                    height,
                    pixels,
                })
            });
            tag
        } else if let Some(file) = packed {
            let tag = format!("__packed_image_{}", image.address);
            let key = (self.base.join(&tag), linear);
            if let std::collections::hash_map::Entry::Vacant(slot) = self.cache.entry(key) {
                let bytes = file.link("data").ok_or("missing packed image data")?.bytes;
                let size = file.int("size").ok_or("missing packed image size")? as usize;
                slot.insert(Arc::new(Image::decode(
                    bytes.get(..size).ok_or("truncated packed image")?,
                    linear,
                )?));
            }
            tag
        } else {
            let mut file = image.text("filepath");
            if file.is_empty() {
                file = image.text("name");
            }
            if file.is_empty() {
                return Err(format!("image '{}' has no source", image.name()));
            }
            file.strip_prefix("//").unwrap_or(&file).to_owned()
        };
        let key = (self.base.join(&filename), linear);
        if let std::collections::hash_map::Entry::Vacant(slot) = self.cache.entry(key.clone()) {
            slot.insert(Arc::new(Image::read(&key.0, linear)?));
        }
        self.images
            .insert(key.clone(), Arc::clone(&self.cache[&key]));
        attr(e, "filename", filename);
        attr(e, "colorspace", if linear { "linear" } else { "srgb" });
        Ok(())
    }
    fn connect(&mut self, src: Source, node: &mut Element, key: &str) {
        match src {
            Source::Link(from) => {
                let mut link = element("connect");
                attr(&mut link, "from", from);
                attr(
                    &mut link,
                    "to",
                    format!("{} {key}", node.get("name").unwrap()),
                );
                self.root.children.push(link);
            }
            Source::Default(s) => attr(node, key, s),
        }
    }
    fn input(&mut self, level: usize, s: Record<'a>, depth: usize) -> Res<Option<Source>> {
        if let Some(&(node, out)) = self.frames[level].links.get(&s.address) {
            return self.output(level, node, out, depth + 1).map(Some);
        }
        Ok(value(s).map(Source::Default))
    }
    fn output(
        &mut self,
        level: usize,
        node: Record<'a>,
        out: Record<'a>,
        depth: usize,
    ) -> Res<Source> {
        self.count += 1;
        if self.count > 2048 || depth > 48 {
            return Err("cyclic or oversized Blender shader graph".into());
        }
        let id = node.text("idname");
        let port = identifier(out);
        let inputs = node.list("inputs");
        if id == "NodeReroute" || node.int("flag").unwrap_or(0) & 512 != 0 {
            let s = inputs
                .iter()
                .find(|s| s.int("type") == out.int("type"))
                .or_else(|| inputs.first())
                .ok_or("missing passthrough input")?;
            return self
                .input(level, *s, depth)?
                .ok_or("unconnected reroute".into());
        }
        if id == "NodeGroupInput" {
            let (caller_level, parent) = self.frames[level]
                .caller
                .ok_or("group input outside group")?;
            let s = parent
                .list("inputs")
                .into_iter()
                .find(|s| identifier(*s) == port)
                .ok_or("group input missing")?;
            return self
                .input(caller_level, s, depth)?
                .ok_or("unconnected shader group input".into());
        }
        if id == "ShaderNodeGroup" || id == "NodeGroup" {
            let tree = node.link("id").ok_or("missing node group")?;
            let output = tree
                .list("nodes")
                .into_iter()
                .filter(|n| n.text("idname") == "NodeGroupOutput")
                .max_by_key(|n| n.int("flag").unwrap_or(0) & 64)
                .ok_or("missing group output")?;
            let s = output
                .list("inputs")
                .into_iter()
                .find(|s| identifier(*s) == port)
                .ok_or("missing output socket")?;
            let next = self.frames.len();
            self.frames.push(Frame::new(tree, Some((level, node))));
            let result = self.input(next, s, depth)?;
            self.frames.pop();
            return result.ok_or("unconnected shader group output".into());
        }
        let mut tag = tag(&id)
            .ok_or_else(|| format!("unsupported connected node '{}' ({id})", node.text("name")))?;
        if tag == "texture_coordinate" && matches!(key(&port).as_str(), "camera" | "window") {
            tag = "camera_data";
        }
        let name = format!("n{}", self.count);
        let mut e = element(tag);
        attr(&mut e, "name", &name);
        let custom = node.int("custom1").unwrap_or(0);
        let storage = node.link("storage");
        if matches!(
            tag,
            "noise_texture"
                | "voronoi_texture"
                | "checker_texture"
                | "wave_texture"
                | "gradient_texture"
                | "brick_texture"
                | "magic_texture"
                | "white_noise_texture"
        ) {
            attr(&mut e, "generated", "true");
        }
        match tag {
            "value" if id == "GeometryNodeInputSceneTime" => {
                let r = self.scene.sub("r").ok_or("missing render settings")?;
                let frame = r.int("cfra").unwrap_or(1) as f32 + r.float("subframe").unwrap_or(0.);
                let fps = r.int("frs_sec").unwrap_or(24).max(1) as f32
                    / r.float("frs_sec_base").unwrap_or(1.).max(1e-6);
                attr(
                    &mut e,
                    "value",
                    if key(&port) == "seconds" {
                        frame / fps
                    } else {
                        frame
                    },
                );
            }
            "normal_map" => {
                let space = match storage.and_then(|v| v.int("space")).unwrap_or(0) {
                    0 => "tangent",
                    1 => "object",
                    2 => "world",
                    _ => return Err("unsupported legacy normal map space".into()),
                };
                attr(&mut e, "space", space);
            }
            "normal" => {
                if let Some(v) = node.list("outputs").first().and_then(|s| value(*s)) {
                    attr(&mut e, "direction", v);
                }
            }
            "camera_data" => {
                let mut m = self.camera.transform.inverse()?;
                if self.object.is_none() {
                    m.t = ZERO;
                }
                for (key, v) in [
                    ("axis_x", m.x),
                    ("axis_y", m.y),
                    ("axis_z", m.z),
                    ("offset", m.t),
                ] {
                    attr(&mut e, key, triple([v.0, v.1, v.2]));
                }
                let (w, h) = (self.size.0 as f32, self.size.1 as f32);
                let ortho = matches!(self.camera.projection, Projection::Orthographic);
                let span = if ortho {
                    self.camera.ortho_scale
                } else {
                    2. * (0.5 * self.camera.fov).tan()
                };
                let k = w.min(h) / span.max(1e-8);
                attr(&mut e, "orthographic", ortho);
                attr(&mut e, "window_scale", triple([k / w, k / h, 0.]));
                attr(
                    &mut e,
                    "window_origin",
                    triple([0.5 - self.camera.shift_x, 0.5 - self.camera.shift_y, 0.]),
                );
            }
            "noise_texture" => {
                if let Some(st) = storage {
                    if let Some(n) = st.int("dimensions").filter(|d| (1..=4).contains(d)) {
                        attr(&mut e, "dimensions", n);
                    }
                    // Legacy Noise Texture nodes predate the Lacunarity input
                    // and always used normalized fractional Brownian motion.
                    if inputs.iter().any(|s| key(&identifier(*s)) == "lacunarity") {
                        attr(&mut e, "normalize", st.int("normalize") != Some(0));
                    }
                }
            }
            "white_noise_texture" => attr(&mut e, "dimensions", custom),
            "float_curve" | "vector_curves" | "rgb_curves" => {
                let maps = storage
                    .and_then(|m| m.sub("cm"))
                    .ok_or("missing curve mapping")?;
                let channels = match tag {
                    "float_curve" => 1,
                    "vector_curves" => 3,
                    _ => 4,
                };
                for i in 0..channels {
                    let map = maps.at(i).ok_or("missing curve channel")?;
                    let points = map.link("curve").ok_or("missing curve points")?;
                    if points.len() > 256 {
                        return Err("more than 256 curve points".into());
                    }
                    let mut values = String::new();
                    for j in 0..points.len() {
                        let p = points.at(j).unwrap();
                        values.push_str(&format!(
                            "{} {} ",
                            p.float("x").ok_or("invalid curve x")?,
                            p.float("y").ok_or("invalid curve y")?
                        ));
                    }
                    attr(&mut e, &format!("curve{i}"), values);
                }
            }
            "rgb" if id == "ShaderNodeObjectInfo" => {
                self.object_dependent |= key(&port) != "material_index";
                let (o, m) = self.object.ok_or("object info used outside a material")?;
                let v = match key(&port).as_str() {
                    "material_index" => ONE * self.material_index as f32,
                    "location" => m.t,
                    "color" => vector(o, "col", ONE),
                    "object_index" => ONE * o.int("index").unwrap_or(0) as f32,
                    "alpha" => ONE * o.array::<4>("col").map_or(1., |v| v[3]),
                    "random" => {
                        ONE * (o
                            .name()
                            .bytes()
                            .fold(0u32, |h, c| h.wrapping_mul(16777619) ^ c as u32)
                            as f32
                            / u32::MAX as f32)
                    }
                    p => return Err(format!("unsupported object info output '{p}'")),
                };
                attr(&mut e, "value", triple([v.0, v.1, v.2]));
            }
            "mapping" => attr(
                &mut e,
                "vector_type",
                operation("point texture vector normal", custom)?,
            ),
            "vector_rotate" => {
                attr(
                    &mut e,
                    "rotation_type",
                    operation("axis x y z euler", custom)?,
                );
                attr(&mut e, "invert", node.int("custom2").unwrap_or(0) != 0);
            }
            "vector_transform" => {
                let st = storage.ok_or("missing vector transform settings")?;
                self.object_dependent |=
                    st.int("convert_to") == Some(1) || st.int("convert_from") == Some(1);
                let space = |v| match v {
                    Some(1) => self.object.map_or(Transform::default(), |(_, m)| m),
                    Some(2) => self.camera.transform,
                    _ => Transform::default(),
                };
                let mut m = space(st.int("convert_to")).inverse()? * space(st.int("convert_from"));
                match st.int("type") {
                    Some(1) => (),
                    Some(2) => {
                        let inv = m.inverse()?;
                        m = Transform {
                            x: inv.transpose_vector(X),
                            y: inv.transpose_vector(Y),
                            z: inv.transpose_vector(Z),
                            t: ZERO,
                        };
                        attr(&mut e, "normalize", "true");
                    }
                    _ => m.t = ZERO,
                }
                for (key, v) in [
                    ("axis_x", m.x),
                    ("axis_y", m.y),
                    ("axis_z", m.z),
                    ("offset", m.t),
                ] {
                    attr(&mut e, key, triple([v.0, v.1, v.2]));
                }
            }
            "brick_texture" => {
                if let Some(st) = storage {
                    for key in ["squash", "offset"] {
                        if let Some(v) = st.float(key) {
                            attr(&mut e, key, v);
                        }
                    }
                    for key in ["squash_freq", "offset_freq"] {
                        if let Some(v) = st.int(key) {
                            attr(&mut e, key, v);
                        }
                    }
                }
            }
            "magic_texture" => attr(
                &mut e,
                "depth",
                storage.and_then(|s| s.int("depth")).unwrap_or(2),
            ),
            "rgb" | "value" => attr(&mut e, "value", value(out).ok_or("missing node value")?),
            "image_texture" | "environment_texture" => {
                self.image(node, &mut e)?;
                if tag == "environment_texture" {
                    attr(&mut e, "z_up", true);
                }
                if let Some(r) = storage {
                    if let Some(i) = r.int("extension") {
                        attr(
                            &mut e,
                            "extension",
                            operation("repeat extend clip mirror", i)?,
                        );
                    }
                    if let Some(i) = r.int("interpolation") {
                        attr(
                            &mut e,
                            "interpolation",
                            operation("linear closest cubic smart", i)?,
                        );
                    }
                }
            }
            "math" | "vector_math" => {
                attr(
                    &mut e,
                    "operation",
                    operation(if tag == "math" { MATH } else { VECTOR }, custom)?,
                );
                attr(
                    &mut e,
                    "use_clamp",
                    node.int("custom2").unwrap_or(0) & 1 != 0,
                );
            }
            "mix_rgb" => {
                let mode = if let Some(r) = storage {
                    let ty = r.int("data_type").unwrap_or(0);
                    attr(
                        &mut e,
                        "vector_factor",
                        ty == 1 && r.int("factor_mode") == Some(1),
                    );
                    attr(&mut e, "clamp_factor", r.int("clamp_factor") != Some(0));
                    attr(&mut e, "use_clamp", r.int("clamp_result") == Some(1));
                    if ty == 2 {
                        r.int("blend_type").unwrap_or(0)
                    } else {
                        0
                    }
                } else {
                    attr(
                        &mut e,
                        "use_clamp",
                        node.int("custom2").unwrap_or(0) & 2 != 0,
                    );
                    custom
                };
                attr(&mut e, "blend_type", operation(MIX, mode)?);
            }
            "principled_bsdf" if custom == 2 => attr(&mut e, "distribution", "ggx"),
            "glossy_bsdf" | "glass_bsdf" | "refraction_bsdf" if custom == 0 => {
                attr(&mut e, "distribution", "beckmann")
            }
            "wave_texture" => {
                if let Some(r) = storage {
                    if r.int("wave_type") == Some(1) {
                        attr(&mut e, "wave_type", "rings");
                    }
                    for (key, list) in [
                        ("rings_direction", "x y z spherical"),
                        ("bands_direction", "x y z diagonal"),
                        ("wave_profile", "sin saw triangle"),
                    ] {
                        if let Some(i) = r.int(key) {
                            attr(&mut e, key, operation(list, i)?);
                        }
                    }
                }
            }
            "gradient_texture" => attr(
                &mut e,
                "gradient_type",
                operation(
                    "linear quadratic easing diagonal radial quadratic_sphere spherical",
                    storage
                        .and_then(|r| r.int("gradient_type"))
                        .unwrap_or_default(),
                )?,
            ),
            "map_range" => {
                let mode = storage
                    .and_then(|r| r.int("interpolation_type"))
                    .unwrap_or(0);
                attr(
                    &mut e,
                    "interpolation",
                    operation("linear stepped smoothstep smootherstep", mode)?,
                );
                attr(
                    &mut e,
                    "clamp",
                    storage.and_then(|r| r.int("clamp")).unwrap_or(custom) != 0,
                );
            }
            "separate_color" | "combine_color" => attr(
                &mut e,
                "mode",
                operation(
                    "rgb hsv hsl",
                    storage.and_then(|r| r.int("mode")).unwrap_or(0),
                )?,
            ),
            "toon_bsdf" if custom == 1 => attr(&mut e, "component", "glossy"),
            "bump" => attr(&mut e, "invert", custom & 1 != 0),
            "color_ramp" => {
                let band = storage.ok_or("missing color ramp")?;
                let data = band.sub("data").ok_or("missing color stops")?;
                let n = band.int("tot").unwrap_or(0).clamp(0, 32) as usize;
                let mut stops = String::new();
                for i in 0..n {
                    let stop = data.at(i).ok_or("missing ramp stop")?;
                    for key in ["pos", "r", "g", "b", "a"] {
                        stops.push_str(&format!(
                            "{} ",
                            stop.float(key).ok_or("missing ramp component")?
                        ));
                    }
                }
                attr(&mut e, "stops", stops);
                attr(
                    &mut e,
                    "interpolation",
                    match band.int("ipotype") {
                        Some(4) => "constant",
                        Some(1) => "ease",
                        _ => "linear",
                    },
                );
            }
            _ => (),
        }
        for (i, s) in inputs.into_iter().enumerate() {
            let Some(k) = input_key(node, tag, s, i) else {
                continue;
            };
            let linked = self.frames[level].links.contains_key(&s.address);
            if tag == "principled_bsdf" && k == "specular_tint" && s.int("type") == Some(0) {
                continue;
            }
            if !linked
                && (matches!(k.as_str(), "normal" | "tangent" | "coat_normal")
                    || (k == "vector" && (tag.ends_with("_texture") || tag == "mapping")))
            {
                continue;
            }
            if let Some(src) = self.input(level, s, depth)? {
                self.connect(src, &mut e, &k);
            }
        }
        self.root.children.push(e);
        Ok(Source::Link(format!("{name} {}", key(&port))))
    }
}
pub(super) fn compile<'a>(
    owner: Record<'a>,
    base: &Path,
    object: Option<(Record<'a>, Transform)>,
    camera: &Camera,
    settings: &Settings,
    scene: Record<'a>,
    cache: &mut Images,
) -> Res<(Shader, bool)> {
    let world = object.is_none();
    let tree = owner
        .link("nodetree")
        .filter(|_| owner.doc.version >= 500 || owner.int("use_nodes") != Some(0));
    let Some(tree) = tree else {
        if world {
            return Ok((
                Shader::emission(Vec3(
                    owner.float("horr").unwrap_or(0.),
                    owner.float("horg").unwrap_or(0.),
                    owner.float("horb").unwrap_or(0.),
                )),
                false,
            ));
        }
        let mut root = element("shader");
        let mut p = element("principled_bsdf");
        let c = rgb(owner);
        attr(&mut p, "base_color", triple([c.0, c.1, c.2]));
        attr(&mut p, "roughness", owner.float("roughness").unwrap_or(0.5));
        attr(&mut p, "metallic", owner.float("metallic").unwrap_or(0.));
        root.children.push(p);
        return Ok((Shader::compile(&root, base)?, false));
    };
    let target = if world {
        "ShaderNodeOutputWorld"
    } else {
        "ShaderNodeOutputMaterial"
    };
    let output = tree
        .list("nodes")
        .into_iter()
        .filter(|n| n.text("idname") == target)
        .max_by_key(|n| {
            (
                match n.int("custom1") {
                    Some(2) => 2,
                    Some(0) => 1,
                    _ => 0,
                },
                n.int("flag").unwrap_or(0) & 64,
            )
        })
        .ok_or_else(|| format!("missing {target}"))?;
    let mut g = Graph {
        object,
        object_dependent: false,
        camera: camera.clone(),
        scene,
        size: (settings.width, settings.height),
        material_index: owner.int("index").unwrap_or(0),
        root: element(if world { "background" } else { "shader" }),
        frames: vec![Frame::new(tree, None)],
        base: base.to_owned(),
        images: HashMap::new(),
        cache,
        count: 0,
    };
    attr(
        &mut g.root,
        "displacement_method",
        match owner.int("displacement_method") {
            Some(1) => "displacement",
            Some(2) => "both",
            _ => "bump",
        },
    );
    let mut sink = element("output");
    attr(&mut sink, "name", "output");
    for socket in output.list("inputs") {
        let port = key(&identifier(socket));
        if matches!(port.as_str(), "surface" | "volume" | "displacement")
            && g.frames[0].links.contains_key(&socket.address)
            && let Some(mut src) = g.input(0, socket, 0)?
        {
            let (_, from) = g.frames[0].links[&socket.address];
            if matches!(port.as_str(), "surface" | "volume")
                && from.text("idname") != "NodeSocketShader"
                && from.int("type") != Some(3)
            {
                let mut emit = element("emission");
                attr(&mut emit, "name", format!("implicit_{port}"));
                g.connect(src, &mut emit, "color");
                g.root.children.push(emit);
                src = Source::Link(format!("implicit_{port} emission"));
            }
            g.connect(src, &mut sink, &port);
        }
    }
    if g.root.children.is_empty() {
        return Ok((Shader::emission(ZERO), false));
    }
    Ok((
        Shader::compile_images(&g.root, base, g.images)?,
        g.object_dependent,
    ))
}
