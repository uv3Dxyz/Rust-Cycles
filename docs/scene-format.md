# Scene and output guide

The reader accepts one `<cycles>` root with nested elements and quoted attributes. Numbers may be separated by spaces or commas. A single scalar in a color or vector attribute fills all three components. XML comments and processing instructions are accepted. Use trusted scenes, since includes, OBJ files, and images can refer to local paths. The reader does not process DTDs or external entities.

## A small scene

```xml
<cycles>
  <camera width="640" height="400" position="0 1.4 -5" target="0 0.9 0" fov_degrees="35"/>
  <integrator samples="64" max_bounce="8" seed="42"/>
  <background color="0.08 0.11 0.18"/>
  <shader name="ceramic">
    <principled_bsdf name="finish" base_color="0.15 0.44 0.55" roughness="0.25"/>
    <connect from="finish bsdf" to="output surface"/>
  </shader>
  <state shader="ceramic">
    <sphere center="0 1 0" radius="1"/>
  </state>
  <mesh P="-6 0 -6  -6 0 6  6 0 6  6 0 -6" nverts="4" verts="0 1 2 3"/>
  <light light_type="area" position="-2 4 -2" direction="2 -3 2" size="2" strength="230 215 200"/>
</cycles>
```

The [room scene](../scenes/room.xml) uses conventional XML elements and nested includes. The [chess scene](../scenes/chess.xml) demonstrates convenience extensions such as `sphere`, `lathe`, `instance`, `target`, and inline material selection.

## Coordinates and geometry

- The camera looks along local +Z, with +Y up. A `transform` composes its parent's transform with an optional column-major 4×4 `matrix`, then `translate`, `rotate` and `scale`. Rotation takes degrees followed by an axis. The first transform applied to a vertex is scale.
- A `state` selects `shader`, `object`, or `interpolation="flat|smooth"` for its children. Define materials before using them. `include src="part.xml"` inherits the enclosing state. Paths are relative to the file containing the reference.
- A `mesh` uses vertex triples in `P`, polygon sizes in `nverts` and zero-based indices in `verts`. Optional `N` or `VN` supplies vertex normals. `UV` takes pairs per corner or per vertex. Polygons are triangulated as fans. Triangulate concave polygons before loading them. Set `subdivision="catmull-clark"` or `"linear"` and `levels="2"` for fixed subdivision.
- `<obj src="model.obj"/>` or `<mesh src="model.obj"/>` reads positions, texture coordinates, normals and faces with positive or negative indices. Assign a shader in XML. OBJ material libraries are ignored.
- `sphere` takes `center` and `radius`. A `lathe` revolves a sequence of radius and height pairs from `profile` around local Y. The `segments` default is 96.
- Give geometry a `name`, then use `<instance ref="name"/>` to share its local geometry. Each instance has its own transform. A sphere's center and radius belong to the original instance transform. The referenced shape is a unit sphere.
- The `motion` attribute on geometry, enclosing transforms, or a camera is a world-space translation over a normalized shutter interval. `camera_visible="false"` hides geometry on camera rays.

## Curves and displacement

Use `curve` or `hair` with `P` triples and optional `nverts` counts to specify one or more strands. `radius` accepts a single value, a root and tip pair, or a value at each control point. The basis can be `linear`, `catmull-rom` (default), or `bezier` with 3n + 1 points. `steps` sets samples per span from 1 through 64. `sides` sets the tube resolution from 3 through 128. End caps default to on. The renderer builds a triangle tube with a transported frame and UVs.

```xml
<curve basis="bezier" radius=".07 .005" steps="12" sides="8"
       P="0 0 0  .2 .5 0  -.2 1 .1  .1 1.5 .2"/>
```

By default a link to `output displacement` is interpreted as bump height. Set `displacement_method="displacement"` on the shader to move vertices, or `"both"` for geometry plus bump. A `displacement` node computes `(height - midlevel) * scale` with defaults of 0.5 and 1 for the latter two values. Optional shader attributes `midlevel` and `displacement_scale` apply an additional offset and scale to the linked result. Heights are in object units.

The renderer subdivides edges according to projected size before building the BVH. Configure `dicing_rate` in approximate pixels (default 8) and `max_dicing_level` (default 7, maximum 10) on a state or shape. Place the camera before displaced objects. Dicing uses the camera and resolution at XML load time, before CLI overrides. Each diced mesh has a one-million-triangle limit. Instances share the original displaced geometry. Discontinuous UVs or vertex normals may produce seams. See [Orbit](../scenes/orbit.xml) for a complete example.

## Cameras, lights and materials

The camera accepts `width`, `height`, `type`, `nearclip`, `farclip`, `shift_x`, and `shift_y`. Set `fov` in radians or `fov_degrees` in degrees across the shorter dimension. The default is 45 degrees. Use a parent transform or the `position`, `target` and `up` extensions. Set `aperture` to the lens radius and `focus_distance` to the focus plane distance. Projection types include `perspective`, `orthographic` with `ortho_scale`, `equirectangular`, and `fisheye`.

A `light` accepts `light_type="point|spot|sun|area"`. Use `position` and the direction in which light travels, or an enclosing transform. The default local light direction is −Z. Point and spot `strength` is RGB power divided by 4π and squared distance when sampled. Spot falloff uses `spot_angle` in radians and `spot_smooth`. Sun strength is irradiance, with optional angular diameter `angle`. Rectangular area dimensions are `size × sizeu` by `size × sizev`. The default area power is normalized by area and π. Set `normalize="false"` for radiance or `visible="true"` to show the panel on camera rays. Emissive geometry is sampled directly.

Shader nodes are linked with `<connect from="node socket" to="node socket"/>`. A lone surface node can omit the output connection. Multiple nodes require a connection to `output surface`, `output volume`, or both. The compiler resolves names before rendering and caps expanded graphs at 16 scattering lobes.

| Group | Supported nodes and properties |
| --- | --- |
| Surface | `diffuse_bsdf`, `translucent_bsdf`, `glossy_bsdf`, `anisotropic_bsdf`, `glass_bsdf`, `refraction_bsdf`, `transparent_bsdf`, `emission`, `background`, `hair_bsdf`, `principled_hair_bsdf`, `subsurface_scattering`, `metallic_bsdf`, `toon_bsdf`, `sheen_bsdf`, `velvet_bsdf`, `holdout` |
| Principled | `base_color`, `metallic`, `roughness`, `ior`, `specular_ior_level`, `transmission_weight`, `alpha`, `coat_weight`, `coat_roughness`, `coat_ior`, `coat_tint`, `specular_tint`, `sheen_weight`, `sheen_roughness`, `sheen_tint`, `emission_color`, `emission_strength` |
| Composition | `mix_closure` with `fac`, `closure1`, `closure2`, and `add_closure` with both closures |
| Textures | `checker_texture`, `noise_texture`, `wave_texture`, `voronoi_texture`, `sky_texture`, `image_texture`, `environment_texture`, `white_noise_texture`, `brick_texture`, `magic_texture`, `gradient_texture` |
| Inputs | `rgb`, `value`, `geometry`, `texture_coordinate`, `uv_map`, `light_path`, `camera_data`, `normal`, `fresnel`, `layer_weight` |
| Color | `mix_rgb`, `brightness_contrast`, `blackbody`, `wavelength`, `rgb_to_bw`, `hue_saturation`, `color_ramp`, `rgb_curves`, `gamma`, `invert`, separate and combine RGB, HSV and HSL |
| Math and vectors | `math`, `vector_math`, `float_curve`, `vector_curves`, `vector_rotate`, `vector_transform`, `mapping`, separate and combine XYZ, `normal_map`, `bump`, `displacement`, `clamp`, `map_range` |
| Media | `absorption_volume`, `scatter_volume`, basic `principled_volume`, bounded `emission`, `add_shader` and `mix_shader` |

A ramp uses groups of five numbers in `stops`, with position followed by RGBA. Supported interpolation values are `linear`, `constant` and `ease`. Curves use XY pairs in `curve0` for a float, `curve0` through `curve2` for vectors, and an additional `curve3` for the composite RGB curve. Map Range supports `linear`, `stepped`, `smoothstep` and `smootherstep`. Mapping supports point, texture, vector and normal modes through `vector_type`.

Light Path exposes camera, shadow, diffuse, glossy, singular, reflection, transmission and volume scatter flags. It also exposes ray length and bounce counters. Shadow and direct emitter evaluations use simplified path state. The [shader tests](../tests/shaders.rs) include complete examples.

Glossy and glass support GGX or Beckmann. For brushed glossy and Principled materials set `anisotropy` between −1 and 1 and `anisotropic_rotation` in turns relative to the UV tangent. Hair combines diffuse reflection, transmission and an anisotropic highlight. A material shares one shading normal. Procedural textures and sky models are approximations.

Use `subsurface_scattering` on closed solids or set `subsurface_weight` on a Principled material. The approximation traces a random walk in a bounded scattering medium. `subsurface_scale` times `subsurface_radius` controls the channel mean free paths. `subsurface_anisotropy` controls the scattering phase. Only one subsurface medium per material is supported. A transmitted ray can leave without scattering.

The world supports homogeneous media. Closed volumes can use texture-driven density and color. The active medium is the most recently entered volume, up to 16 nested boundaries. Spatial integration uses `volume_step_size` with a maximum of 4096 steps per segment.

## Texture baking

Use `--bake albedo|emission|normal|ao` with `--object N`, or call `bake(&scene, &settings, object, pass)`. The zero-based index follows scene insertion order, including area light geometry. Analytic spheres use generated spherical UVs. Meshes need non-degenerate UVs. Baking samples texel centers at shutter midpoint, keeps the first face in overlapping UVs, and leaves uncovered pixels transparent. There is no island padding. World-space normals are encoded in 0–1. Ambient occlusion uses `--samples` cosine-weighted rays per texel and treats geometry as opaque. Normal and AO maps default to linear display.

## Sampling and output

Use `--pass uv`, `--pass object` or `--pass material` for surface data. UVs are sample averages. Object and material indices are one-based from the first camera sample, with zero for a miss. Display images use false colors for indices. Layered EXR includes `UV.U`, `UV.V`, `IndexOB.X` and `IndexMA.X` as floats. `--view reinhard` applies luminance-based tone mapping before sRGB encoding.

- Integrator options include `samples`, `seed`, `max_bounce`, `min_bounce` for Russian roulette, `transparent_max_bounce`, `max_volume_bounce`, `sample_clamp_direct`, `sample_clamp_indirect`, `adaptive_threshold`, and `adaptive_min_samples`. A zero threshold disables adaptive stopping. The renderer tests estimated luminance error every four paths after the minimum.
- `caustic_photons` sets the number of photons per point light and `caustic_radius` sets the gathering radius in scene units. A point light with `use_caustics="true"` enables a default budget of one million photons per point light. This optional, biased density estimate covers perfect specular paths ending on diffuse surfaces. Object flags `is_caustics_caster` and `is_caustics_receiver` restrict participation.
- Set `transparent="true"` on the film or background to hide the world on primary rays while keeping environment lighting. Film `exposure` is a positive linear multiplier. CLI `--exposure` overrides it in stops.
- PNG and PPM use the requested display transform. Standard applies sRGB encoding, linear clamps to the output range, and filmic uses a fitted highlight curve followed by sRGB encoding. The filmic curve is independent of Blender's color configuration. Display-space depth is mapped to `1 / (1 + distance)`, and signed normals are remapped to 0–1.
- PFM and EXR preserve linear values. EXR stores uncompressed float scanlines with associated alpha. PNG uses straight alpha. `--pass all -o layers.exr` includes RGBA, Direct, Indirect, Emission, Environment, Normal, Albedo, Depth, Samples and Variance. Before denoising, combined color equals direct plus indirect plus visible emission and environment. Denoising affects only combined color.
- Textures accept `interpolation="linear|closest|cubic"` and `extension="repeat|mirror|extend|clip"`. Defaults are linear filtering and repeat. Readable formats include JPEG with the default build, non-interlaced 8-bit PNG, 8-bit P3/P6 PPM, RGB PFM, standard -Y +X RGBE HDR, and single-part RGB(A) scanline EXR with no compression, ZIP or ZIPS. JPEG, PNG and PPM decode as sRGB unless `colorspace="linear"` or `"Non-Color"` is selected. Environment maps use a Y-up latitude-longitude projection.
