use super::*;

// A tiny original fixture, generated without Blender or platform struct casts.
// Data blocks deliberately reuse the same addresses under two different mesh IDs.
fn fixture(large: bool, big: bool, ptr: usize) -> Vec<u8> {
    let num = |n: u64, width: usize| {
        if big {
            n.to_be_bytes()[8 - width..].to_vec()
        } else {
            n.to_le_bytes()[..width].to_vec()
        }
    };
    let u = |n: usize| num(n as u64, 4);
    let p = |n| num(n, ptr);
    let f = |x: f32| u(x.to_bits() as usize);
    let id = |name: &str| {
        let mut b = name.as_bytes().to_vec();
        b.resize(16, 0);
        b
    };
    let mut bytes = match (large, big, ptr) {
        (true, false, 8) => b"BLENDER17-01v0501".to_vec(),
        (false, true, 4) => b"BLENDER_V306".to_vec(),
        _ => b"BLENDER-v306".to_vec(),
    };
    type Fields<'a> = &'a [(&'a str, &'a str)];
    let defs: &[(&str, usize, Fields)] = &[
        ("int", 4, &[]),
        ("float", 4, &[]),
        ("char", 1, &[]),
        ("Raw", 1, &[("char", "data")]),
        ("ID", 16, &[("char", "name[16]")]),
        ("Scene", 16 + ptr, &[("ID", "id"), ("Object", "*camera")]),
        (
            "Object",
            32 + ptr,
            &[
                ("ID", "id"),
                ("Mesh", "*data"),
                ("int", "type"),
                ("float", "loc[3]"),
            ],
        ),
        ("Camera", 8, &[("float", "lens"), ("float", "sensor_x")]),
        (
            "Mesh",
            16 + 5 * ptr,
            &[
                ("int", "totvert"),
                ("int", "totpoly"),
                ("int", "totloop"),
                ("MVert", "*mvert"),
                ("MLoop", "*mloop"),
                ("MPoly", "*mpoly"),
                ("int", "totcol"),
                ("Material", "**mat"),
                ("AttributeStorage", "attribute_storage"),
            ],
        ),
        ("MVert", 12, &[("float", "co[3]")]),
        ("MLoop", 4, &[("int", "v")]),
        ("MPoly", 8, &[("int", "loopstart"), ("int", "totloop")]),
        ("AttributeStorage", ptr, &[("Attribute", "*dna_attributes")]),
        (
            "Attribute",
            20 + ptr,
            &[
                ("char", "name[16]"),
                ("int", "domain"),
                ("AttributeSingle", "*data"),
            ],
        ),
        ("AttributeSingle", ptr, &[("Raw", "*data")]),
        (
            "Material",
            16 + ptr,
            &[("ID", "id"), ("bNodeTree", "*nodetree")],
        ),
        ("ListBase", 2 * ptr, &[("Raw", "*first"), ("Raw", "*last")]),
        (
            "bNodeTree",
            4 * ptr,
            &[("ListBase", "nodes"), ("ListBase", "links")],
        ),
        (
            "bNode",
            32 + 3 * ptr,
            &[
                ("bNode", "*next"),
                ("char", "idname[32]"),
                ("ListBase", "inputs"),
            ],
        ),
        (
            "bNodeSocket",
            20 + ptr,
            &[
                ("char", "identifier[16]"),
                ("int", "type"),
                ("Raw", "*default_value"),
            ],
        ),
        ("bNodeSocketValueRGBA", 16, &[("float", "value[4]")]),
        (
            "bNodeLink",
            3 * ptr,
            &[
                ("bNode", "*fromnode"),
                ("bNodeSocket", "*fromsock"),
                ("bNodeSocket", "*tosock"),
            ],
        ),
    ];
    let types: Vec<_> = defs.iter().map(|d| d.0).collect();
    let mut names = vec![];
    for name in defs.iter().flat_map(|d| d.2.iter().map(|f| f.1)) {
        if !names.contains(&name) {
            names.push(name);
        }
    }
    let mut dna = b"SDNA".to_vec();
    let align = |buf: &mut Vec<u8>| buf.resize(buf.len().next_multiple_of(4), 0);
    for (tag, table) in [(b"NAME", &names), (b"TYPE", &types)] {
        dna.extend(tag);
        dna.extend(u(table.len()));
        for name in table {
            dna.extend(name.as_bytes());
            dna.push(0);
        }
        align(&mut dna);
    }
    dna.extend(b"TLEN");
    for d in defs {
        dna.extend(num(d.1 as u64, 2));
    }
    align(&mut dna);
    dna.extend(b"STRC");
    let structs = &defs[3..];
    dna.extend(u(structs.len()));
    let index = |table: &[&str], name: &str| table.iter().position(|&s| s == name).unwrap();
    for &(ty, _, fields) in structs {
        dna.extend(num(index(&types, ty) as u64, 2));
        dna.extend(num(fields.len() as u64, 2));
        for &(ty, name) in fields {
            dna.extend(num(index(&types, ty) as u64, 2));
            dna.extend(num(index(&names, name) as u64, 2));
        }
    }
    let mut block = |code: &[u8; 4], ty: &str, addr: u64, count: usize, data: Vec<u8>| {
        let schema = index(&types[3..], ty);
        bytes.extend(code);
        bytes.extend(u(if large { schema } else { data.len() }));
        bytes.extend(p(addr));
        if large {
            bytes.extend(num(data.len() as u64, 8));
            bytes.extend(num(count as u64, 8));
        } else {
            bytes.extend(u(schema));
            bytes.extend(u(count));
        }
        bytes.extend(data);
    };
    block(b"SC\0\0", "Scene", 1, 1, [id("SCStudio"), p(2)].concat());
    block(
        b"OB\0\0",
        "Object",
        2,
        1,
        [id("OBCam"), p(3), u(11), f(0.), f(0.), f(4.)].concat(),
    );
    block(b"CA\0\0", "Camera", 3, 1, [f(50.), f(36.)].concat());
    for (i, x) in [(4, -0.6), (6, 0.6)] {
        block(
            b"OB\0\0",
            "Object",
            i,
            1,
            [id("OBTri"), p(i + 1), u(1), f(0.), f(0.), f(0.)].concat(),
        );
        block(
            b"ME\0\0",
            "Mesh",
            i + 1,
            1,
            [u(3), u(1), u(3), p(10), p(11), p(12), u(1), p(13), p(0)].concat(),
        );
        let points = [x - 0.4, -0.6, 0., x + 0.4, -0.6, 0., x, 0.6, 0.];
        block(
            b"DATA",
            "MVert",
            10,
            3,
            points.into_iter().flat_map(f).collect(),
        );
        block(b"DATA", "MLoop", 11, 3, [u(0), u(1), u(2)].concat());
        block(b"DATA", "MPoly", 12, 1, [u(0), u(3)].concat());
        block(b"DATA", "Raw", 13, 1, p(20));
    }
    // Two perpendicular triangles, both flat shaded by a single face attribute.
    block(
        b"ME\0\0",
        "Mesh",
        30,
        1,
        [u(4), u(2), u(6), p(31), p(32), p(33), u(0), p(0), p(34)].concat(),
    );
    block(
        b"DATA",
        "MVert",
        31,
        4,
        [0., 0., 0., 1., 0., 0., 0., 1., 0., 0., 0., 1.]
            .into_iter()
            .flat_map(f)
            .collect(),
    );
    block(
        b"DATA",
        "MLoop",
        32,
        6,
        [0, 1, 2, 1, 0, 3].into_iter().flat_map(u).collect(),
    );
    block(b"DATA", "MPoly", 33, 2, [u(0), u(3), u(3), u(3)].concat());
    block(
        b"DATA",
        "Attribute",
        34,
        1,
        [id("sharp_face"), u(2), p(35)].concat(),
    );
    block(b"DATA", "AttributeSingle", 35, 1, p(36));
    block(b"DATA", "Raw", 36, 1, vec![1]);
    block(
        b"MA\0\0",
        "Material",
        20,
        1,
        [id("MAOrange"), p(21)].concat(),
    );
    block(
        b"DATA",
        "bNodeTree",
        21,
        1,
        [p(22), p(23), p(24), p(24)].concat(),
    );
    let node = |next, key: &str, sock| {
        let mut name = key.as_bytes().to_vec();
        name.resize(32, 0);
        [p(next), name, p(sock), p(sock)].concat()
    };
    block(
        b"DATA",
        "bNode",
        22,
        1,
        node(23, "ShaderNodeOutputMaterial", 25),
    );
    block(b"DATA", "bNode", 23, 1, node(0, "ShaderNodeEmission", 27));
    block(b"DATA", "bNodeLink", 24, 1, [p(23), p(26), p(25)].concat());
    for (addr, key, kind, value) in [
        (25, "Surface", 3, 0),
        (26, "Emission", 3, 0),
        (27, "Color", 2, 28),
    ] {
        block(
            b"DATA",
            "bNodeSocket",
            addr,
            1,
            [id(key), u(kind), p(value)].concat(),
        );
    }
    block(
        b"DATA",
        "bNodeSocketValueRGBA",
        28,
        1,
        [f(1.), f(0.5), f(0.125), f(1.)].concat(),
    );
    block(b"DNA1", "Raw", 0, 1, dna);
    block(b"ENDB", "Raw", 0, 0, vec![]);
    bytes
}
#[test]
fn shared_sharp_face_applies_to_the_whole_domain() {
    let doc = Document::parse(fixture(true, false, 8)).unwrap();
    let mesh = doc
        .records(b"ME")
        .find(|m| m.int("totpoly") == Some(2))
        .unwrap();
    let parts = mesh::read(mesh, &[]).unwrap();
    let tris = &parts[0].1.mesh.as_ref().unwrap().tris;
    assert_eq!(tris.len(), 2);
    assert!(tris.iter().all(|t| t.v.iter().all(|v| v.normal == ZERO)));
}
#[test]
fn legacy_foreign_and_extended_headers_preserve_owner_local_meshes() {
    for (ext, big, ptr) in [(false, true, 4), (false, false, 8), (true, false, 8)] {
        let doc = Document::parse(fixture(ext, big, ptr)).unwrap();
        let (scene, mut s, report) = import(
            &doc,
            Path::new("."),
            BlendOptions {
                width: Some(32),
                height: Some(32),
                scene: Some("Studio"),
                camera: Some("Cam"),
            },
        )
        .unwrap();
        assert_eq!(report.version, if ext { 501 } else { 306 });
        assert_eq!(report.scene_name, "Studio");
        assert!(report.warnings.is_empty());
        assert_eq!(scene.object_count(), 2);
        assert_eq!((s.width, s.height), (32, 32));
        s.samples = 1;
        let film = render(&scene, &s).unwrap();
        let row = &film.pixels()[16 * 32..17 * 32];
        assert_eq!(row[9].object, 1);
        assert_eq!(row[22].object, 2);
        assert_eq!(row[16].object, 0);
        assert_eq!(row[9].emission, Vec3(1., 0.5, 0.125));
        assert_eq!(row[9].material, row[22].material);
    }
}
#[test]
fn import_reports_unsupported_reachable_nodes_and_unknown_scene() {
    let mut bytes = fixture(false, false, 8);
    let marker = b"ShaderNodeEmission";
    let i = bytes
        .windows(marker.len())
        .position(|v| v == marker)
        .unwrap();
    bytes[i + 10] = b'X';
    let doc = Document::parse(bytes).unwrap();
    let err = import(&doc, Path::new("."), BlendOptions::default())
        .err()
        .unwrap();
    assert!(
        err.contains("Orange") && err.contains("ShaderNodeXmission"),
        "{err}"
    );
    let options = BlendOptions {
        scene: Some("Absent"),
        ..Default::default()
    };
    assert!(
        import(&doc, Path::new("."), options)
            .err()
            .unwrap()
            .contains("Absent")
    );
}
#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires Vulkan hardware"]
fn stored_material_links_reach_each_gpu() {
    let doc = Document::parse(fixture(true, false, 8)).unwrap();
    let opts = BlendOptions {
        width: Some(32),
        height: Some(32),
        ..Default::default()
    };
    let (scene, mut s, _) = import(&doc, Path::new("."), opts).unwrap();
    s.samples = 1;
    let devices = adapters().unwrap();
    assert!(!devices.is_empty());
    for i in 0..devices.len() {
        s.device = Device::Gpu(i);
        let film = render(&scene, &s).unwrap();
        for x in [9, 22] {
            let p = &film.pixels()[16 * 32 + x];
            assert!((p.emission - Vec3(1., 0.5, 0.125)).length() < 1e-5);
        }
    }
}
#[test]
fn rejects_broken_schema_and_incomplete_blocks() {
    let mut raw = fixture(true, false, 8);
    for len in [0, 8, 12, 16, 24, 80, raw.len() / 2, raw.len() - 33] {
        assert!(Document::parse(raw[..len].to_vec()).is_err());
    }
    let i = raw.windows(4).position(|w| w == b"STRC").unwrap();
    raw[i + 4..i + 8].fill(255);
    assert!(Document::parse(raw).is_err());
    assert!(unpack(vec![31, 139, 0, 0]).is_err());
    assert!(unpack(vec![0x28, 0xb5, 0x2f, 0xfd]).is_err());
}
#[cfg(feature = "blend-compression")]
#[test]
fn gzip_and_concatenated_zstd_frames_with_seek_table() {
    use std::io::Write;
    let raw = fixture(true, false, 8);
    let mut gzip = flate2::write::GzEncoder::new(vec![], flate2::Compression::fast());
    gzip.write_all(&raw).unwrap();
    assert_eq!(unpack(gzip.finish().unwrap()).unwrap(), raw);
    let mut stream = vec![];
    for part in raw.chunks(137) {
        stream.extend([0x28, 0xb5, 0x2f, 0xfd, 0xa0]);
        stream.extend((part.len() as u32).to_le_bytes());
        stream.extend(&(((part.len() as u32) << 3) | 1).to_le_bytes()[..3]);
        stream.extend(part);
    }
    stream.extend([0x5e, 0x2a, 0x4d, 0x18, 2, 0, 0, 0, 1, 2]);
    assert_eq!(unpack(stream).unwrap(), raw);
}

#[test]
fn incomplete_end_block_is_an_error() {
    for (ext, big, ptr) in [(false, true, 4), (false, false, 8), (true, false, 8)] {
        let mut bytes = fixture(ext, big, ptr);
        bytes.pop();
        assert!(Document::parse(bytes).is_err());
    }
}
