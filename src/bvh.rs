use crate::math::*;

#[derive(Clone, Copy, Debug)]
pub(crate) struct Bounds {
    pub lo: Vec3,
    pub hi: Vec3,
}
impl Default for Bounds {
    fn default() -> Self {
        Self {
            lo: ONE * f32::INFINITY,
            hi: ONE * f32::NEG_INFINITY,
        }
    }
}
impl Bounds {
    pub fn grow(&mut self, p: Vec3) {
        self.lo = self.lo.min(p);
        self.hi = self.hi.max(p);
    }
    fn merge(&mut self, b: Self) {
        self.lo = self.lo.min(b.lo);
        self.hi = self.hi.max(b.hi);
    }
    fn center(self) -> Vec3 {
        (self.lo + self.hi) * 0.5
    }
    fn area(self) -> f32 {
        let v = (self.hi - self.lo).max(ZERO);
        v.0 * v.1 + v.1 * v.2 + v.2 * v.0
    }
    pub fn transform(self, m: Transform, motion: Vec3) -> Self {
        let center = m.point(self.center());
        let d = (self.hi - self.lo) * 0.5;
        let r = m.x.map(f32::abs) * d.0 + m.y.map(f32::abs) * d.1 + m.z.map(f32::abs) * d.2;
        let pad = ONE * 1e-5 + (center.map(f32::abs) + r) * 1e-6;
        Self {
            lo: center - r + motion.min(ZERO) - pad,
            hi: center + r + motion.max(ZERO) + pad,
        }
    }
    #[inline]
    fn entry(self, ray: Ray, inv: Vec3, end: f32) -> f32 {
        // Non-parallel rays have finite reciprocals. Use ordered comparisons
        // in this hot loop and keep the on-plane case in parallel_entry.
        let a = (self.lo - ray.o) * inv;
        let b = (self.hi - ray.o) * inv;
        let min = |x: f32, y: f32| if x < y { x } else { y };
        let max = |x: f32, y: f32| if x > y { x } else { y };
        let near = max(
            max(ray.min, min(a.0, b.0)),
            max(min(a.1, b.1), min(a.2, b.2)),
        );
        let far = min(min(end, max(a.0, b.0)), min(max(a.1, b.1), max(a.2, b.2)));
        if far >= near { near } else { f32::INFINITY }
    }
    fn parallel_entry(self, ray: Ray, mut end: f32) -> f32 {
        let mut start = ray.min;
        for i in 0..3 {
            if ray.d[i] == 0. {
                if ray.o[i] < self.lo[i] || ray.o[i] > self.hi[i] {
                    return f32::INFINITY;
                }
                continue;
            }
            // A nonzero subnormal direction can have an infinite
            // reciprocal. Divide directly so an on-plane origin gives 0.
            let a = (self.lo[i] - ray.o[i]) / ray.d[i];
            let b = (self.hi[i] - ray.o[i]) / ray.d[i];
            start = start.max(a.min(b));
            end = end.min(a.max(b));
        }
        if end >= start { start } else { f32::INFINITY }
    }
}

struct Node {
    bounds: Bounds,
    first: usize,
    count: usize,
}
#[derive(Default)]
pub(crate) struct Bvh {
    nodes: Vec<Node>,
    order: Vec<usize>,
}
const BINS: usize = 12;
const MAX_DEPTH: usize = 48;

impl Bvh {
    /// Store nodes in depth-first order with an absolute skip address. A GPU
    /// thread can skip a whole subtree without keeping a per-ray stack.
    #[cfg(feature = "vulkan")]
    pub(crate) fn pack(&self, data: &mut Vec<u32>, addresses: &[u32]) -> u32 {
        fn append(tree: &Bvh, id: usize, data: &mut Vec<u32>, addresses: &[u32]) {
            let Node {
                bounds,
                first,
                count,
            } = tree.nodes[id];
            let start = data.len();
            // GPU traversal substitutes 1e-37 for a near-zero direction.
            // Over a ray of length 1e30 that can shift a parallel slab
            // test by up to 2e-7. Pad once here, rounded outwards even at
            // large coordinates, instead of adding margins at every visit.
            let a = bounds.lo.map(|v| (v - 3e-7).next_down());
            let b = bounds.hi.map(|v| (v + 3e-7).next_up());
            data.extend([a.0, a.1, a.2, b.0, b.1, b.2].map(f32::to_bits));
            data.extend([0, count as u32]);
            if count == 0 {
                append(tree, first, data, addresses);
                append(tree, first + 1, data, addresses);
            } else {
                data.extend(
                    tree.order[first..first + count]
                        .iter()
                        .map(|&i| addresses[i]),
                );
            }
            data[start + 6] = data.len() as u32;
        }
        if self.nodes.is_empty() {
            return 0;
        }
        let start = data.len() as u32;
        append(self, 0, data, addresses);
        start
    }
    pub fn new(bounds: &[Bounds]) -> Self {
        let mut tree = Self {
            nodes: Vec::with_capacity(bounds.len() / 2),
            order: (0..bounds.len()).collect(),
        };
        if !bounds.is_empty() {
            tree.nodes.push(Node {
                bounds: Bounds::default(),
                first: 0,
                count: bounds.len(),
            });
            tree.build(bounds, 0, 0);
        }
        tree
    }
    pub fn bounds(&self) -> Bounds {
        self.nodes[0].bounds
    }

    // Bin centroids on each axis, minimizing the expected intersection work.
    fn build(&mut self, boxes: &[Bounds], id: usize, depth: usize) {
        let Node { first, count, .. } = self.nodes[id];
        let ids = &mut self.order[first..first + count];
        let mut b = Bounds::default();
        let mut c = Bounds::default();
        for &i in ids.iter() {
            b.merge(boxes[i]);
            c.grow(boxes[i].center());
        }
        self.nodes[id].bounds = b;
        if count <= 4 || depth >= MAX_DEPTH {
            return;
        }
        let extent = c.hi - c.lo;
        let bin = |center: Vec3, axis: usize| {
            let t = (center[axis] - c.lo[axis]) / extent[axis];
            ((t * BINS as f32) as usize).min(BINS - 1)
        };
        // Build all axes together. Each primitive box and center is loaded
        // once per node even when the primitive IDs are no longer contiguous.
        let mut bins = [[(Bounds::default(), 0usize); BINS]; 3];
        for &i in ids.iter() {
            let bounds = boxes[i];
            let center = bounds.center();
            for a in 0..3 {
                if extent[a] > 0. {
                    let (bb, n) = &mut bins[a][bin(center, a)];
                    bb.merge(bounds);
                    *n += 1;
                }
            }
        }
        let mut cost = b.area() * (count - 1) as f32;
        let mut split = None;
        for (a, buckets) in bins.iter().enumerate() {
            if extent[a] <= 0. {
                continue;
            }
            let mut prefix = [0.; BINS];
            let (mut bb, mut n) = (Bounds::default(), 0);
            for (j, &(x, m)) in buckets.iter().enumerate() {
                bb.merge(x);
                n += m;
                prefix[j] = bb.area() * n as f32;
            }
            let (mut bb, mut n) = (Bounds::default(), 0);
            for j in (1..BINS).rev() {
                bb.merge(buckets[j].0);
                n += buckets[j].1;
                let candidate = prefix[j - 1] + bb.area() * n as f32;
                if candidate < cost && n > 0 && n < count {
                    cost = candidate;
                    split = Some((a, j));
                }
            }
        }
        let Some((axis, k)) = split else {
            return;
        };
        let mut mid = 0;
        for j in 0..count {
            if bin(boxes[ids[j]].center(), axis) < k {
                ids.swap(j, mid);
                mid += 1;
            }
        }
        let child = self.nodes.len();
        self.nodes[id] = Node {
            bounds: b,
            first: child,
            count: 0,
        };
        self.nodes.push(Node {
            bounds: Bounds::default(),
            first,
            count: mid,
        });
        self.nodes.push(Node {
            bounds: Bounds::default(),
            first: first + mid,
            count: count - mid,
        });
        self.build(boxes, child, depth + 1);
        self.build(boxes, child + 1, depth + 1);
    }
    pub fn closest<T>(
        &self,
        ray: Ray,
        end: f32,
        intersect: impl FnMut(usize, f32) -> Option<(f32, T)>,
    ) -> Option<(f32, T)> {
        self.walk::<false, _>(ray, end, intersect)
    }
    pub fn any(&self, ray: Ray, end: f32, mut intersect: impl FnMut(usize) -> bool) -> bool {
        self.walk::<true, _>(ray, end, |i, _| intersect(i).then_some((0., ())))
            .is_some()
    }
    fn walk<const FIRST: bool, T>(
        &self,
        ray: Ray,
        mut end: f32,
        mut intersect: impl FnMut(usize, f32) -> Option<(f32, T)>,
    ) -> Option<(f32, T)> {
        if self.nodes.is_empty() {
            return None;
        }
        let inv = ray.d.map(f32::recip);
        let finite = inv.finite();
        let entry = |b: Bounds, end| {
            if finite {
                b.entry(ray, inv, end)
            } else {
                b.parallel_entry(ray, end)
            }
        };
        let mut result = None;
        let root = entry(self.bounds(), end);
        if root >= end {
            return None;
        }
        // Descend directly into the nearer child. Only a second live
        // subtree needs stack space, and the stack is never touched for
        // a single leaf (common for small meshes and scene roots).
        let mut stack = [(0usize, 0.); MAX_DEPTH];
        let mut len = 0;
        let mut idx = 0;
        'walk: loop {
            let Node { first, count, .. } = self.nodes[idx];
            if count == 0 {
                let a = entry(self.nodes[first].bounds, end);
                let b = entry(self.nodes[first + 1].bounds, end);
                if a < end {
                    idx = first;
                    if b < end {
                        let right_first = usize::from(b < a);
                        idx += right_first;
                        stack[len] = (first + 1 - right_first, if b < a { a } else { b });
                        len += 1;
                    }
                    continue;
                }
                if b < end {
                    idx = first + 1;
                    continue;
                }
            } else {
                for &i in &self.order[first..first + count] {
                    if let Some((t, hit)) = intersect(i, end) {
                        if FIRST {
                            return Some((t, hit));
                        }
                        end = t;
                        result = Some((t, hit));
                    }
                }
            }
            while len != 0 {
                len -= 1;
                let (next, entry) = stack[len];
                if entry < end {
                    idx = next;
                    continue 'walk;
                }
            }
            return result;
        }
    }
}

#[test]
fn subnormal_direction_on_slab_boundary() {
    let b = Bounds { lo: ZERO, hi: ONE };
    let ray = Ray {
        o: Vec3(0., 0.5, -1.),
        d: Vec3(f32::from_bits(1), 0., 1.),
        min: 0.,
        time: 0.,
    };
    let tree = Bvh::new(&[b]);
    assert!(tree.any(ray, 3., |_| true));
    assert!(!tree.any(
        Ray {
            o: Vec3(-1., 0.5, -1.),
            ..ray
        },
        3.,
        |_| true
    ));
}
