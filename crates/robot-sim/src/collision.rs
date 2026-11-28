//! Narrow-phase collision for convex primitives: sphere, capsule, box and
//! cylinder, placed in the world by a rigid transform.
//!
//! Two algorithms are used, and both are standard in production physics code:
//!
//! - **Capsule and sphere pairs** use the analytic closest points of two line
//!   segments (Ericson, *Real-Time Collision Detection*, §5.1.9). A capsule is a
//!   segment swept by a radius, so the distance between two capsules is the
//!   distance between their segments minus the sum of the radii.
//! - **Every other convex pair** uses GJK (Gilbert, Johnson and Keerthi, 1988)
//!   on the Minkowski difference `A - B`. GJK gives the distance and the closest
//!   points when the shapes are apart. When they overlap, the simplex that
//!   encloses the origin seeds EPA (Expanding Polytope Algorithm, van den Bergen,
//!   2001), which returns the penetration depth and the direction of least
//!   penetration.
//!
//! Support functions are exact for all four shapes, so GJK and EPA need no shape
//! specific code. Planes are handled by [`plane_contact_points`], which reduces a
//! shape to the points that describe its contact with the plane.

/// A 3-vector in world or body coordinates.
pub type V3 = [f64; 3];

fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn scale(a: V3, s: f64) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn norm2(a: V3) -> f64 {
    dot(a, a)
}
fn norm(a: V3) -> f64 {
    norm2(a).sqrt()
}
fn normalized_or(a: V3, fallback: V3) -> V3 {
    let n = norm(a);
    if n > 1e-300 {
        scale(a, 1.0 / n)
    } else {
        fallback
    }
}

/// A row-major 3×3 rotation.
pub type Mat3 = [[f64; 3]; 3];

fn mat_vec(m: &Mat3, v: V3) -> V3 {
    [dot(m[0], v), dot(m[1], v), dot(m[2], v)]
}
fn mat_t_vec(m: &Mat3, v: V3) -> V3 {
    [
        m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2],
        m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2],
        m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2],
    ]
}

/// Vertex count at and above which the support query hill-climbs instead of
/// scanning: `mjMESH_HILLCLIMB_MIN` (`04` section 1.5).
pub const HILLCLIMB_MIN: usize = 10;

/// One face polygon of a convex hull: coplanar hull triangles merged into the
/// polygon they tile, with an outward unit normal, in the hull's own frame.
#[derive(Clone, Debug, PartialEq)]
pub struct HullPolygon {
    /// Outward unit normal in the shape frame.
    pub normal: V3,
    /// Vertex indices in order around the face boundary.
    pub vertices: Vec<usize>,
}

/// The surface structure of a convex hull, built once at model compile time
/// from the hull's triangles (`robot_model::hull::hull_faces` produces them;
/// this type deliberately takes plain index triples so this module keeps its
/// `std`-and-arrays purity contract).
///
/// It carries exactly what the two reference routines need (`04` section 1.5):
/// the vertex adjacency graph and 27-direction extreme-vertex seeds for
/// `mjc_hillclimbSupport`, and the face polygons with a vertex-to-polygon map
/// for `mjc_PlaneConvex`'s up-to-four-point incident-face manifold.
#[derive(Clone, Debug, PartialEq)]
pub struct HullTopology {
    /// Neighbours of vertex `v` are `adjacency[adjacency_start[v]..adjacency_start[v + 1]]`.
    adjacency_start: Vec<usize>,
    adjacency: Vec<usize>,
    /// Face polygons, coplanar triangles merged.
    polygons: Vec<HullPolygon>,
    /// Polygons containing vertex `v` are `polymap[polymap_start[v]..polymap_start[v + 1]]`.
    polymap_start: Vec<usize>,
    polymap: Vec<usize>,
    /// `extrema[cx*9 + cy*3 + cz]` is a vertex extreme along the direction
    /// class `c - 1` per component, the seed grid of `mjc_hillclimbSupport`
    /// (`mesh_extrema`, `04` section 1.5).
    extrema: [usize; 27],
}

/// Triangles whose normals agree to this dot product are one face.
const COPLANAR_DOT: f64 = 1.0 - 1e-8;

impl HullTopology {
    /// Builds the topology from the hull's vertices and its outward-wound
    /// triangles, or `None` when a triangle index does not address
    /// `points`. A hull whose faces do not describe its own vertices has no
    /// topology, which is the same state as a hull no triangulation could
    /// be produced for, and the support walk already falls back to the
    /// brute-force scan for it.
    #[must_use]
    pub fn try_build(points: &[V3], faces: &[[usize; 3]]) -> Option<Self> {
        let n = points.len();
        if faces.iter().flatten().any(|&i| i >= n) {
            return None;
        }
        Some(Self::build_checked(points, faces))
    }

    /// Builds the topology from the hull's vertices and its outward-wound
    /// triangles. Prefer [`Self::try_build`].
    ///
    /// # Panics
    ///
    /// Panics when a triangle index does not address `points`.
    #[must_use]
    pub fn build(points: &[V3], faces: &[[usize; 3]]) -> Self {
        Self::try_build(points, faces).expect("triangle indices address points")
    }

    fn build_checked(points: &[V3], faces: &[[usize; 3]]) -> Self {
        let n = points.len();

        // Vertex adjacency from the triangle edges, deduplicated. Diagonals of
        // merged faces stay in the graph, which only helps the walk: any
        // supergraph of the hull's edges still makes a neighbour-maximal
        // vertex globally maximal.
        let mut edges: Vec<(usize, usize)> = Vec::with_capacity(faces.len() * 6);
        for f in faces {
            for k in 0..3 {
                let (s, t) = (f[k], f[(k + 1) % 3]);
                edges.push((s, t));
                edges.push((t, s));
            }
        }
        edges.sort_unstable();
        edges.dedup();
        let mut adjacency_start = vec![0usize; n + 1];
        for &(s, _) in &edges {
            adjacency_start[s + 1] += 1;
        }
        for v in 0..n {
            adjacency_start[v + 1] += adjacency_start[v];
        }
        let adjacency: Vec<usize> = edges.iter().map(|&(_, t)| t).collect();

        // Face polygons: group triangles connected across shared edges whose
        // normals agree, then walk each group's boundary cycle.
        let normals: Vec<V3> = faces
            .iter()
            .map(|f| {
                normalized_or(
                    cross(
                        sub(points[f[1]], points[f[0]]),
                        sub(points[f[2]], points[f[0]]),
                    ),
                    [0.0, 0.0, 1.0],
                )
            })
            .collect();
        // Triangle adjacency across directed edges: the triangle owning the
        // reverse of each directed edge.
        let mut edge_owner: Vec<((usize, usize), usize)> = Vec::with_capacity(faces.len() * 3);
        for (fi, f) in faces.iter().enumerate() {
            for k in 0..3 {
                edge_owner.push(((f[k], f[(k + 1) % 3]), fi));
            }
        }
        edge_owner.sort_unstable();
        let owner_of = |edge: (usize, usize)| -> Option<usize> {
            edge_owner
                .binary_search_by(|probe| probe.0.cmp(&edge))
                .ok()
                .map(|i| edge_owner[i].1)
        };
        let mut group = vec![usize::MAX; faces.len()];
        let mut groups: Vec<Vec<usize>> = Vec::new();
        for start in 0..faces.len() {
            if group[start] != usize::MAX {
                continue;
            }
            let id = groups.len();
            let mut members = vec![start];
            group[start] = id;
            let mut cursor = 0;
            while cursor < members.len() {
                let fi = members[cursor];
                cursor += 1;
                let f = faces[fi];
                for k in 0..3 {
                    let rev = (f[(k + 1) % 3], f[k]);
                    if let Some(nb) = owner_of(rev) {
                        if group[nb] == usize::MAX && dot(normals[fi], normals[nb]) >= COPLANAR_DOT
                        {
                            group[nb] = id;
                            members.push(nb);
                        }
                    }
                }
            }
            groups.push(members);
        }
        let mut polygons: Vec<HullPolygon> = Vec::new();
        for members in &groups {
            match boundary_cycle(faces, members) {
                Some(cycle) => {
                    // Area-weighted normal of the member triangles.
                    let mut normal_sum = [0.0; 3];
                    for &fi in members {
                        let f = faces[fi];
                        let c = cross(
                            sub(points[f[1]], points[f[0]]),
                            sub(points[f[2]], points[f[0]]),
                        );
                        normal_sum = add(normal_sum, c);
                    }
                    polygons.push(HullPolygon {
                        normal: normalized_or(normal_sum, [0.0, 0.0, 1.0]),
                        vertices: cycle,
                    });
                }
                None => {
                    // The merged boundary did not close into one cycle, which a
                    // numerically clean hull never produces; keep the member
                    // triangles as their own polygons rather than guessing.
                    for &fi in members {
                        polygons.push(HullPolygon {
                            normal: normals[fi],
                            vertices: faces[fi].to_vec(),
                        });
                    }
                }
            }
        }

        // Vertex-to-polygon map, CSR like the adjacency.
        let mut pairs: Vec<(usize, usize)> = Vec::new();
        for (pi, p) in polygons.iter().enumerate() {
            for &v in &p.vertices {
                pairs.push((v, pi));
            }
        }
        pairs.sort_unstable();
        pairs.dedup();
        let mut polymap_start = vec![0usize; n + 1];
        for &(v, _) in &pairs {
            polymap_start[v + 1] += 1;
        }
        for v in 0..n {
            polymap_start[v + 1] += polymap_start[v];
        }
        let polymap: Vec<usize> = pairs.iter().map(|&(_, p)| p).collect();

        // The 27 extreme-vertex seeds, one per sign class of the query
        // direction. The all-zero class (never selected by a unit direction)
        // seeds at vertex 0.
        let mut extrema = [0usize; 27];
        for cx in 0..3usize {
            for cy in 0..3usize {
                for cz in 0..3usize {
                    let d = [cx as f64 - 1.0, cy as f64 - 1.0, cz as f64 - 1.0];
                    if d == [0.0, 0.0, 0.0] {
                        continue;
                    }
                    let mut best = 0;
                    let mut best_h = f64::NEG_INFINITY;
                    for (i, p) in points.iter().enumerate() {
                        let h = dot(*p, d);
                        if h > best_h {
                            best_h = h;
                            best = i;
                        }
                    }
                    extrema[cx * 9 + cy * 3 + cz] = best;
                }
            }
        }

        Self {
            adjacency_start,
            adjacency,
            polygons,
            polymap_start,
            polymap,
            extrema,
        }
    }

    /// Neighbours of a vertex in the hull's edge graph.
    fn neighbours(&self, v: usize) -> &[usize] {
        &self.adjacency[self.adjacency_start[v]..self.adjacency_start[v + 1]]
    }

    /// Polygons whose boundary contains a vertex.
    fn polygons_of(&self, v: usize) -> &[usize] {
        &self.polymap[self.polymap_start[v]..self.polymap_start[v + 1]]
    }

    /// The face polygons, for a caller inspecting the structure.
    #[must_use]
    pub fn polygons(&self) -> &[HullPolygon] {
        &self.polygons
    }

    /// `mjc_hillclimbSupport` (`04` section 1.5): the index of the vertex
    /// maximising `v . d`, by walking the adjacency graph from the seed grid.
    /// `d` is in the hull's own frame and need not be normalised.
    #[must_use]
    pub fn hillclimb(&self, points: &[V3], d: V3) -> usize {
        let ld = normalized_or(d, [0.0, 0.0, 1.0]);
        let class = |x: f64| -> usize { (usize::from(x > 0.4) + 1) - usize::from(x < -0.4) };
        let seed = self.extrema[class(ld[0]) * 9 + class(ld[1]) * 3 + class(ld[2])];
        let mut best = seed.min(points.len().saturating_sub(1));
        let mut best_h = dot(points[best], d);
        loop {
            let mut moved = false;
            for &nb in self.neighbours(best) {
                let h = dot(points[nb], d);
                if h > best_h {
                    best_h = h;
                    best = nb;
                    moved = true;
                }
            }
            if !moved {
                return best;
            }
        }
    }
}

/// The single boundary cycle of a set of consistently wound triangles, or
/// `None` when the boundary is not one closed cycle.
fn boundary_cycle(faces: &[[usize; 3]], members: &[usize]) -> Option<Vec<usize>> {
    // Directed edges whose reverse is not in the set are the boundary.
    let mut directed: Vec<(usize, usize)> = Vec::with_capacity(members.len() * 3);
    for &fi in members {
        let f = faces[fi];
        for k in 0..3 {
            directed.push((f[k], f[(k + 1) % 3]));
        }
    }
    directed.sort_unstable();
    let mut boundary: Vec<(usize, usize)> = Vec::new();
    for &(s, t) in &directed {
        if directed.binary_search(&(t, s)).is_err() {
            boundary.push((s, t));
        }
    }
    if boundary.is_empty() {
        return None;
    }
    // Walk the cycle by successor. Each boundary vertex must have exactly one
    // outgoing boundary edge for the walk to be well defined.
    let start = boundary[0].0;
    let mut cycle = vec![start];
    let mut current = start;
    for _ in 0..boundary.len() {
        let mut next = None;
        for &(s, t) in &boundary {
            if s == current {
                if next.is_some() {
                    return None; // branching boundary
                }
                next = Some(t);
            }
        }
        let next = next?;
        if next == start {
            return if cycle.len() == boundary.len() {
                Some(cycle)
            } else {
                None // more than one cycle
            };
        }
        cycle.push(next);
        current = next;
    }
    None
}

/// A convex primitive in its own frame. Capsules and cylinders are along Z.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Primitive<'a> {
    /// A sphere of this radius.
    Sphere {
        /// Radius in metres.
        radius: f64,
    },
    /// A capsule: the segment `[-half_height, +half_height]` on Z, swept by
    /// `radius`. Its total length is `2 * (half_height + radius)`.
    Capsule {
        /// Half the length of the core segment, metres.
        half_height: f64,
        /// Radius of the swept sphere, metres.
        radius: f64,
    },
    /// A box with these half extents.
    Box {
        /// Half extents along the local axes, metres.
        half: V3,
    },
    /// A cylinder of this radius and half height, along Z.
    Cylinder {
        /// Radius, metres.
        radius: f64,
        /// Half height, metres.
        half_height: f64,
    },
    /// A convex hull, as its own vertices in the shape frame.
    ///
    /// The vertices are **borrowed** rather than owned, so a hull costs no
    /// allocation per query and the shape stays `Copy` like every other
    /// primitive. They live with the model, which is where
    /// `specs/08-model-compilation-and-sensors.md` item 3 puts the reduction:
    /// at compile time, never at simulation time.
    ///
    /// The support function is `argmax_i (v_i . d)`. With a [`HullTopology`]
    /// attached and at least [`HILLCLIMB_MIN`] vertices it walks the hull's
    /// vertex adjacency graph from a precomputed extreme seed
    /// (`mjc_hillclimbSupport`, `04` section 1.5); below that, or without
    /// topology, it scans exhaustively (`mjc_meshSupport`), with strict `>` so
    /// the first index wins a tie. On a convex polytope a vertex that no
    /// neighbour beats is the global maximum of a linear function, so the walk
    /// returns the same answer as the scan.
    Hull {
        /// Hull vertices in the shape frame.
        points: &'a [V3],
        /// The hull's surface structure, borrowed like the vertices. `None`
        /// (a degenerate hull, or a caller that never built one) keeps the
        /// exhaustive scan and the single-point plane contact.
        topo: Option<&'a HullTopology>,
    },
}

/// The index of the hull vertex maximising `v . d`, hill-climbing when the
/// topology is present and the hull is at least [`HILLCLIMB_MIN`] vertices
/// (`mjc_hillclimbSupport`), scanning exhaustively otherwise
/// (`mjc_meshSupport`, strict `>` so the first index wins a tie).
fn hull_support_index(points: &[V3], topo: Option<&HullTopology>, d: V3) -> usize {
    if let Some(t) = topo {
        if points.len() >= HILLCLIMB_MIN {
            return t.hillclimb(points, d);
        }
    }
    let mut best = 0;
    let mut best_h = f64::NEG_INFINITY;
    for (i, v) in points.iter().enumerate() {
        let h = dot(*v, d);
        if h > best_h {
            best_h = h;
            best = i;
        }
    }
    best
}

/// A primitive placed in the world.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Placed<'a> {
    /// The shape.
    pub shape: Primitive<'a>,
    /// Rotation from the shape frame to the world.
    pub rotation: Mat3,
    /// Position of the shape frame in the world.
    pub translation: V3,
}

impl Placed<'_> {
    /// The point of the shape farthest in a direction given in the shape frame.
    fn local_support(&self, d: V3) -> V3 {
        if let Primitive::Hull { points, topo } = self.shape {
            return points[hull_support_index(points, topo, d)];
        }
        match self.shape {
            // Handled by the early return above; a hull has no closed-form
            // support, only its vertex list.
            Primitive::Hull { .. } => unreachable!("handled before this match"),
            Primitive::Sphere { radius } => scale(normalized_or(d, [1.0, 0.0, 0.0]), radius),
            Primitive::Capsule {
                half_height,
                radius,
            } => {
                let end = [
                    0.0,
                    0.0,
                    if d[2] >= 0.0 {
                        half_height
                    } else {
                        -half_height
                    },
                ];
                add(end, scale(normalized_or(d, [1.0, 0.0, 0.0]), radius))
            }
            Primitive::Box { half } => [
                if d[0] >= 0.0 { half[0] } else { -half[0] },
                if d[1] >= 0.0 { half[1] } else { -half[1] },
                if d[2] >= 0.0 { half[2] } else { -half[2] },
            ],
            Primitive::Cylinder {
                radius,
                half_height,
            } => {
                let xy = [d[0], d[1], 0.0];
                let rim = if norm2(xy) > 1e-300 {
                    scale(normalized_or(xy, [1.0, 0.0, 0.0]), radius)
                } else {
                    [0.0, 0.0, 0.0]
                };
                [
                    rim[0],
                    rim[1],
                    if d[2] >= 0.0 {
                        half_height
                    } else {
                        -half_height
                    },
                ]
            }
        }
    }

    /// The point of the shape farthest in a direction given in the world frame.
    #[must_use]
    pub fn support(&self, d_world: V3) -> V3 {
        let d_local = mat_t_vec(&self.rotation, d_world);
        add(
            mat_vec(&self.rotation, self.local_support(d_local)),
            self.translation,
        )
    }

    /// The world position of a point given in the shape frame.
    #[must_use]
    pub fn to_world(&self, p: V3) -> V3 {
        add(mat_vec(&self.rotation, p), self.translation)
    }

    /// World axis-aligned bounding box as `(centre, half_extents)`.
    ///
    /// Exact for each primitive: a sphere is its radius on every axis, a
    /// capsule the box of its swept segment, a box the absolute row sums of its
    /// rotation times its half extents, and a cylinder its rim circle swept
    /// along its axis.
    ///
    /// This and [`Placed::bounding_sphere`] are the two cheap rejection tests
    /// the example's broad phase runs before any narrow-phase call
    /// (`mj_filterSphere` and `filterBox`, 03 sections 2.2 and 2.4). Appendix D
    /// M-15 records that neither existed on the pipeline: every shape pair went
    /// straight to a full GJK query, and `bounding_sphere` was written but
    /// called from nowhere in the workspace.
    #[must_use]
    pub fn world_aabb(&self) -> (V3, V3) {
        let r = &self.rotation;
        // Column j of the rotation is shape axis j in world.
        let axis_abs = |k: usize| [r[0][k].abs(), r[1][k].abs(), r[2][k].abs()];
        match self.shape {
            // Exact: a hull's extent is the box of its own world vertices, and
            // every vertex is extreme in some direction so none can be skipped.
            Primitive::Hull { points, .. } => {
                let mut lo = [f64::INFINITY; 3];
                let mut hi = [f64::NEG_INFINITY; 3];
                for v in points {
                    let w = self.to_world(*v);
                    for k in 0..3 {
                        lo[k] = lo[k].min(w[k]);
                        hi[k] = hi[k].max(w[k]);
                    }
                }
                let centre = [
                    0.5 * (lo[0] + hi[0]),
                    0.5 * (lo[1] + hi[1]),
                    0.5 * (lo[2] + hi[2]),
                ];
                (
                    centre,
                    [
                        0.5 * (hi[0] - lo[0]),
                        0.5 * (hi[1] - lo[1]),
                        0.5 * (hi[2] - lo[2]),
                    ],
                )
            }
            Primitive::Sphere { radius } => (self.translation, [radius, radius, radius]),
            Primitive::Capsule {
                half_height,
                radius,
            } => {
                let up = axis_abs(2);
                (
                    self.translation,
                    [
                        up[0] * half_height + radius,
                        up[1] * half_height + radius,
                        up[2] * half_height + radius,
                    ],
                )
            }
            Primitive::Box { half } => {
                let (ax, ay, az) = (axis_abs(0), axis_abs(1), axis_abs(2));
                (
                    self.translation,
                    [
                        ax[0] * half[0] + ay[0] * half[1] + az[0] * half[2],
                        ax[1] * half[0] + ay[1] * half[1] + az[1] * half[2],
                        ax[2] * half[0] + ay[2] * half[1] + az[2] * half[2],
                    ],
                )
            }
            Primitive::Cylinder {
                radius,
                half_height,
            } => {
                // The extent along world axis i is |n_z,i| * h plus the radius
                // of the rim projected onto that axis, which is
                // r * sqrt(1 - n_z,i^2).
                let up = axis_abs(2);
                let half = |i: usize| {
                    let c = up[i].min(1.0);
                    up[i] * half_height + radius * (1.0 - c * c).max(0.0).sqrt()
                };
                (self.translation, [half(0), half(1), half(2)])
            }
        }
    }

    /// A bounding sphere `(centre, radius)` in the world.
    #[must_use]
    pub fn bounding_sphere(&self) -> (V3, f64) {
        if let Primitive::Hull { points, .. } = self.shape {
            // Centred on the shape origin, as every other primitive's bounding
            // sphere is, with the radius of the farthest vertex. A tighter
            // sphere exists but would move the centre, and the broad phase
            // compares centre distances.
            let mut r2 = 0.0f64;
            for v in points {
                r2 = r2.max(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
            }
            return (self.translation, r2.sqrt());
        }
        let r = match self.shape {
            Primitive::Hull { .. } => unreachable!("handled before this match"),
            Primitive::Sphere { radius } => radius,
            Primitive::Capsule {
                half_height,
                radius,
            } => half_height + radius,
            Primitive::Box { half } => norm(half),
            Primitive::Cylinder {
                radius,
                half_height,
            } => (radius * radius + half_height * half_height).sqrt(),
        };
        (self.translation, r)
    }
}

/// `mj_filterSphere` of 03 section 2.4, bounding-sphere form: `true` when the
/// two shapes are far enough apart that no contact within `margin` is possible.
///
/// The cheapest useful rejection, and exact for spheres.
#[must_use]
pub fn spheres_apart(a: &Placed, b: &Placed, margin: f64) -> bool {
    let (ca, ra) = a.bounding_sphere();
    let (cb, rb) = b.bounding_sphere();
    let bound = ra + rb + margin;
    norm2(sub(cb, ca)) > bound * bound
}

/// `filterBox` of 03 section 2.2: `true` when the world axis-aligned bounding
/// boxes are separated on some axis. Touching counts as overlapping, as the
/// example's strict comparison does.
#[must_use]
pub fn aabbs_apart(a: &Placed, b: &Placed, margin: f64) -> bool {
    let (c1, h1) = a.world_aabb();
    let (c2, h2) = b.world_aabb();
    (0..3).any(|k| c1[k] + h1[k] + margin < c2[k] - h2[k] || c2[k] + h2[k] + margin < c1[k] - h1[k])
}

/// The result of a narrow-phase test between two convex shapes.
///
/// The two witness points are kept as they were found, one per surface, and
/// the **contact position** of the reference formulation is their midpoint:
/// [`Self::point`]. See that method for why the midpoint and not a witness.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Contact {
    /// Penetration depth, metres. Zero when the shapes are apart.
    pub depth: f64,
    /// Unit direction in which shape `a` must move to separate from `b`.
    pub normal: V3,
    /// Witness point on shape `a`'s surface, world frame.
    ///
    /// This is a witness, not the contact position: a constraint row goes at
    /// [`Self::point`]. Kept because a consumer that wants to know where each
    /// surface was touched cannot recover it from the midpoint alone.
    pub point_a: V3,
    /// Witness point on shape `b`'s surface, world frame. See [`Self::point_a`].
    pub point_b: V3,
}

impl Contact {
    /// The contact position: the **midpoint of the two witnesses**,
    /// `0.5 (point_a + point_b)`.
    ///
    /// This is the reference formulation's convention, in both of the places
    /// it states one: `docs/example-system-specs/04` describes a primitive
    /// contact's "world position `pos` (midway between the two surfaces)", and
    /// `docs/example-system-specs/05` writes `con[i].pos = 0.5*(x1_i + x2_i)`
    /// for the convex-convex path, calling it "the midpoint of the witnesses".
    /// `crate::contact::plane_sphere_contact` already computed it this way.
    ///
    /// # Why this is the method every row builder must call
    ///
    /// Appendix D **M-29** (`specs/appendix-d-mathematical-challenges.md`)
    /// records that `World::build_rows` applied its rows at a *witness* —
    /// `point_a` for a shape pair, the shape's own surface for a ground contact
    /// — and the witnesses are `depth` apart. A point of application that sits
    /// on one surface rather than between them is not a smaller version of the
    /// example's contact, it is a different one: it moves the row's lever arms
    /// about each body's centre of mass by `depth/2`, which made a two-entity
    /// contact depend on which shape the pair loop visited first (measured at
    /// 8.546e-4 after one step at 5 mm of penetration, first order in the
    /// depth, under both solvers) and biased every ground row this crate has
    /// ever measured by `depth/2` in a direction nothing cancelled. Under
    /// section 1.0.2 of that appendix the example's convention governs and ours
    /// is overwritten, so the midpoint lives on the type: a `Contact` *is* the
    /// example's contact, and no consumer has to remember to average.
    ///
    /// `depth` is unchanged by this and still means the overlap of the two
    /// surfaces, which is the distance between the witnesses.
    #[must_use]
    pub fn point(&self) -> V3 {
        scale(add(self.point_a, self.point_b), 0.5)
    }
}

/// Result of a narrow-phase query that found the shapes apart.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Proximity {
    /// The shapes are separated by `distance` (metres, positive).
    Apart {
        /// Gap between the surfaces, metres.
        distance: f64,
        /// Closest point on `a`, world frame.
        point_a: V3,
        /// Closest point on `b`, world frame.
        point_b: V3,
        /// Unit direction from `b` toward `a`.
        normal: V3,
    },
    /// The shapes overlap.
    Overlap(Contact),
}

#[derive(Clone, Copy, Debug)]
struct Vertex {
    /// Minkowski difference point `a_point - b_point`.
    w: V3,
    a: V3,
    b: V3,
}

fn msupport(a: &Placed, b: &Placed, d: V3) -> Vertex {
    let pa = a.support(d);
    let pb = b.support(scale(d, -1.0));
    Vertex {
        w: sub(pa, pb),
        a: pa,
        b: pb,
    }
}

/// Closest point to the origin of triangle `(a, b, c)`, as barycentric weights
/// `(u, v, w)` of the vertices (Ericson §5.1.5, with `p` the origin).
fn closest_point_triangle_origin(a: V3, b: V3, c: V3) -> [f64; 3] {
    let p = [0.0; 3];
    let ab = sub(b, a);
    let ac = sub(c, a);
    let ap = sub(p, a);
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return [1.0, 0.0, 0.0];
    }
    let bp = sub(p, b);
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return [0.0, 1.0, 0.0];
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return [1.0 - v, v, 0.0];
    }
    let cp = sub(p, c);
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return [0.0, 0.0, 1.0];
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return [1.0 - w, 0.0, w];
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return [0.0, 1.0 - w, w];
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    [1.0 - v - w, v, w]
}

// ---------------------------------------------------------------------------
// Signed-volume subdistance (Montanari, Petrinic and Barbieri 2017), as
// specified in `docs/example-system-specs/05_collision_convex_gjk_epa.md`
// section 5.4.
//
// This replaces the Ericson closest-feature region tests the simplex reduction
// used before, and the reason is structural rather than a matter of accuracy.
// The expanding-polytope algorithm is only defined when the origin lies
// strictly inside the polytope it expands, and the example never has to check
// that: its GJK signals penetration exactly when this routine returns four
// non-zero barycentric weights, and four non-zero weights *are* strict
// enclosure. Appendix D entries M-05 and M-06 record the alternative --
// region tests give a correct closest feature but no such invariant, and
// building the polytope constructions of section 6.1 on top of them trades a
// false overlap for a missed one and back.
// ---------------------------------------------------------------------------

/// `sameSign2` of section 5.4: `1` when both arguments are positive, `-1` when
/// both are negative, `0` otherwise. Zero counts as "not the same sign", which
/// is what makes the enclosure test strict.
fn same_sign2(a: f64, b: f64) -> i32 {
    if a > 0.0 && b > 0.0 {
        1
    } else if a < 0.0 && b < 0.0 {
        -1
    } else {
        0
    }
}

/// `det3` of section 5.4, in the example's term order.
fn det3(a: V3, b: V3, c: V3) -> f64 {
    a[0] * (b[1] * c[2] - b[2] * c[1])
        + a[1] * (b[2] * c[0] - b[0] * c[2])
        + a[2] * (b[0] * c[1] - b[1] * c[0])
}

/// `projectOriginLine` of section 5.4.
fn project_origin_line(s1: V3, s2: V3) -> V3 {
    let diff = sub(s2, s1);
    let dd = dot(diff, diff);
    let scl = if dd > 0.0 { -(dot(s2, diff) / dd) } else { 0.0 };
    add(s2, scale(diff, scl))
}

/// `projectOriginPlane` of section 5.4: the origin's projection onto the plane
/// through three points, with the example's three attempts for robustness.
/// `None` corresponds to the example's non-zero return, meaning the points are
/// collinear.
fn project_origin_plane(v1: V3, v2: V3, v3: V3) -> Option<V3> {
    let d21 = sub(v2, v1);
    let d31 = sub(v3, v1);
    let d32 = sub(v3, v2);

    let n = cross(d32, d21);
    let nv = dot(n, v2);
    let nn = dot(n, n);
    if nn == 0.0 {
        return None;
    }
    if nv != 0.0 && nn > 1e-15 {
        return Some(scale(n, nv / nn));
    }

    let n = cross(d21, d31);
    let nv = dot(n, v1);
    let nn = dot(n, n);
    if nn == 0.0 {
        return None;
    }
    if nv != 0.0 && nn > 1e-15 {
        return Some(scale(n, nv / nn));
    }

    let n = cross(d31, d32);
    let nv = dot(n, v3);
    let nn = dot(n, n);
    if nn == 0.0 {
        return None;
    }
    Some(scale(n, nv / nn))
}

/// `S1D` of section 5.4: barycentric weights of the origin's closest point on
/// the segment `s1..s2`.
fn s1d(s1: V3, s2: V3) -> [f64; 2] {
    let p_o = project_origin_line(s1, s2);
    let mut idx = 0usize;
    let mut mu_max = s1[0] - s2[0];
    if (s1[1] - s2[1]).abs() >= mu_max.abs() {
        idx = 1;
        mu_max = s1[1] - s2[1];
    }
    if (s1[2] - s2[2]).abs() >= mu_max.abs() {
        idx = 2;
        mu_max = s1[2] - s2[2];
    }
    let c1 = p_o[idx] - s2[idx];
    let c2 = s1[idx] - p_o[idx];
    if same_sign2(mu_max, c1) != 0 && same_sign2(mu_max, c2) != 0 {
        [c1 / mu_max, c2 / mu_max]
    } else {
        // Outside the segment: the example always takes `s2`, the newest
        // vertex in GJK ordering.
        [0.0, 1.0]
    }
}

/// `S2D` of section 5.4: barycentric weights over the triangle `s1, s2, s3`.
fn s2d(s1: V3, s2: V3, s3: V3) -> [f64; 3] {
    let Some(p_o) = project_origin_plane(s1, s2, s3) else {
        let l = s1d(s1, s2);
        return [l[0], l[1], 0.0];
    };

    // Exact term order from section 5.4.
    let m14 = s2[1] * s3[2] - s2[2] * s3[1] - s1[1] * s3[2] + s1[2] * s3[1] + s1[1] * s2[2]
        - s1[2] * s2[1];
    let m24 = s2[0] * s3[2] - s2[2] * s3[0] - s1[0] * s3[2] + s1[2] * s3[0] + s1[0] * s2[2]
        - s1[2] * s2[0];
    let m34 = s2[0] * s3[1] - s2[1] * s3[0] - s1[0] * s3[1] + s1[1] * s3[0] + s1[0] * s2[1]
        - s1[1] * s2[0];

    // Drop the axis whose minor is largest, keeping the best-conditioned
    // two-dimensional projection.
    let (ax, ay, m_max) = if m14.abs() >= m24.abs() && m14.abs() >= m34.abs() {
        (1usize, 2usize, m14)
    } else if m24.abs() >= m34.abs() {
        (0usize, 2usize, m24)
    } else {
        (0usize, 1usize, m34)
    };

    let p = [p_o[ax], p_o[ay]];
    let a = [s1[ax], s1[ay]];
    let bb = [s2[ax], s2[ay]];
    let c = [s3[ax], s3[ay]];

    let c31 = p[0] * bb[1] + p[1] * c[0] + bb[0] * c[1] - p[0] * c[1] - p[1] * bb[0] - c[0] * bb[1];
    let c32 = p[0] * c[1] + p[1] * a[0] + c[0] * a[1] - p[0] * a[1] - p[1] * c[0] - a[0] * c[1];
    let c33 = p[0] * a[1] + p[1] * bb[0] + a[0] * bb[1] - p[0] * bb[1] - p[1] * a[0] - bb[0] * a[1];

    let comp = [
        same_sign2(m_max, c31),
        same_sign2(m_max, c32),
        same_sign2(m_max, c33),
    ];
    if comp.iter().all(|c| *c != 0) {
        return [c31 / m_max, c32 / m_max, c33 / m_max];
    }

    // Fall back to the edges, in the example's order, with the first candidate
    // taken unconditionally and the rest on a strict improvement.
    let mut best = [0.0; 3];
    let mut dmin = f64::INFINITY;
    let mut consider = |l: [f64; 2], p1: V3, p2: V3, slot: [usize; 2]| {
        let x = add(scale(p1, l[0]), scale(p2, l[1]));
        let d = norm2(x);
        if d < dmin {
            dmin = d;
            best = [0.0; 3];
            best[slot[0]] = l[0];
            best[slot[1]] = l[1];
        }
    };
    if comp[0] == 0 {
        consider(s1d(s2, s3), s2, s3, [1, 2]);
    }
    if comp[1] == 0 {
        consider(s1d(s1, s3), s1, s3, [0, 2]);
    }
    if comp[2] == 0 {
        consider(s1d(s1, s2), s1, s2, [0, 1]);
    }
    best
}

/// `S3D` of section 5.4: barycentric weights over the tetrahedron.
///
/// All four weights come back non-zero exactly when the origin is strictly
/// inside, which is the invariant the expansion depends on.
fn s3d(s1: V3, s2: V3, s3: V3, s4: V3) -> [f64; 4] {
    let c41 = -det3(s2, s3, s4);
    let c42 = det3(s1, s3, s4);
    let c43 = -det3(s1, s2, s4);
    let c44 = det3(s1, s2, s3);
    let m_det = c41 + c42 + c43 + c44;
    let cs = [c41, c42, c43, c44];
    let comp = [
        same_sign2(m_det, c41),
        same_sign2(m_det, c42),
        same_sign2(m_det, c43),
        same_sign2(m_det, c44),
    ];
    if comp.iter().all(|c| *c != 0) {
        return [cs[0] / m_det, cs[1] / m_det, cs[2] / m_det, cs[3] / m_det];
    }

    let mut best = [0.0; 4];
    let mut dmin = f64::INFINITY;
    let mut consider = |l: [f64; 3], p: [V3; 3], slot: [usize; 3]| {
        let x = add(add(scale(p[0], l[0]), scale(p[1], l[1])), scale(p[2], l[2]));
        let d = norm2(x);
        if d < dmin {
            dmin = d;
            best = [0.0; 4];
            best[slot[0]] = l[0];
            best[slot[1]] = l[1];
            best[slot[2]] = l[2];
        }
    };
    if comp[0] == 0 {
        consider(s2d(s2, s3, s4), [s2, s3, s4], [1, 2, 3]);
    }
    if comp[1] == 0 {
        consider(s2d(s1, s3, s4), [s1, s3, s4], [0, 2, 3]);
    }
    if comp[2] == 0 {
        consider(s2d(s1, s2, s4), [s1, s2, s4], [0, 1, 3]);
    }
    if comp[3] == 0 {
        consider(s2d(s1, s2, s3), [s1, s2, s3], [0, 1, 2]);
    }
    best
}

/// `subdistance` of section 5.4: barycentric weights of the origin's closest
/// point on a simplex of one to four Minkowski-difference points.
fn subdistance(simplex: &[Vertex]) -> [f64; 4] {
    let mut lambda = [0.0; 4];
    match simplex.len() {
        4 => s3d(simplex[0].w, simplex[1].w, simplex[2].w, simplex[3].w),
        3 => {
            let l = s2d(simplex[0].w, simplex[1].w, simplex[2].w);
            lambda[..3].copy_from_slice(&l);
            lambda
        }
        2 => {
            let l = s1d(simplex[0].w, simplex[1].w);
            lambda[..2].copy_from_slice(&l);
            lambda
        }
        _ => {
            lambda[0] = 1.0;
            lambda
        }
    }
}

/// `sameSide(p0, p1, p2, p3)` of 05 section 6.1: whether `p3` and the origin
/// lie strictly on the same side of the plane through `p0, p1, p2`.
fn same_side(p0: V3, p1: V3, p2: V3, p3: V3) -> bool {
    let n = cross(sub(p1, p0), sub(p2, p0));
    let d1 = dot(n, sub(p3, p0));
    let d2 = dot(n, scale(p0, -1.0));
    (d1 > 0.0 && d2 > 0.0) || (d1 < 0.0 && d2 < 0.0)
}

/// `testTetra` of 05 section 6.1: whether the tetrahedron strictly contains the
/// origin.
fn test_tetra(p: [V3; 4]) -> bool {
    same_side(p[0], p[1], p[2], p[3])
        && same_side(p[1], p[2], p[3], p[0])
        && same_side(p[2], p[3], p[0], p[1])
        && same_side(p[3], p[0], p[1], p[2])
}

/// `rayTriangle` of 05 section 6.1: whether the segment `v1..v2` passes through
/// the triangle `v3, v4, v5`, by the sign agreement of three signed volumes.
fn ray_triangle(v1: V3, v2: V3, v3: V3, v4: V3, v5: V3) -> bool {
    let d12 = sub(v2, v1);
    let d13 = sub(v3, v1);
    let d14 = sub(v4, v1);
    let d15 = sub(v5, v1);
    let vol1 = det3(d13, d14, d12);
    let vol2 = det3(d14, d15, d12);
    let vol3 = det3(d15, d13, d12);
    let all_pos = vol1 >= 0.0 && vol2 >= 0.0 && vol3 >= 0.0;
    let all_neg = vol1 <= 0.0 && vol2 <= 0.0 && vol3 <= 0.0;
    all_pos || all_neg
}

/// Rodrigues rotation of `v` by 120 degrees about the unit axis `u`
/// (`rotmat` of 05 section 6.1, with the example's own sine and cosine).
fn rotate_120(u: V3, v: V3) -> V3 {
    const S: f64 = 0.866_025_403_78;
    const C: f64 = -0.5;
    // v*c + (u x v)*s + u*(u.v)*(1-c)
    let uxv = cross(u, v);
    let ud = dot(u, v);
    add(add(scale(v, C), scale(uxv, S)), scale(u, ud * (1.0 - C)))
}

/// The initial polytope for the expansion: its vertices and the index triples
/// of its faces, from 05 section 6.1.
///
/// Two constructions, as the example has them. A four-vertex simplex gives a
/// tetrahedron directly (`polytope4`); a three-vertex one gives a **five-vertex
/// hexahedron** (`polytope3`), taking support points on both sides of the
/// triangle. The hexahedron is not an optimisation: when the triangle's plane
/// passes through the origin, no tetrahedron on those three vertices plus one
/// more can strictly contain the origin without being degenerate, which is why
/// an earlier "grow to four affinely independent points" step could not
/// establish the invariant whatever its tolerances (Appendix D section 1.5.1).
fn build_polytope(
    a: &Placed,
    b: &Placed,
    simplex: &[Vertex],
    gjk_distance: f64,
) -> Option<(Vec<Vertex>, Vec<[usize; 3]>)> {
    match simplex.len() {
        4 => {
            let w = [simplex[0].w, simplex[1].w, simplex[2].w, simplex[3].w];
            if test_tetra(w) {
                return Some((
                    simplex.to_vec(),
                    vec![[0, 1, 2], [0, 3, 1], [0, 2, 3], [3, 2, 1]],
                ));
            }
            // "replaceSimplex3": fall back to the triangle construction on one
            // of the faces.
            for skip in 0..4 {
                let face: Vec<Vertex> = (0..4).filter(|&i| i != skip).map(|i| simplex[i]).collect();
                if let Some(built) = build_polytope(a, b, &face, gjk_distance) {
                    return Some(built);
                }
            }
            None
        }
        3 => {
            let (v1, v2, v3) = (simplex[0].w, simplex[1].w, simplex[2].w);
            let n = cross(sub(v2, v1), sub(v3, v1));
            let n_norm = norm(n);
            if n_norm <= 1e-300 || !n_norm.is_finite() {
                // "P3_BAD_NORMAL": the three points are collinear.
                return None;
            }
            let dir = scale(n, 1.0 / n_norm);
            let v5 = msupport(a, b, scale(dir, -1.0));
            let v4 = msupport(a, b, dir);
            // "P3_ORIGIN_ON_FACE": neither support point may lie in the
            // triangle's own plane, or the hexahedron has no volume on that
            // side.
            const MIN_EPA_TOL: f64 = 1e-12;
            if dot(dir, sub(v4.w, v1)) < MIN_EPA_TOL
                || dot(scale(dir, -1.0), sub(v5.w, v1)) < MIN_EPA_TOL
            {
                return None;
            }
            // "P3_MISSING_ORIGIN", guarded by the example with
            // `dist[0] > 10*mjMINVAL`. That guard is load-bearing: when the
            // origin lies on the triangle it is on the shared face of both
            // half-tetrahedra, so neither `testTetra` can pass, and applying
            // the test unconditionally rejects every such overlap. The
            // hexahedron does contain the origin in that case.
            if gjk_distance > 10.0 * 1e-15
                && !test_tetra([v1, v2, v3, v4.w])
                && !test_tetra([v1, v2, v3, v5.w])
            {
                return None;
            }
            // Insertion order follows the example: v5 at index 3, v4 at 4.
            let verts = vec![simplex[0], simplex[1], simplex[2], v5, v4];
            let faces = vec![
                [4, 0, 1],
                [4, 2, 0],
                [4, 1, 2],
                [3, 1, 0],
                [3, 0, 2],
                [3, 2, 1],
            ];
            Some((verts, faces))
        }
        2 => {
            // polytope2: a segment. Three support points taken at 120 degrees
            // around the segment direction give a hexahedron over five
            // vertices.
            //
            // This case is not an exotic one, which is why leaving it out was a
            // real gap rather than a documented limitation. A head-on
            // collision between two convex shapes -- two spheres on a line,
            // the most ordinary contact there is -- reduces the simplex to
            // exactly two points straddling the origin, and the randomised
            // capsule fuzz never produces it because random orientations are
            // never collinear. It was the deterministic narrow-phase oracle
            // added for Appendix D M-20 that surfaced it, on its very first
            // sample.
            let (v1, v2) = (simplex[0].w, simplex[1].w);
            let diff = sub(v2, v1);
            let dn = norm(diff);
            if dn <= 1e-300 {
                return None;
            }
            let u = scale(diff, 1.0 / dn);
            // The coordinate axis least aligned with the segment, so the first
            // probe direction is well conditioned.
            let axis = {
                let mut k = 0;
                for i in 1..3 {
                    if diff[i].abs() < diff[k].abs() {
                        k = i;
                    }
                }
                let mut e = [0.0; 3];
                e[k] = 1.0;
                e
            };
            let d1 = cross(axis, diff);
            if norm2(d1) <= 1e-300 {
                return None;
            }
            let d2 = rotate_120(u, d1);
            let d3 = rotate_120(u, d2);
            let v3 = msupport(a, b, d1);
            let v4 = msupport(a, b, d2);
            let v5 = msupport(a, b, d3);
            // "P2_NONCONVEX": the segment must pass through the triangle the
            // three probes span, or the hexahedron does not contain the origin.
            if !ray_triangle(v1, v2, v3.w, v4.w, v5.w) {
                return None;
            }
            let verts = vec![simplex[0], simplex[1], v3, v4, v5];
            let faces = vec![
                [0, 2, 3],
                [0, 4, 2],
                [0, 3, 4],
                [1, 3, 2],
                [1, 2, 4],
                [1, 4, 3],
            ];
            Some((verts, faces))
        }
        _ => None,
    }
}

/// EPA: expands the polytope around the origin until it reaches the Minkowski
/// boundary, and returns the closest face's depth and normal.
///
/// Returns `None` when the polytope degenerates: a face's plane strictly
/// outside the origin, a horizon that does not close, or the iteration budget
/// exhausted with the bound gap still open. The example reports no contact in
/// each of those cases rather than a fabricated one (`face = NULL` gives
/// `nx = 0`), and so does this. Appendix D M-05 records the previous
/// behaviour: a fixed iteration count, the result overwritten each pass, and
/// `depth.max(0.0)` turning a failure into a zero depth with an arbitrary
/// normal and no diagnostic.
fn epa(
    a: &Placed,
    b: &Placed,
    initial: Vec<Vertex>,
    initial_faces: &[[usize; 3]],
    ccd: crate::options::CcdConfig,
) -> Option<Contact> {
    let mut verts: Vec<Vertex> = initial;
    // A face is (indices, outward unit normal, distance from origin). The origin
    // may lie on a face of the starting tetrahedron, so faces are oriented with
    // respect to an interior point (the tetrahedron's centroid), not the origin.
    let interior = scale(
        verts.iter().fold([0.0; 3], |acc, v| add(acc, v.w)),
        1.0 / verts.len() as f64,
    );
    let make_face = |verts: &[Vertex], i: usize, j: usize, k: usize| -> ([usize; 3], V3, f64) {
        let mut n = normalized_or(
            cross(sub(verts[j].w, verts[i].w), sub(verts[k].w, verts[i].w)),
            [0.0, 0.0, 1.0],
        );
        // Keep the winding consistent with the normal: a flipped face is
        // traversed the other way, so horizon edges of neighbours cancel.
        if dot(n, sub(verts[i].w, interior)) < 0.0 {
            n = scale(n, -1.0);
            let d = dot(n, verts[i].w).abs();
            return ([i, k, j], n, d);
        }
        // The distance is the magnitude of the origin's projection onto the
        // face plane, as the example's `face.dist2 = |face.v|^2` is. The
        // direction lives in the outward normal, which the centroid test above
        // fixes, so the distance itself is never negative. Taking it signed
        // instead -- which an earlier version did -- makes a face plane that
        // happens to fall on the far side of the origin look closer than every
        // real face, and the expansion then measures a depth in the wrong
        // direction. That state is reachable because the initial face set of
        // the triangle construction is not guaranteed to be exactly the convex
        // hull; the horizon expansion repairs it, given a usable distance.
        let d = dot(n, verts[i].w).abs();
        ([i, j, k], n, d)
    };
    let mut faces: Vec<([usize; 3], V3, f64)> = Vec::new();
    for &[i, j, k] in initial_faces {
        faces.push(make_face(&verts, i, j, k));
    }
    let mut result_normal = [0.0, 0.0, 1.0];
    let mut result_depth = 0.0;
    let mut result_points = (verts[0].a, verts[0].b);
    // The example's stopping rule (05 section 6.3): `lower` is the distance to
    // the closest face, a lower bound on the penetration depth, and `upper` the
    // best bound the support points have given. Stopping on the gap yields a
    // measured accuracy rather than an unquantified one.
    let mut upper = f64::INFINITY;
    let mut converged = false;
    let mut horizon: Vec<(usize, usize)> = Vec::new();
    let mut visible: Vec<usize> = Vec::new();
    for _ in 0..ccd.iterations {
        let (fi, _) = faces
            .iter()
            .enumerate()
            .min_by(|x, y| x.1 .2.total_cmp(&y.1 .2))
            .expect("the polytope always has faces");
        let (idx, n, dist) = faces[fi];
        // A negative distance means the origin is outside this face's plane, so
        // the polytope does not contain it and the expansion has no direction
        // to measure a depth along. Zero is allowed: the face passes through
        // the origin and growing it is exactly what the expansion does next.
        if !dist.is_finite() {
            return None;
        }
        let w = msupport(a, b, n);
        let upper_k = dot(w.w, n);
        if upper_k < upper {
            upper = upper_k;
        }
        result_normal = n;
        result_depth = dist;
        let on_boundary = upper - dist < ccd.tolerance * (1.0 + dist);
        // Barycentric point of the origin's projection on the face, for the
        // contact points.
        let proj = scale(n, dist);
        let bary = closest_point_triangle_origin(
            sub(verts[idx[0]].w, proj),
            sub(verts[idx[1]].w, proj),
            sub(verts[idx[2]].w, proj),
        );
        result_points = (
            (0..3).fold([0.0; 3], |acc, i| add(acc, scale(verts[idx[i]].a, bary[i]))),
            (0..3).fold([0.0; 3], |acc, i| add(acc, scale(verts[idx[i]].b, bary[i]))),
        );
        if on_boundary {
            converged = true;
            break;
        }
        // Remove the faces the new support point can see; the horizon edges of
        // the removed region connect to it.
        //
        // The two scratch buffers live outside the loop and are cleared rather
        // than reallocated. That is not micro-optimisation: draining the face
        // list into a freshly allocated one each pass costs an allocation and a
        // full copy per iteration, and with the face count growing as the
        // polytope refines, a collapsing G1 spent minutes in the allocator.
        let new_index = verts.len();
        verts.push(w);
        horizon.clear();
        visible.clear();
        for (i, (_, fnrm, fd)) in faces.iter().enumerate() {
            if dot(*fnrm, w.w) - *fd > 1e-12 {
                visible.push(i);
            }
        }
        if visible.is_empty() {
            // No face can see the new support point, so the polytope already
            // reaches the Minkowski boundary in this direction. This is
            // convergence, not failure: it is the polyhedral analogue of the
            // example's repeated-support-vertex test, which breaks while
            // keeping the current face.
            converged = true;
            break;
        }
        for &i in &visible {
            let f = faces[i].0;
            for (e0, e1) in [(f[0], f[1]), (f[1], f[2]), (f[2], f[0])] {
                if let Some(pos) = horizon.iter().position(|&(x, y)| x == e1 && y == e0) {
                    horizon.swap_remove(pos);
                } else {
                    horizon.push((e0, e1));
                }
            }
        }
        if horizon.len() < 3 {
            // Faces were removed but their boundary does not form a closed
            // ring: the example's "if horizon.nedges < 3: face = NULL".
            return None;
        }
        if faces.len() - visible.len() + horizon.len() > ccd.max_faces {
            // The example's out-of-faces break, which keeps the current best
            // face rather than discarding the result.
            break;
        }
        // Descending order keeps the remaining indices valid as each visible
        // face is swap-removed.
        for &i in visible.iter().rev() {
            faces.swap_remove(i);
        }
        for &(e0, e1) in &horizon {
            let face = make_face(&verts, e0, e1, new_index);
            faces.push(face);
        }
    }
    // Running out of the iteration budget is **not** a failure. The example
    // leaves `face` set when its loop exits on `kmax` and uses it
    // (`if face: dist[0] = epaWitness(...)`); only the specific degeneracies
    // above null it. The closest face found is a valid lower bound on the
    // penetration depth, and reporting it is far better for the contact model
    // than dropping the contact, which is what returning `None` here did --
    // and which made deep overlaps of curved shapes, exactly the regime the
    // G1 collapse test exercises, both wrong and extremely slow as the budget
    // was raised to compensate.
    //
    // `converged` is kept so that the distinction is visible to a reader: a
    // converged result is accurate to `EPA_TOLERANCE`, an unconverged one only
    // to whatever gap the budget reached.
    let _ = converged;
    Some(Contact {
        depth: result_depth,
        normal: scale(result_normal, -1.0),
        point_a: result_points.0,
        point_b: result_points.1,
    })
}

/// Closest points of two segments `p1..q1` and `p2..q2` (Ericson §5.1.9).
fn closest_segment_segment(p1: V3, q1: V3, p2: V3, q2: V3) -> (V3, V3) {
    let d1 = sub(q1, p1);
    let d2 = sub(q2, p2);
    let r = sub(p1, p2);
    let a = dot(d1, d1);
    let e = dot(d2, d2);
    let f = dot(d2, r);
    let (s, t) = if a <= 1e-300 && e <= 1e-300 {
        (0.0, 0.0)
    } else if a <= 1e-300 {
        (0.0, (f / e).clamp(0.0, 1.0))
    } else {
        let c = dot(d1, r);
        if e <= 1e-300 {
            ((-c / a).clamp(0.0, 1.0), 0.0)
        } else {
            let b = dot(d1, d2);
            let denom = a * e - b * b;
            let mut s = if denom > 1e-300 {
                ((b * f - c * e) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let mut t = (b * s + f) / e;
            if t < 0.0 {
                t = 0.0;
                s = (-c / a).clamp(0.0, 1.0);
            } else if t > 1.0 {
                t = 1.0;
                s = ((b - c) / a).clamp(0.0, 1.0);
            }
            (s, t)
        }
    };
    (add(p1, scale(d1, s)), add(p2, scale(d2, t)))
}

/// The axis segment of a capsule in the world: its two end centres.
fn capsule_segment(p: &Placed, half_height: f64) -> (V3, V3) {
    let up = [p.rotation[0][2], p.rotation[1][2], p.rotation[2][2]];
    (
        add(p.translation, scale(up, -half_height)),
        add(p.translation, scale(up, half_height)),
    )
}

/// Analytic narrow phase for two capsules or spheres (a sphere is a capsule with
/// zero half height). Returns the proximity or overlap of their swept segments.
fn capsule_pair(a: &Placed, a_h: f64, a_r: f64, b: &Placed, b_h: f64, b_r: f64) -> Proximity {
    let (a0, a1) = capsule_segment(a, a_h);
    let (b0, b1) = capsule_segment(b, b_h);
    let (pa, pb) = closest_segment_segment(a0, a1, b0, b1);
    let delta = sub(pa, pb);
    let gap = norm(delta);
    let radii = a_r + b_r;
    let normal = normalized_or(delta, [0.0, 0.0, 1.0]);
    if gap > radii {
        Proximity::Apart {
            distance: gap - radii,
            point_a: add(pa, scale(normal, -a_r)),
            point_b: add(pb, scale(normal, b_r)),
            normal,
        }
    } else {
        // Overlap: the surface points lie on the segment-to-segment line.
        Proximity::Overlap(Contact {
            depth: radii - gap,
            normal,
            point_a: add(pa, scale(normal, -a_r)),
            point_b: add(pb, scale(normal, b_r)),
        })
    }
}

/// The narrow phase of two placed convex primitives.
///
/// Capsule and sphere pairs use the analytic segment test. All other pairs use
/// GJK, with EPA for overlap. `Overlap.normal` pushes `a` away from `b`.
#[must_use]
pub fn proximity(a: &Placed, b: &Placed) -> Proximity {
    proximity_with(a, b, crate::options::CcdConfig::default())
}

/// [`proximity`] with an explicit narrow-phase budget.
#[must_use]
pub fn proximity_with(a: &Placed, b: &Placed, ccd: crate::options::CcdConfig) -> Proximity {
    if let (Some((ah, ar)), Some((bh, br))) = (as_capsule(a.shape), as_capsule(b.shape)) {
        // The analytic path is exact, so the budget does not apply to it.
        return capsule_pair(a, ah, ar, b, bh, br);
    }
    gjk_epa_with(a, b, ccd)
}

/// A sphere is a capsule with no core; a capsule is itself.
fn as_capsule(shape: Primitive) -> Option<(f64, f64)> {
    match shape {
        Primitive::Sphere { radius } => Some((0.0, radius)),
        Primitive::Capsule {
            half_height,
            radius,
        } => Some((half_height, radius)),
        _ => None,
    }
}

/// GJK distance and overlap for any pair of convex primitives, with EPA for the
/// penetration. Exposed so that the analytic fast paths can be checked against it.
#[must_use]
pub fn gjk_epa(a: &Placed, b: &Placed) -> Proximity {
    gjk_epa_with(a, b, crate::options::CcdConfig::default())
}

/// [`gjk_epa`] with an explicit narrow-phase budget.
///
/// The budget is a per-run fidelity knob rather than a compile-time constant
/// (`specs/09-fidelity-tiers.md` section 12.1, Appendix D M-21). The
/// performance work recorded in the narrow-phase rewrite is the argument for
/// it: the right values differ between shallow contact and deep penetration,
/// so no single baked-in choice serves both.
#[must_use]
pub fn gjk_epa_with(a: &Placed, b: &Placed, ccd: crate::options::CcdConfig) -> Proximity {
    // The loop follows 05 section 5.3. The important structural point is how
    // penetration is decided: not by a separate containment test, but by the
    // subdistance returning four non-zero barycentric weights, which is strict
    // enclosure of the origin by construction. That is the invariant the
    // expansion in [`epa`] needs, and establishing it here rather than
    // recovering it afterwards is what Appendix D M-05 and M-06 asked for.
    const MAX_ITERATIONS: usize = 64;
    const TOLERANCE: f64 = 1e-12;

    let mut d = sub(b.translation, a.translation);
    d = normalized_or(d, [1.0, 0.0, 0.0]);
    // The simplex never exceeds four vertices, so it lives in a fixed array.
    // This matters: an earlier version held it in a `Vec` and allocated twice
    // per iteration during the compaction step, which on a contact-heavy run
    // is on the order of a million heap allocations and dominated everything
    // else. Plain fixed-size arrays are also what FR-6 asks of an algorithm
    // module and what a kernel can use.
    let mut simplex = [msupport(a, b, scale(d, -1.0)); 4];
    let mut nsimplex = 1usize;
    let mut lambda = [1.0, 0.0, 0.0, 0.0];
    let mut x_k = simplex[0].w;
    let mut x_norm = norm(x_k);
    let mut x_norm_prev = 0.0;
    let mut separated = false;
    let mut enclosed = false;

    for _ in 0..MAX_ITERATIONS {
        // Both tests are relative to the current scale. The example writes the
        // stall test as an absolute `mjMINVAL`, which works there because its
        // tolerance comes from the model and its geometry is normalised; here
        // an absolute threshold is the same mistake as the duality gap below,
        // and it shows up in the same place -- deep penetration, where `x_k`
        // stops improving at a magnitude far above 1e-15 and the loop then
        // runs its whole budget on every query.
        if x_norm < TOLERANCE || (x_norm_prev - x_norm).abs() < 1e-12 * (1.0 + x_norm) {
            break;
        }
        // Support toward the origin from the current closest point.
        let s_k = msupport(a, b, scale(x_k, -1.0 / x_norm));
        // Frank-Wolfe duality gap: no point of the difference lies closer to
        // the origin along `x_k`, so `x_k` is the closest point.
        //
        // The example writes this as an absolute `0.5 * tolerance^2`, with the
        // tolerance taken from the model (`ccd_tolerance`, default 1e-6). Ours
        // is a compile-time constant, so the test is made relative to the
        // current distance instead. The difference is not cosmetic: an
        // absolute threshold derived from a tight tolerance is of order 1e-24,
        // which a converged iteration never reaches, so the loop runs its full
        // iteration budget on every single query. That showed up as the whole
        // contact-bearing test suite slowing by more than an order of
        // magnitude.
        // The gap `dot(x_k, x_k - s_k)` has units of length squared. Dividing
        // by `|x_k|` turns it into the distance by which the new support point
        // improves on the current closest point, which is what a length
        // tolerance can be compared against.
        //
        // Getting this scaling wrong does not produce a wrong answer, it
        // produces a slow one, and only in one regime. Compared against an
        // absolute `1e-12`, the test never fires once `|x_k|` is small -- which
        // is exactly the deep-penetration case -- so the loop runs its whole
        // iteration budget on every query. A collapsing G1 went from four
        // seconds to over a minute on that alone, while shallow contact looked
        // fine at under five iterations per call.
        if dot(x_k, sub(x_k, s_k.w)) / x_norm < 1e-10 * (1.0 + x_norm) {
            break;
        }
        simplex[nsimplex] = s_k;
        nsimplex += 1;
        lambda = subdistance(&simplex[..nsimplex]);
        // Compact in place, dropping exact-zero weights and preserving order,
        // as the example does.
        let mut compact = [simplex[0]; 4];
        let mut compact_lambda = [0.0; 4];
        let mut n = 0usize;
        for i in 0..nsimplex {
            if lambda[i] != 0.0 {
                compact[n] = simplex[i];
                compact_lambda[n] = lambda[i];
                n += 1;
            }
        }
        if n == 0 {
            // Should not occur; treat as separated rather than proceed.
            separated = true;
            break;
        }
        simplex = compact;
        lambda = compact_lambda;
        nsimplex = n;
        x_k = (0..nsimplex).fold([0.0; 3], |acc, i| add(acc, scale(simplex[i].w, lambda[i])));
        x_norm_prev = x_norm;
        x_norm = norm(x_k);
        if nsimplex == 4 {
            // Four non-zero weights: the origin is strictly inside.
            enclosed = true;
            break;
        }
    }

    let witness = |simplex: &[Vertex], lambda: &[f64; 4]| -> (V3, V3) {
        let total: f64 = lambda[..simplex.len()].iter().sum();
        if simplex.is_empty() || total <= 0.0 || !total.is_finite() {
            return (a.translation, b.translation);
        }
        let mut pa = [0.0; 3];
        let mut pb = [0.0; 3];
        for (i, v) in simplex.iter().enumerate() {
            let w = lambda[i] / total;
            pa = add(pa, scale(v.a, w));
            pb = add(pb, scale(v.b, w));
        }
        (pa, pb)
    };

    // The separation test is the example's, and it belongs *after* the loop,
    // not inside it. In distance mode (no cutoff) section 5.3 never sets
    // `separated` while iterating -- the in-loop `lower > 0` checks are the
    // contacts-only and cutoff paths -- and uses a single final support query
    // instead. Setting the flag inside the loop reports a deep overlap as
    // separated, because an intermediate simplex can sit entirely on one side
    // of the origin on the way to enclosing it.
    if x_norm > 0.0 {
        let tmp = msupport(a, b, scale(x_k, -1.0 / x_norm));
        if dot(x_k, tmp.w) > 0.0 {
            separated = true;
        }
    }

    // `dist = (n == 4 && !separated) ? 0 : x_norm`. The extra clause covers a
    // simplex of fewer than four vertices that nonetheless has the origin on
    // it, which the triangle construction in `build_polytope` handles.
    let penetrating = (enclosed && !separated) || (!separated && x_norm < TOLERANCE);
    if penetrating {
        if let Some((pverts, pfaces)) = build_polytope(a, b, &simplex[..nsimplex], x_norm) {
            if let Some(contact) = epa(a, b, pverts, &pfaces, ccd) {
                return Proximity::Overlap(contact);
            }
        }
        // The polytope could not be built, or the expansion could not
        // establish a depth. Reporting `Apart` at zero distance is the truthful
        // statement -- the surfaces coincide to within what this routine
        // resolves, and there is no penetration to generate force from -- and
        // it is what the example does, whose `face = NULL` path reports no
        // contact at all. Appendix D M-05 records the previous behaviour, an
        // `Overlap` with zero depth and a normal taken from the difference of
        // the two shapes' frame origins.
        let (pa, pb) = witness(&simplex[..nsimplex], &lambda);
        return Proximity::Apart {
            distance: 0.0,
            point_a: pa,
            point_b: pb,
            normal: normalized_or(
                sub(pa, pb),
                normalized_or(sub(a.translation, b.translation), [0.0, 0.0, 1.0]),
            ),
        };
    }

    let (pa, pb) = witness(&simplex[..nsimplex], &lambda);
    let normal = normalized_or(
        sub(pa, pb),
        normalized_or(sub(a.translation, b.translation), [0.0, 0.0, 1.0]),
    );
    Proximity::Apart {
        distance: x_norm,
        point_a: pa,
        point_b: pb,
        normal,
    }
}

/// The contact points of a convex primitive with a horizontal plane `z = height`
/// (normal +Z), as `(centre, radius)` samples. Each sample is a sphere-like point
/// with its penetration `height - (centre.z - radius)`.
///
/// A sphere gives its centre. A capsule gives its two end centres, each with the
/// capsule radius. A box gives its eight corners and a cylinder its two rims
/// sampled at `rim_samples` points, all with zero radius. Corners and rim samples
/// are what let a flat-lying box or cylinder rest on several points.
///
/// These are samples, not contacts: a caller that wants the contact a sample
/// describes — its depth, its normal, its two witnesses and the contact
/// position between them — calls [`plane_sample_contact`] on it rather than
/// deriving a point itself, which is how Appendix D **M-29** happened.
#[must_use]
pub fn plane_contact_points(placed: &Placed, _rim_samples: usize) -> Vec<(V3, f64)> {
    // The plane's normal is `+z`, which is what the ground model uses.
    const N: V3 = [0.0, 0.0, 1.0];
    match placed.shape {
        // `mjc_PlaneConvex` (04 section 1.5): the support point along `-n` is
        // the deepest vertex and the first contact. With a topology attached,
        // up to three more vertices come from the polygon incident to that
        // vertex that is most anti-aligned with the plane normal, spread by
        // `hull4`'s quadrilateral-area rule — which is what lets a hull
        // resting flat on the plane resist tipping. A vertex above the shape
        // origin along the normal is skipped, as the example skips vertices
        // above the mesh centre. Without a topology (a degenerate hull) only
        // the single deepest vertex is returned, the example's own no-polygon
        // branch.
        Primitive::Hull { points, topo } => {
            let d_local = mat_t_vec(&placed.rotation, [0.0, 0.0, -1.0]);
            let vi = hull_support_index(points, topo, d_local);
            let mut out = vec![(placed.to_world(points[vi]), 0.0)];
            if let Some(t) = topo {
                // The polygon adjacent to the support vertex whose outward
                // normal is most anti-aligned with the plane normal in the
                // hull's frame: `argmin dot(polynormal, local_normal)`,
                // initial best 1, strict `<`, first wins.
                let local_normal = mat_t_vec(&placed.rotation, N);
                let mut best: Option<usize> = None;
                let mut best_dot = 1.0;
                for &pi in t.polygons_of(vi) {
                    let h = dot(t.polygons()[pi].normal, local_normal);
                    if h < best_dot {
                        best_dot = h;
                        best = Some(pi);
                    }
                }
                if let Some(pi) = best {
                    let poly = &t.polygons()[pi].vertices;
                    let anchor = poly.iter().position(|v| *v == vi).unwrap_or(0);
                    for &idx in hull4(poly, points, anchor).iter().skip(1) {
                        let pnt = placed.to_world(points[idx]);
                        if pnt[2] > placed.translation[2] {
                            continue;
                        }
                        out.push((pnt, 0.0));
                    }
                }
            }
            out
        }
        Primitive::Sphere { radius } => vec![(placed.translation, radius)],
        Primitive::Capsule {
            half_height,
            radius,
        } => {
            let (p0, p1) = capsule_segment(placed, half_height);
            vec![(p0, radius), (p1, radius)]
        }
        Primitive::Box { half } => {
            // The four corners nearest the plane, not all eight. A box can
            // touch a plane at a corner, along an edge or on a face, so four is
            // the exact bound (04 section 1.4, "corner selection for a box on a
            // plane, lower half only"). Appendix D M-04 records what returning
            // all eight cost: the count of *force-generating* points was
            // filtered by depth afterwards, but a face-down box still produced
            // four and the compliance scaled with it, and for a cylinder the
            // count was an arbitrary sampling parameter.
            let mut corners: Vec<(V3, f64)> = Vec::with_capacity(8);
            for sx in [-1.0, 1.0] {
                for sy in [-1.0, 1.0] {
                    for sz in [-1.0, 1.0] {
                        let local = [sx * half[0], sy * half[1], sz * half[2]];
                        corners.push((placed.to_world(local), 0.0));
                    }
                }
            }
            corners.sort_by(|a, b| a.0[2].total_cmp(&b.0[2]));
            corners.truncate(4);
            corners
        }
        Primitive::Cylinder {
            radius,
            half_height,
        } => {
            // The exact up-to-four-point rule of 04 section 1.3, in the
            // example's order of operations. The points returned are the
            // extreme points themselves rather than the midway contact
            // positions, because the caller derives the depth from a point's
            // own height.
            let r = &placed.rotation;
            let mut axis = [r[0][2], r[1][2], r[2][2]];
            let mut prjaxis = dot(N, axis);
            if prjaxis > 0.0 {
                axis = scale(axis, -1.0);
                prjaxis = -prjaxis;
            }
            // Radial direction to the rim point nearest the plane: the part of
            // `-normal` orthogonal to the axis.
            let mut vec = sub(scale(axis, prjaxis), N);
            let len_sqr = norm2(vec);
            vec = if len_sqr >= 1e-30 {
                scale(vec, radius / len_sqr.sqrt())
            } else {
                // The cap is parallel to the plane: any radial direction will
                // do, and the example takes the cylinder's local x axis.
                scale([r[0][0], r[1][0], r[2][0]], radius)
            };
            let prjvec = dot(vec, N);
            let axis_h = scale(axis, half_height);
            let prjaxis_h = prjaxis * half_height;

            let mut out: Vec<(V3, f64)> = Vec::with_capacity(4);
            // Near-cap rim point, the deepest of the four.
            let p1 = add(add(placed.translation, vec), axis_h);
            out.push((p1, 0.0));
            // Far-cap rim point in the same radial direction.
            let p2 = sub(add(placed.translation, vec), axis_h);
            out.push((p2, 0.0));
            // Two more near-cap rim points, at 120 degrees from the first, so
            // the three form an equilateral triangle inscribed in the rim.
            let vec1 = cross(vec, axis_h);
            let n1 = norm(vec1);
            let vec1 = if n1 > 1e-15 {
                scale(vec1, radius * (3.0f64).sqrt() / 2.0 / n1)
            } else {
                [radius * (3.0f64).sqrt() / 2.0, 0.0, 0.0]
            };
            let base = sub(add(placed.translation, axis_h), scale(vec, 0.5));
            out.push((add(base, vec1), 0.0));
            out.push((sub(base, vec1), 0.0));
            let _ = (prjaxis_h, prjvec);
            out
        }
    }
}

/// One [`plane_contact_points`] sample against the horizontal plane
/// `z = height`, as the [`Contact`] the rest of the pipeline consumes.
///
/// `sample` is a `(centre, radius)` pair as that function returns it, so the
/// witness on the shape is `centre - radius` along `+z` and the witness on the
/// plane is the same point projected onto `z = height`; `depth` is their
/// separation, `height - (centre.z - radius)`, positive for overlap and
/// negative for a gap within the margin. The normal is `+z`, the direction the
/// shape must move to separate, which is the sign convention
/// [`Contact::normal`] states.
///
/// # Why the caller does not do this arithmetic itself
///
/// It did, and Appendix D **M-29** is what that cost: `World::build_rows`
/// placed the ground row at `centre.z - radius`, the shape's own surface,
/// `depth/2` below the example's contact position (`docs/example-system-specs/04`,
/// "midway between the two surfaces"). The bias is in every single-entity run
/// this crate has ever measured — about 2.2 mm of lever arm at the recorded
/// −0.0044 m stance minimum — and it did not show up as an order dependence
/// only because the plane is always the second shape. Routing the ground branch
/// through the same type as the pair branch means one convention
/// ([`Contact::point`]) serves both, per `specs/07-collision-pipeline.md` and
/// section 1.0.2 of the appendix.
#[must_use]
pub fn plane_sample_contact(sample: (V3, f64), height: f64) -> Contact {
    let (centre, radius) = sample;
    let surface = [centre[0], centre[1], centre[2] - radius];
    Contact {
        depth: height - surface[2],
        normal: [0.0, 0.0, 1.0],
        point_a: surface,
        point_b: [centre[0], centre[1], height],
    }
}

/// `hull4f` (`04` section 1.5): up to four vertices of a face polygon that
/// span it well, the anchor first.
///
/// `poly` is the polygon's boundary (vertex indices into `points`, in order),
/// `anchor` a position within `poly`. A polygon of at most four vertices is
/// returned whole, rotated so the anchor leads. A larger one is reduced by the
/// example's greedy maximisation of the quadrilateral area
/// `0.5 * |(v_a - v_c) × (v_b - v_d)|`: advance `d` while the area strictly
/// increases, after each advance pushing `c` then `b` forward while they
/// increase it, stopping when advancing `d` no longer helps.
fn hull4(poly: &[usize], points: &[V3], anchor: usize) -> Vec<usize> {
    let n = poly.len();
    if n == 0 {
        return Vec::new();
    }
    let a = anchor % n;
    if n <= 4 {
        return (0..n).map(|k| poly[(a + k) % n]).collect();
    }
    let v = |k: usize| points[poly[k % n]];
    let area = |b: usize, c: usize, d: usize| 0.5 * norm(cross(sub(v(a), v(c)), sub(v(b), v(d))));
    let (mut b, mut c, mut d) = (a + 1, a + 2, a + 3);
    // Each pointer only moves forward and stays behind the next one, so the
    // loop is bounded by the polygon's length.
    while (d + 1) % n != a && area(b, c, d + 1) > area(b, c, d) {
        d += 1;
        while c + 1 != d && area(b, c + 1, d) > area(b, c, d) {
            c += 1;
        }
        while b + 1 != c && area(b + 1, c, d) > area(b, c, d) {
            b += 1;
        }
    }
    vec![poly[a], poly[b % n], poly[c % n], poly[d % n]]
}

fn box_parts(p: &Placed) -> Option<(V3, V3, [V3; 3])> {
    let Primitive::Box { half } = p.shape else {
        return None;
    };
    let r = &p.rotation;
    let axes = [
        [r[0][0], r[1][0], r[2][0]],
        [r[0][1], r[1][1], r[2][1]],
        [r[0][2], r[1][2], r[2][2]],
    ];
    Some((p.translation, half, axes))
}

/// Separating-axis test for two boxes (Gottschalk, Lin and Manocha 1996 for the
/// 15 candidate axes). Returns the least overlap over all candidate axes and the
/// unit axis that attains it, oriented from `b` toward `a`. Returns `None` if a
/// separating axis exists, if either shape is not a box, or if the boxes are
/// too far apart to overlap.
#[must_use]
pub fn box_sat(a: &Placed, b: &Placed) -> Option<(f64, V3)> {
    let (ca, ha, axes_a) = box_parts(a)?;
    let (cb, hb, axes_b) = box_parts(b)?;
    let mut candidates: Vec<V3> = Vec::with_capacity(15);
    candidates.extend(axes_a);
    candidates.extend(axes_b);
    for ea in axes_a {
        for eb in axes_b {
            let c = cross(ea, eb);
            if norm2(c) > 1e-18 {
                candidates.push(scale(c, 1.0 / norm(c)));
            }
        }
    }
    let d = sub(ca, cb);
    let mut best: Option<(f64, V3)> = None;
    for u in candidates {
        let ra: f64 = (0..3).map(|i| ha[i] * dot(axes_a[i], u).abs()).sum();
        let rb: f64 = (0..3).map(|i| hb[i] * dot(axes_b[i], u).abs()).sum();
        let s = dot(d, u);
        let overlap = ra + rb - s.abs();
        if overlap < 0.0 {
            return None;
        }
        if best.is_none_or(|(o, _)| overlap < o) {
            let oriented = if s >= 0.0 { u } else { scale(u, -1.0) };
            best = Some((overlap, oriented));
        }
    }
    best
}

/// Contact manifold of two boxes, up to eight points.
///
/// The normal and depth come from [`box_sat`]. A corner of one box that lies
/// inside the other is a contact point, and its depth is its penetration along
/// the normal. Corners of both boxes are used, and a corner of the second set
/// that coincides laterally with one already taken is dropped. This gives the
/// four corner contacts of a box resting flat on a box, which a single
/// closest-point contact cannot give. When no corner lies inside the other
/// box (edges crossing), the single deepest support pair is returned.
///
/// The normal points from `b` toward `a`, so that `a` is pushed away from `b`.
/// Both points of each contact are the corner itself.
#[must_use]
pub fn box_box_contacts(a: &Placed, b: &Placed) -> Option<Vec<Contact>> {
    let (depth, n) = box_sat(a, b)?;
    let (ca, ha, axes_a) = box_parts(a)?;
    let (cb, hb, axes_b) = box_parts(b)?;
    let reach = |c: V3, h: V3, axes: &[V3; 3]| -> (f64, f64) {
        let centre = dot(c, n);
        let r: f64 = (0..3).map(|i| h[i] * dot(axes[i], n).abs()).sum();
        (centre - r, centre + r)
    };
    let (min_a, _) = reach(ca, ha, &axes_a);
    let (_, max_b) = reach(cb, hb, &axes_b);
    let corners = |c: V3, h: V3, axes: &[V3; 3]| -> [V3; 8] {
        let mut out = [[0.0; 3]; 8];
        for (k, slot) in out.iter_mut().enumerate() {
            let sx = if k & 1 == 0 { -1.0 } else { 1.0 };
            let sy = if k & 2 == 0 { -1.0 } else { 1.0 };
            let sz = if k & 4 == 0 { -1.0 } else { 1.0 };
            let local = [sx * h[0], sy * h[1], sz * h[2]];
            *slot = add(
                c,
                add(
                    add(scale(axes[0], local[0]), scale(axes[1], local[1])),
                    scale(axes[2], local[2]),
                ),
            );
        }
        out
    };
    let inside = |p: V3, c: V3, h: V3, axes: &[V3; 3]| -> bool {
        let d = sub(p, c);
        (0..3).all(|i| dot(d, axes[i]).abs() <= h[i] + 1e-12)
    };
    let mut points: Vec<Contact> = Vec::new();
    let push = |p: V3, pen: f64, points: &mut Vec<Contact>| {
        let lateral_dup = points.iter().any(|q| {
            let diff = sub(p, q.point_a);
            norm(sub(diff, scale(n, dot(diff, n)))) < 1e-7
        });
        if pen > 0.0 && !lateral_dup {
            points.push(Contact {
                depth: pen,
                normal: n,
                point_a: p,
                point_b: p,
            });
        }
    };
    for p in corners(cb, hb, &axes_b) {
        if inside(p, ca, ha, &axes_a) {
            push(p, dot(n, p) - min_a, &mut points);
        }
    }
    for p in corners(ca, ha, &axes_a) {
        if inside(p, cb, hb, &axes_b) {
            push(p, max_b - dot(n, p), &mut points);
        }
    }
    if points.is_empty() {
        // Edge-edge: no corner of either box lies inside the other, so the
        // boxes meet along two crossing edges. The separating-axis minimum
        // gives the right depth and normal, but the contact *point* is in the
        // interior of each edge, not at a corner.
        //
        // Appendix D M-07: this used the most negative corner of `a` and the
        // most positive corner of `b` along the normal. Those are generally
        // metres away from where the boxes actually touch, so the depth was
        // right and the moment arm was wrong, and `wrench_at` produced a
        // torque that did not correspond to the contact. A box resting on an
        // edge received a correct push and an incorrect spin.
        //
        // The two edges are found as the ones most nearly perpendicular to the
        // normal and most extreme along it, which is the standard
        // construction; their closest points are then the contact. Falling
        // back to the previous corner pair would reintroduce the defect, so a
        // failure to identify an edge reports no manifold instead.
        // The contacting feature of a box along a direction is its support
        // set: the corners extreme along that direction. Two such corners mean
        // an edge, which is the case here. This is more robust than picking
        // the edge from axis heuristics, because it makes no assumption about
        // how the box is oriented relative to the normal.
        let support_feature = |c: V3, h: V3, axes: &[V3; 3], dir: V3| -> Vec<V3> {
            let cs = corners(c, h, axes);
            let best = cs
                .iter()
                .map(|p| dot(*p, dir))
                .fold(f64::NEG_INFINITY, f64::max);
            // Tolerance relative to the box's own extent, so the set is stable
            // for a box lying flat against the direction.
            let extent = h[0].abs() + h[1].abs() + h[2].abs();
            let tol = 1e-9 * extent.max(1.0);
            cs.into_iter()
                .filter(|p| dot(*p, dir) >= best - tol)
                .collect()
        };
        // `n` points from b toward a, so a's contacting feature is extreme
        // along -n and b's along +n.
        let fa = support_feature(ca, ha, &axes_a, scale(n, -1.0));
        let fb = support_feature(cb, hb, &axes_b, n);
        let segment = |f: &[V3]| -> (V3, V3) {
            match f.len() {
                0 => ([0.0; 3], [0.0; 3]),
                1 => (f[0], f[0]),
                // Two corners are an edge; more than two is a face, and its
                // two most separated corners span it well enough for the
                // closest-point query below.
                _ => {
                    let mut best = (f[0], f[1]);
                    let mut far = -1.0;
                    for i in 0..f.len() {
                        for j in (i + 1)..f.len() {
                            let d = norm2(sub(f[i], f[j]));
                            if d > far {
                                far = d;
                                best = (f[i], f[j]);
                            }
                        }
                    }
                    best
                }
            }
        };
        if fa.is_empty() || fb.is_empty() {
            return None;
        }
        let (a0, a1) = segment(&fa);
        let (b0, b1) = segment(&fb);
        let (pa, pb) = closest_segment_segment(a0, a1, b0, b1);
        points.push(Contact {
            depth,
            normal: n,
            point_a: pa,
            point_b: pb,
        });
    }
    points.truncate(8);
    Some(points)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn identity() -> Mat3 {
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    }

    fn at(shape: Primitive, t: V3) -> Placed {
        Placed {
            shape,
            rotation: identity(),
            translation: t,
        }
    }

    fn rot_z(angle: f64) -> Mat3 {
        let (s, c) = angle.sin_cos();
        [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
    }

    #[test]
    fn two_spheres_overlap_by_the_sum_of_radii_minus_the_distance() {
        let a = at(Primitive::Sphere { radius: 0.5 }, [0.0, 0.0, 0.0]);
        let b = at(Primitive::Sphere { radius: 0.5 }, [0.8, 0.0, 0.0]);
        match proximity(&a, &b) {
            Proximity::Overlap(c) => {
                assert!((c.depth - 0.2).abs() < 1e-12, "{c:?}");
                assert!(
                    (c.normal[0] + 1.0).abs() < 1e-12,
                    "a is pushed away from b: {c:?}"
                );
            }
            other => panic!("expected overlap, got {other:?}"),
        }
    }

    #[test]
    fn two_capsules_match_the_analytic_segment_distance() {
        // Parallel capsules side by side: the segments are 1.2 apart, radii 0.4.
        let a = at(
            Primitive::Capsule {
                half_height: 0.5,
                radius: 0.4,
            },
            [0.0, 0.0, 0.0],
        );
        let b = at(
            Primitive::Capsule {
                half_height: 0.5,
                radius: 0.4,
            },
            [1.2, 0.0, 0.0],
        );
        match proximity(&a, &b) {
            Proximity::Apart { distance, .. } => {
                assert!((distance - 0.4).abs() < 1e-12, "{distance}")
            }
            other => panic!("expected apart, got {other:?}"),
        }
    }

    #[test]
    fn a_capsule_end_touching_a_sphere_is_a_point_contact() {
        // Capsule along Z, its upper end centre at z = 0.5. Sphere radius 0.25
        // above it, touching the capsule's end cap exactly.
        let capsule = at(
            Primitive::Capsule {
                half_height: 0.5,
                radius: 0.25,
            },
            [0.0, 0.0, 0.0],
        );
        let sphere = at(Primitive::Sphere { radius: 0.25 }, [0.0, 0.0, 1.0]);
        match proximity(&capsule, &sphere) {
            Proximity::Apart { distance, .. } => assert!(distance.abs() < 1e-12, "{distance}"),
            Proximity::Overlap(c) => assert!(c.depth.abs() < 1e-12, "{c:?}"),
        }
    }

    #[test]
    fn gjk_agrees_with_the_analytic_capsule_test() {
        let a = Placed {
            shape: Primitive::Capsule {
                half_height: 0.6,
                radius: 0.3,
            },
            rotation: rot_z(0.4),
            translation: [0.1, -0.2, 0.0],
        };
        let b = Placed {
            shape: Primitive::Capsule {
                half_height: 0.4,
                radius: 0.2,
            },
            rotation: rot_z(-1.1),
            translation: [1.3, 0.4, 0.2],
        };
        let analytic = proximity(&a, &b);
        let general = gjk_epa(&a, &b);
        let dist = |p: Proximity| match p {
            Proximity::Apart { distance, .. } => distance,
            Proximity::Overlap(c) => -c.depth,
        };
        assert!(
            (dist(analytic) - dist(general)).abs() < 1e-7,
            "{analytic:?} vs {general:?}"
        );
    }

    #[test]
    fn boxes_apart_report_their_gap() {
        let a = at(
            Primitive::Box {
                half: [0.5, 0.5, 0.5],
            },
            [0.0, 0.0, 0.0],
        );
        let b = at(
            Primitive::Box {
                half: [0.5, 0.5, 0.5],
            },
            [2.0, 0.0, 0.0],
        );
        match proximity(&a, &b) {
            Proximity::Apart {
                distance, normal, ..
            } => {
                assert!((distance - 1.0).abs() < 1e-9, "{distance}");
                // Apart normals point from b toward a: a sits at the origin, b at +2.
                assert!((normal[0] + 1.0).abs() < 1e-9, "{normal:?}");
            }
            other => panic!("expected apart, got {other:?}"),
        }
    }

    #[test]
    fn overlapping_boxes_give_the_face_depth_and_normal() {
        // Along X the boxes overlap by 0.1 (a spans [0.4, 1.4], b spans [-0.5, 0.5]);
        // along Y and Z the overlap is 0.9 and 1.0. The least penetration is X.
        let a = at(
            Primitive::Box {
                half: [0.5, 0.5, 0.5],
            },
            [0.9, 0.1, 0.0],
        );
        let b = at(
            Primitive::Box {
                half: [0.5, 0.5, 0.5],
            },
            [0.0, 0.0, 0.0],
        );
        match proximity(&a, &b) {
            Proximity::Overlap(c) => {
                assert!((c.depth - 0.1).abs() < 1e-6, "{c:?}");
                assert!((c.normal[0] - 1.0).abs() < 1e-6, "{c:?}");
            }
            other => panic!("expected overlap, got {other:?}"),
        }
    }

    #[test]
    fn a_rotated_box_on_a_box_is_resolved_along_the_smallest_axis() {
        // A box rotated 45° about Z dips 0.1 below the top face of a larger box.
        let top = at(
            Primitive::Box {
                half: [1.0, 1.0, 0.5],
            },
            [0.0, 0.0, 0.0],
        );
        let tilted = Placed {
            shape: Primitive::Box {
                half: [0.3, 0.3, 0.3],
            },
            rotation: rot_z(0.7),
            // Rotation about Z keeps the vertical half extent, so the bottom face is
            // at centre - 0.3. Put it 0.1 below the top face at z = 0.5.
            translation: [0.0, 0.0, 0.5 + 0.3 - 0.1],
        };
        match proximity(&tilted, &top) {
            Proximity::Overlap(c) => {
                assert!(c.depth > 0.0 && c.depth < 0.3, "{c:?}");
                assert!(c.normal[2] > 0.9, "the push-out direction is up: {c:?}");
            }
            other => panic!("expected overlap, got {other:?}"),
        }
    }

    #[test]
    fn a_cylinder_standing_on_a_box_overlaps_by_the_stated_amount() {
        let base = at(
            Primitive::Box {
                half: [1.0, 1.0, 0.5],
            },
            [0.0, 0.0, 0.0],
        );
        // Cylinder half height 0.4, centre at 0.5 + 0.4 - 0.05: 0.05 into the box.
        let cyl = at(
            Primitive::Cylinder {
                radius: 0.3,
                half_height: 0.4,
            },
            [0.0, 0.0, 0.85],
        );
        match proximity(&cyl, &base) {
            Proximity::Overlap(c) => {
                assert!((c.depth - 0.05).abs() < 1e-6, "{c:?}");
                assert!((c.normal[2] - 1.0).abs() < 1e-6, "{c:?}");
            }
            other => panic!("expected overlap, got {other:?}"),
        }
    }

    #[test]
    fn plane_points_of_a_box_are_its_four_lowest_corners() {
        // This test previously asserted all eight corners, which is the
        // behaviour Appendix D M-04 records as a defect: the count of points a
        // shape presents to a plane decided its contact compliance, and for a
        // box it was the whole corner set rather than the face actually facing
        // the plane. The example's rule is the lower half only, up to four
        // (04 section 1.4), which is also the exact geometric bound -- a box
        // meets a plane at a corner, along an edge, or on a face.
        let b = at(
            Primitive::Box {
                half: [0.5, 0.25, 0.1],
            },
            [0.0, 0.0, 1.0],
        );
        let pts = plane_contact_points(&b, 8);
        assert_eq!(pts.len(), 4, "the lower face only");
        // All four are on the lower face of an axis-aligned box.
        for (c, r) in &pts {
            assert!((c[2] - 0.9).abs() < 1e-12, "corner at {c:?} is not lowest");
            assert_eq!(*r, 0.0);
        }
        // Tilted, the four returned must still be the four lowest of the eight.
        let tilted = Placed {
            shape: Primitive::Box {
                half: [0.5, 0.25, 0.1],
            },
            rotation: rot_z(0.4),
            translation: [0.0, 0.0, 1.0],
        };
        let pts = plane_contact_points(&tilted, 8);
        assert_eq!(pts.len(), 4);
        let highest_kept = pts
            .iter()
            .map(|(c, _)| c[2])
            .fold(f64::NEG_INFINITY, f64::max);
        // Rebuild all eight and check the cut is at the right place.
        let mut all: Vec<f64> = Vec::new();
        for sx in [-1.0, 1.0] {
            for sy in [-1.0, 1.0] {
                for sz in [-1.0, 1.0] {
                    all.push(tilted.to_world([sx * 0.5, sy * 0.25, sz * 0.1])[2]);
                }
            }
        }
        all.sort_by(f64::total_cmp);
        assert!(
            (highest_kept - all[3]).abs() < 1e-12,
            "the kept set should be the four lowest"
        );
    }

    #[test]
    fn plane_points_of_a_cylinder_are_the_exact_four_point_rule() {
        // Appendix D M-04: the cylinder used to be sampled at `RIM_SAMPLES`
        // points per cap, sixteen in total, so changing that constant changed
        // the contact stiffness with no parameter change. The example's rule
        // gives at most four, chosen geometrically (04 section 1.3): the rim
        // point nearest the plane, the matching point on the far cap, and two
        // more on the near cap at 120 degrees, forming an inscribed
        // equilateral triangle.
        let radius = 0.2;
        let half_height = 0.3;
        // Upright: the near cap is the bottom, so three of the four points sit
        // on it at the same height and the fourth is on the top cap.
        let upright = at(
            Primitive::Cylinder {
                radius,
                half_height,
            },
            [0.0, 0.0, 1.0],
        );
        let pts = plane_contact_points(&upright, 8);
        assert_eq!(pts.len(), 4);
        let mut heights: Vec<f64> = pts.iter().map(|(c, _)| c[2]).collect();
        heights.sort_by(f64::total_cmp);
        assert!(
            (heights[0] - 0.7).abs() < 1e-12
                && (heights[1] - 0.7).abs() < 1e-12
                && (heights[2] - 0.7).abs() < 1e-12,
            "three points on the bottom rim: {heights:?}"
        );
        assert!((heights[3] - 1.3).abs() < 1e-12, "one on the top rim");
        // All of them lie on the cylinder's surface, which is what makes them
        // contact points rather than arbitrary samples.
        for (c, _) in &pts {
            let radial = ((c[0]) * (c[0]) + (c[1]) * (c[1])).sqrt();
            assert!(
                (radial - radius).abs() < 1e-12,
                "point {c:?} is not on the rim"
            );
        }
        // The three near-cap points form an equilateral triangle: each pair is
        // radius * sqrt(3) apart.
        let near: Vec<V3> = pts
            .iter()
            .filter(|(c, _)| (c[2] - 0.7).abs() < 1e-12)
            .map(|(c, _)| *c)
            .collect();
        assert_eq!(near.len(), 3);
        let expected = radius * (3.0f64).sqrt();
        for i in 0..3 {
            let d = norm(sub(near[i], near[(i + 1) % 3]));
            assert!((d - expected).abs() < 1e-9, "side {d} should be {expected}");
        }
    }

    #[test]
    fn a_capsule_yields_its_two_end_spheres_for_the_plane() {
        let c = at(
            Primitive::Capsule {
                half_height: 0.5,
                radius: 0.1,
            },
            [0.0, 0.0, 0.0],
        );
        let pts = plane_contact_points(&c, 8);
        assert_eq!(pts.len(), 2);
        assert!(pts.iter().all(|(_, r)| (*r - 0.1).abs() < 1e-12));
    }
    #[test]
    fn an_edge_edge_box_contact_is_placed_on_the_edges_not_at_a_corner() {
        // Two long thin boxes crossing like an X, one above the other, rotated
        // 45 degrees about z relative to each other so that no corner of
        // either lies inside the other. They touch near the world origin,
        // where their edges cross.
        //
        // Appendix D M-07: the contact used to be reported at the extreme
        // corners along the normal, which for these boxes are about 0.7 m from
        // where they actually meet. The force was therefore applied with a
        // moment arm that does not exist.
        let lower = Placed {
            shape: Primitive::Box {
                half: [1.0, 0.05, 0.05],
            },
            rotation: identity(),
            translation: [0.0, 0.0, 0.0],
        };
        let upper = Placed {
            shape: Primitive::Box {
                half: [1.0, 0.05, 0.05],
            },
            rotation: rot_z(core::f64::consts::FRAC_PI_2),
            translation: [0.0, 0.0, 0.09],
        };
        let contacts = box_box_contacts(&upper, &lower).expect("the boxes overlap");
        assert!(!contacts.is_empty());
        for c in &contacts {
            // The normal is +z (the least-overlap axis is the thin one).
            assert!(
                c.normal[2].abs() > 0.99,
                "normal should be vertical: {:?}",
                c.normal
            );
            // The contact must be where the edges cross, near the origin in x
            // and y, not out at a corner about 0.7 m away.
            assert!(
                c.point_a[0].abs() < 0.2 && c.point_a[1].abs() < 0.2,
                "point_a {:?} is not near the crossing",
                c.point_a
            );
            assert!(
                c.point_b[0].abs() < 0.2 && c.point_b[1].abs() < 0.2,
                "point_b {:?} is not near the crossing",
                c.point_b
            );
            // and the two witness points are close together, since the
            // surfaces are 0.01 m apart at the crossing.
            let gap = norm(sub(c.point_a, c.point_b));
            assert!(gap < 0.15, "witness points {gap} apart");
        }
    }
    #[test]
    fn the_subdistance_gives_four_non_zero_weights_only_when_the_origin_is_inside() {
        // This is the invariant the expansion depends on, and the reason the
        // simplex reduction was replaced (Appendix D M-05, M-06). A
        // tetrahedron strictly containing the origin must produce four
        // non-zero barycentric weights; one that does not must produce at
        // least one exact zero.
        let v = |w: V3| Vertex {
            w,
            a: w,
            b: [0.0; 3],
        };

        // Origin strictly inside.
        let inside = [
            v([1.0, 1.0, 1.0]),
            v([-1.0, -1.0, 1.0]),
            v([-1.0, 1.0, -1.0]),
            v([1.0, -1.0, -1.0]),
        ];
        let l = subdistance(&inside);
        assert!(
            l.iter().all(|x| *x != 0.0),
            "origin inside must give four non-zero weights, got {l:?}"
        );
        assert!(
            (l.iter().sum::<f64>() - 1.0).abs() < 1e-12,
            "weights must sum to one: {l:?}"
        );

        // The same tetrahedron translated so the origin is well outside.
        let outside: Vec<Vertex> = inside
            .iter()
            .map(|x| v(add(x.w, [10.0, 0.0, 0.0])))
            .collect();
        let l = subdistance(&outside);
        assert!(
            l.contains(&0.0),
            "origin outside must zero at least one weight, got {l:?}"
        );

        // A flat tetrahedron has no interior, so it cannot contain the origin
        // however close the origin is to its plane. This is the case that used
        // to be reported as containment.
        let flat = [
            v([1.0, 1.0, 0.0]),
            v([-1.0, -1.0, 0.0]),
            v([-1.0, 1.0, 0.0]),
            v([1.0, -1.0, 0.0]),
        ];
        let l = subdistance(&flat);
        assert!(
            l.contains(&0.0),
            "a degenerate simplex must not report containment, got {l:?}"
        );
    }

    #[test]
    fn the_subdistance_recovers_the_closest_point_on_a_segment_and_a_triangle() {
        let v = |w: V3| Vertex {
            w,
            a: w,
            b: [0.0; 3],
        };
        // Segment from (1,1,0) to (1,-1,0): closest point to the origin is
        // (1,0,0), so the weights are (0.5, 0.5).
        let seg = [v([1.0, 1.0, 0.0]), v([1.0, -1.0, 0.0])];
        let l = subdistance(&seg);
        assert!(
            (l[0] - 0.5).abs() < 1e-12 && (l[1] - 0.5).abs() < 1e-12,
            "{l:?}"
        );

        // Segment entirely on one side: the closest point is an endpoint, and
        // the example always keeps the newest vertex when outside.
        let seg = [v([1.0, 2.0, 0.0]), v([1.0, 3.0, 0.0])];
        let l = subdistance(&seg);
        assert!(l[0] == 0.0 || l[1] == 0.0, "an endpoint must win: {l:?}");

        // Triangle in the plane x = 1 containing (1,0,0): all three weights
        // non-zero and the combination is the closest point.
        let tri = [v([1.0, 1.0, 1.0]), v([1.0, -1.0, 1.0]), v([1.0, 0.0, -1.0])];
        let l = subdistance(&tri);
        assert!(l[..3].iter().all(|x| *x != 0.0), "{l:?}");
        let closest = (0..3).fold([0.0; 3], |acc, i| add(acc, scale(tri[i].w, l[i])));
        assert!((closest[0] - 1.0).abs() < 1e-12, "{closest:?}");
        assert!(
            closest[1].abs() < 1e-12 && closest[2].abs() < 1e-12,
            "{closest:?}"
        );
    }

    #[test]
    fn a_deeply_overlapping_pair_of_boxes_reports_the_face_depth_through_gjk() {
        // Deep overlap, where the origin is well inside the Minkowski
        // difference and the simplex ends on a full tetrahedron. The least
        // overlap is along z (0.2 against 1.8 and 1.8).
        let a = at(
            Primitive::Box {
                half: [1.0, 1.0, 1.0],
            },
            [0.1, 0.1, 1.8],
        );
        let b = at(
            Primitive::Box {
                half: [1.0, 1.0, 1.0],
            },
            [0.0, 0.0, 0.0],
        );
        match gjk_epa(&a, &b) {
            Proximity::Overlap(c) => {
                assert!((c.depth - 0.2).abs() < 1e-6, "{c:?}");
                assert!(c.normal[2] > 0.99, "a is pushed up: {c:?}");
            }
            other => panic!("expected overlap, got {other:?}"),
        }
    }

    #[test]
    fn two_coincident_boxes_do_not_fabricate_a_contact_normal() {
        // Exactly coincident shapes are the degenerate case: the Minkowski
        // difference is centred on the origin and no separating direction is
        // meaningful. Appendix D M-05 records that this used to come back as an
        // `Overlap` with zero depth and a normal invented from the difference
        // of the two frame origins, which for coincident shapes is the zero
        // vector. Whatever is reported must not claim a penetration depth it
        // cannot support.
        let a = at(
            Primitive::Box {
                half: [0.5, 0.5, 0.5],
            },
            [0.0, 0.0, 0.0],
        );
        let b = a;
        match gjk_epa(&a, &b) {
            // Either answer is acceptable; a fabricated depth is not.
            Proximity::Overlap(c) => {
                assert!(c.depth.is_finite() && c.depth >= 0.0, "{c:?}");
                let n = norm(c.normal);
                assert!((n - 1.0).abs() < 1e-9, "normal must be unit: {c:?}");
            }
            Proximity::Apart { distance, .. } => {
                assert!(distance.abs() < 1e-9, "coincident shapes are not apart");
            }
        }
    }
    #[test]
    fn the_world_aabb_bounds_every_primitive_it_is_asked_about() {
        // Checked against the support function, which is independent of the
        // bounding-box formulas: the box must contain the extreme point in
        // each of the six axis directions, and must not be loose by more than
        // a tolerance in any of them.
        let shapes = [
            Primitive::Sphere { radius: 0.3 },
            Primitive::Capsule {
                half_height: 0.4,
                radius: 0.15,
            },
            Primitive::Box {
                half: [0.2, 0.35, 0.1],
            },
            Primitive::Cylinder {
                radius: 0.25,
                half_height: 0.3,
            },
        ];
        let rotations = [identity(), rot_z(0.6), rot_z(-1.2)];
        for shape in shapes {
            for rotation in rotations {
                let placed = Placed {
                    shape,
                    rotation,
                    translation: [0.7, -0.2, 0.4],
                };
                let (c, h) = placed.world_aabb();
                for k in 0..3 {
                    for sign in [-1.0, 1.0] {
                        let mut dir = [0.0; 3];
                        dir[k] = sign;
                        let extreme = dot(placed.support(dir), dir);
                        let face = sign * c[k] + h[k];
                        assert!(
                            extreme <= face + 1e-9,
                            "{shape:?} axis {k} sign {sign}: support {extreme} beyond face {face}"
                        );
                        assert!(
                            face - extreme < 1e-6,
                            "{shape:?} axis {k} sign {sign}: box loose by {}",
                            face - extreme
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn the_broad_phase_rejects_most_distant_pairs() {
        // The point of the filters is that they are cheap and reject a lot.
        // Two shapes a metre apart must be rejected by the first test.
        let a = at(Primitive::Sphere { radius: 0.1 }, [0.0, 0.0, 0.0]);
        let b = at(Primitive::Sphere { radius: 0.1 }, [1.0, 0.0, 0.0]);
        assert!(spheres_apart(&a, &b, 0.0));
        assert!(aabbs_apart(&a, &b, 0.0));
        // Just touching: neither may reject.
        let c = at(Primitive::Sphere { radius: 0.1 }, [0.2, 0.0, 0.0]);
        assert!(!spheres_apart(&a, &c, 0.0));
        assert!(!aabbs_apart(&a, &c, 0.0));
        // The margin widens the test, so a gap below it is kept.
        let d = at(Primitive::Sphere { radius: 0.1 }, [0.25, 0.0, 0.0]);
        assert!(spheres_apart(&a, &d, 0.0));
        assert!(!spheres_apart(&a, &d, 0.1));
    }

    /// The contact position of the reference formulation is the midpoint of the
    /// two witnesses, and the witnesses survive the averaging (Appendix D
    /// **M-29**, `docs/example-system-specs/04` and `05`).
    ///
    /// A sphere of radius 0.3 whose centre sits 0.295 above the plane overlaps
    /// it by 5 mm, so the witnesses are at `z = -0.005` and `z = 0` and the
    /// row's point of application is `z = -0.0025` -- exactly, because the
    /// midpoint of two numbers whose sum is representable is representable.
    #[test]
    fn a_plane_sample_contact_is_the_midpoint_of_its_two_witnesses() {
        let c = plane_sample_contact(([0.4, -0.2, 0.295], 0.3), 0.0);
        assert!((c.depth - 0.005).abs() < 1e-17, "{}", c.depth);
        assert_eq!(c.normal, [0.0, 0.0, 1.0]);
        assert!((c.point_a[2] - -0.005).abs() < 1e-17, "{:?}", c.point_a);
        assert_eq!([c.point_a[0], c.point_a[1]], [0.4, -0.2]);
        assert_eq!(c.point_b, [0.4, -0.2, 0.0]);
        assert!((c.point()[2] - -0.0025).abs() < 1e-17, "{:?}", c.point());
        assert_eq!([c.point()[0], c.point()[1]], [0.4, -0.2]);
        // The point is `depth/2` above the shape's surface and `depth/2` below
        // the plane: that is what "midway between the two surfaces" is, and it
        // is what the surface-witness convention M-29 records got wrong by.
        // Exactly, not to a tolerance: halving is exact in binary, so the two
        // offsets are the same `f64`.
        assert_eq!(c.point()[2] - c.point_a[2], 0.5 * c.depth);
        assert_eq!(c.point_b[2] - c.point()[2], 0.5 * c.depth);
        // A gap inside the margin is a negative depth, and the midpoint is
        // still the midpoint: the plane is above the surface by the gap.
        let apart = plane_sample_contact(([0.0, 0.0, 0.302], 0.3), 0.0);
        assert!((apart.depth - -0.002).abs() < 1e-17, "{}", apart.depth);
        assert!(
            (apart.point()[2] - 0.001).abs() < 1e-17,
            "{:?}",
            apart.point()
        );
        // Symmetry is the property the row builder needs: the midpoint does not
        // know which witness came from which surface.
        let swapped = Contact {
            point_a: apart.point_b,
            point_b: apart.point_a,
            ..apart
        };
        assert_eq!(swapped.point(), apart.point());
    }
}

#[cfg(test)]
mod fuzz_tests {
    use super::*;

    fn at(shape: Primitive, t: V3) -> Placed {
        Placed {
            shape,
            rotation: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            translation: t,
        }
    }

    fn rot_z(angle: f64) -> Mat3 {
        let (s, c) = angle.sin_cos();
        [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
    }

    /// A deterministic LCG in [0, 1).
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
        }
        fn range(&mut self, lo: f64, hi: f64) -> f64 {
            lo + (hi - lo) * self.next()
        }
        fn rotation(&mut self) -> Mat3 {
            // Rotation from a random unit quaternion.
            let q = [
                self.range(-1.0, 1.0),
                self.range(-1.0, 1.0),
                self.range(-1.0, 1.0),
                self.range(-1.0, 1.0),
            ];
            let n = q.iter().map(|x| x * x).sum::<f64>().sqrt();
            let (w, x, y, z) = (q[0] / n, q[1] / n, q[2] / n, q[3] / n);
            [
                [
                    1.0 - 2.0 * (y * y + z * z),
                    2.0 * (x * y - w * z),
                    2.0 * (x * z + w * y),
                ],
                [
                    2.0 * (x * y + w * z),
                    1.0 - 2.0 * (x * x + z * z),
                    2.0 * (y * z - w * x),
                ],
                [
                    2.0 * (x * z - w * y),
                    2.0 * (y * z + w * x),
                    1.0 - 2.0 * (x * x + y * y),
                ],
            ]
        }
    }

    fn signed_distance(p: Proximity) -> f64 {
        match p {
            Proximity::Apart { distance, .. } => distance,
            Proximity::Overlap(c) => -c.depth,
        }
    }

    #[test]
    fn random_capsule_pairs_agree_between_the_analytic_test_and_gjk() {
        let mut rng = Lcg(7);
        for case in 0..300 {
            let a = Placed {
                shape: Primitive::Capsule {
                    half_height: rng.range(0.05, 0.8),
                    radius: rng.range(0.05, 0.4),
                },
                rotation: rng.rotation(),
                translation: [
                    rng.range(-1.0, 1.0),
                    rng.range(-1.0, 1.0),
                    rng.range(-1.0, 1.0),
                ],
            };
            let b = Placed {
                shape: Primitive::Capsule {
                    half_height: rng.range(0.05, 0.8),
                    radius: rng.range(0.05, 0.4),
                },
                rotation: rng.rotation(),
                translation: [
                    rng.range(-1.0, 1.0),
                    rng.range(-1.0, 1.0),
                    rng.range(-1.0, 1.0),
                ],
            };
            let analytic = signed_distance(proximity(&a, &b));
            let general = signed_distance(gjk_epa(&a, &b));
            assert!(
                (analytic - general).abs() < 1e-6,
                "case {case}: analytic {analytic} vs gjk {general}"
            );
        }
    }

    /// The exact penetration of two boxes by the separating axis theorem: the
    /// least overlap over the 15 candidate axes (three face normals of each box
    /// and the nine edge cross products).
    fn sat_depth(a: &Placed, b: &Placed) -> Option<f64> {
        let Primitive::Box { half: ha } = a.shape else {
            return None;
        };
        let Primitive::Box { half: hb } = b.shape else {
            return None;
        };
        let axes_a = [
            [a.rotation[0][0], a.rotation[1][0], a.rotation[2][0]],
            [a.rotation[0][1], a.rotation[1][1], a.rotation[2][1]],
            [a.rotation[0][2], a.rotation[1][2], a.rotation[2][2]],
        ];
        let axes_b = [
            [b.rotation[0][0], b.rotation[1][0], b.rotation[2][0]],
            [b.rotation[0][1], b.rotation[1][1], b.rotation[2][1]],
            [b.rotation[0][2], b.rotation[1][2], b.rotation[2][2]],
        ];
        let mut candidates: Vec<V3> = Vec::new();
        candidates.extend(axes_a);
        candidates.extend(axes_b);
        for ea in axes_a {
            for eb in axes_b {
                candidates.push(cross(ea, eb));
            }
        }
        let d = sub(b.translation, a.translation);
        let mut best = f64::INFINITY;
        for axis in candidates {
            let len = norm(axis);
            if len < 1e-9 {
                continue;
            }
            let u = scale(axis, 1.0 / len);
            let radius = |axes: &[V3; 3], h: V3| -> f64 {
                (0..3).map(|i| h[i] * dot(axes[i], u).abs()).sum()
            };
            let ra = radius(&axes_a, ha);
            let rb = radius(&axes_b, hb);
            let overlap = ra + rb - dot(d, u).abs();
            // A separating axis: report its negative overlap, so the sign is
            // negative exactly when the boxes are apart.
            if overlap < 0.0 {
                return Some(overlap);
            }
            best = best.min(overlap);
        }
        Some(best)
    }

    #[test]
    fn a_box_resting_flat_on_a_box_gives_its_four_bottom_corners() {
        // Lower box top at z = 0.1; upper box bottom 0.01 below it.
        let lower = at(
            Primitive::Box {
                half: [0.5, 0.5, 0.1],
            },
            [0.0, 0.0, 0.0],
        );
        let upper = at(
            Primitive::Box {
                half: [0.5, 0.5, 0.1],
            },
            [0.0, 0.0, 0.19],
        );
        let contacts = box_box_contacts(&upper, &lower).expect("overlapping");
        assert_eq!(contacts.len(), 4, "{contacts:?}");
        for c in &contacts {
            assert!((c.depth - 0.01).abs() < 1e-9, "{c:?}");
            assert!((c.normal[2] - 1.0).abs() < 1e-9, "{c:?}");
        }
        let total: f64 = contacts.iter().map(|c| c.depth).sum();
        assert!((total - 0.04).abs() < 1e-9);
    }

    #[test]
    fn a_tilted_box_on_a_box_still_gets_contacts_pushing_up() {
        let lower = at(
            Primitive::Box {
                half: [0.5, 0.5, 0.1],
            },
            [0.0, 0.0, 0.0],
        );
        let upper = Placed {
            shape: Primitive::Box {
                half: [0.3, 0.3, 0.1],
            },
            rotation: rot_z(0.4),
            translation: [0.05, 0.0, 0.19],
        };
        let contacts = box_box_contacts(&upper, &lower).expect("overlapping");
        assert!(!contacts.is_empty());
        assert!(contacts.iter().all(|c| c.normal[2] > 0.99), "{contacts:?}");
        assert!(contacts.iter().all(|c| c.depth > 0.0 && c.depth < 0.05));
    }

    #[test]
    fn separated_boxes_give_no_manifold() {
        let a = at(
            Primitive::Box {
                half: [0.5, 0.5, 0.5],
            },
            [0.0, 0.0, 0.0],
        );
        let b = at(
            Primitive::Box {
                half: [0.5, 0.5, 0.5],
            },
            [0.0, 0.0, 1.2],
        );
        assert!(box_box_contacts(&a, &b).is_none());
        assert!(box_sat(&a, &b).is_none());
    }

    #[test]
    fn the_manifold_normal_agrees_with_the_separating_axis_on_random_boxes() {
        let mut rng = Lcg(23);
        let mut checked = 0;
        for case in 0..300 {
            let a = Placed {
                shape: Primitive::Box {
                    half: [
                        rng.range(0.1, 0.6),
                        rng.range(0.1, 0.6),
                        rng.range(0.1, 0.6),
                    ],
                },
                rotation: rng.rotation(),
                translation: [
                    rng.range(-0.6, 0.6),
                    rng.range(-0.6, 0.6),
                    rng.range(-0.6, 0.6),
                ],
            };
            let b = Placed {
                shape: Primitive::Box {
                    half: [
                        rng.range(0.1, 0.6),
                        rng.range(0.1, 0.6),
                        rng.range(0.1, 0.6),
                    ],
                },
                rotation: rng.rotation(),
                translation: [0.0, 0.0, 0.0],
            };
            let exact = sat_depth(&a, &b).unwrap();
            match box_box_contacts(&a, &b) {
                Some(contacts) => {
                    assert!(exact > 0.0, "case {case}: manifold for separated boxes");
                    let (depth, normal) = box_sat(&a, &b).unwrap();
                    assert!((depth - exact).abs() < 1e-9, "case {case}");
                    for c in &contacts {
                        assert!(dot(c.normal, normal) > 1.0 - 1e-9, "case {case}");
                        assert!(c.depth > 0.0, "case {case}");
                    }
                    checked += 1;
                }
                None => assert!(
                    exact <= 1e-9,
                    "case {case}: separated but SAT overlaps {exact}"
                ),
            }
        }
        assert!(checked > 50, "{checked} overlapping cases");
    }

    #[test]
    fn random_overlapping_boxes_match_the_separating_axis_depth() {
        let mut rng = Lcg(11);
        let mut overlapping = 0;
        for case in 0..300 {
            let a = Placed {
                shape: Primitive::Box {
                    half: [
                        rng.range(0.1, 0.6),
                        rng.range(0.1, 0.6),
                        rng.range(0.1, 0.6),
                    ],
                },
                rotation: rng.rotation(),
                translation: [
                    rng.range(-0.6, 0.6),
                    rng.range(-0.6, 0.6),
                    rng.range(-0.6, 0.6),
                ],
            };
            let b = Placed {
                shape: Primitive::Box {
                    half: [
                        rng.range(0.1, 0.6),
                        rng.range(0.1, 0.6),
                        rng.range(0.1, 0.6),
                    ],
                },
                rotation: rng.rotation(),
                translation: [0.0, 0.0, 0.0],
            };
            let exact = sat_depth(&a, &b).unwrap();
            match proximity(&a, &b) {
                Proximity::Overlap(c) => {
                    overlapping += 1;
                    assert!(
                        exact > 0.0,
                        "case {case}: GJK overlap but SAT separates by {exact}"
                    );
                    assert!(
                        (c.depth - exact).abs() < 1e-5,
                        "case {case}: EPA depth {} vs SAT {exact} A={a:?} B={b:?}",
                        c.depth
                    );
                    assert!((norm(c.normal) - 1.0).abs() < 1e-9);
                }
                Proximity::Apart { distance, .. } => {
                    assert!(
                        exact <= 1e-9,
                        "case {case}: GJK apart at {distance} but SAT overlaps by {exact}"
                    );
                }
            }
        }
        assert!(
            overlapping > 50,
            "the sample must contain overlaps ({overlapping})"
        );
    }
    #[test]
    fn the_broad_phase_filters_never_reject_a_touching_pair() {
        // A filter that discards a pair the narrow phase would have reported is
        // a silent loss of contact, so the only property that matters is this
        // one: whenever the shapes actually overlap, neither filter rejects
        // them. Checked over randomised pairs.
        let mut rng = Lcg(23);
        let mut overlaps = 0;
        for case in 0..400 {
            let a = Placed {
                shape: Primitive::Box {
                    half: [
                        rng.range(0.1, 0.4),
                        rng.range(0.1, 0.4),
                        rng.range(0.1, 0.4),
                    ],
                },
                rotation: rng.rotation(),
                translation: [
                    rng.range(-0.6, 0.6),
                    rng.range(-0.6, 0.6),
                    rng.range(-0.6, 0.6),
                ],
            };
            let b = Placed {
                shape: Primitive::Cylinder {
                    radius: rng.range(0.1, 0.3),
                    half_height: rng.range(0.1, 0.4),
                },
                rotation: rng.rotation(),
                translation: [0.0, 0.0, 0.0],
            };
            if let Proximity::Overlap(_) = proximity(&a, &b) {
                overlaps += 1;
                assert!(
                    !spheres_apart(&a, &b, 0.0),
                    "case {case}: bounding spheres rejected an overlapping pair"
                );
                assert!(
                    !aabbs_apart(&a, &b, 0.0),
                    "case {case}: AABBs rejected an overlapping pair"
                );
            }
        }
        assert!(overlaps > 40, "only {overlaps} overlapping cases generated");
    }

    /// The eight corners of an axis-aligned cube with half extent 1.
    fn cube_points() -> Vec<V3> {
        let mut points = Vec::new();
        for x in [-1.0, 1.0] {
            for y in [-1.0, 1.0] {
                for z in [-1.0, 1.0] {
                    points.push([x, y, z]);
                }
            }
        }
        points
    }

    fn cube_topology(points: &[V3]) -> HullTopology {
        let faces = robot_model::hull::hull_faces(points).expect("a cube has a solid hull");
        HullTopology::build(points, &faces)
    }

    #[test]
    fn a_cube_hull_merges_its_triangles_into_six_quads() {
        let points = cube_points();
        let topo = cube_topology(&points);
        assert_eq!(topo.polygons().len(), 6, "a cube has six faces");
        for p in topo.polygons() {
            assert_eq!(p.vertices.len(), 4, "each cube face is a quad: {p:?}");
            // Every vertex of the face lies on the face's own plane.
            let offset = dot(p.normal, points[p.vertices[0]]);
            for &v in &p.vertices {
                assert!(
                    (dot(p.normal, points[v]) - offset).abs() < 1e-12,
                    "face vertex off its plane"
                );
            }
            // The normal is outward: the plane is on the far side of the origin.
            assert!(offset > 0.0, "face normal points inward: {p:?}");
        }
    }

    #[test]
    fn hillclimbing_support_agrees_with_the_exhaustive_scan() {
        // An ellipsoid sampling: every point is a hull vertex, well over the
        // hill-climbing threshold, so the walk is genuinely exercised.
        let mut points = Vec::new();
        let n = 16;
        for i in 0..n {
            for j in 0..n {
                let theta = core::f64::consts::PI * (i as f64 + 0.5) / n as f64;
                let phi = 2.0 * core::f64::consts::PI * (j as f64) / n as f64;
                points.push([
                    0.30 * theta.sin() * phi.cos(),
                    0.12 * theta.sin() * phi.sin(),
                    0.45 * theta.cos(),
                ]);
            }
        }
        assert!(points.len() >= HILLCLIMB_MIN);
        let faces = robot_model::hull::hull_faces(&points).expect("solid hull");
        let topo = HullTopology::build(&points, &faces);
        let mut rng = Lcg(97);
        for case in 0..500 {
            let d = [
                rng.range(-1.0, 1.0),
                rng.range(-1.0, 1.0),
                rng.range(-1.0, 1.0),
            ];
            if norm(d) < 1e-6 {
                continue;
            }
            let walked = hull_support_index(&points, Some(&topo), d);
            let scanned = hull_support_index(&points, None, d);
            // Ties may pick different vertices; the support *value* must agree.
            let (hw, hs) = (dot(points[walked], d), dot(points[scanned], d));
            assert!(
                (hw - hs).abs() <= 1e-12 * hs.abs().max(1.0),
                "case {case}: walk gave {hw}, scan gave {hs} along {d:?}"
            );
        }
    }

    #[test]
    fn a_hull_resting_flat_on_the_plane_gets_a_spanning_manifold() {
        // The cube as a hull, bottom face on z = 0: the manifold must span the
        // face, not report the single deepest vertex — that one-point contact
        // is exactly what could not resist tipping (`specs/07`).
        let points = cube_points();
        let topo = cube_topology(&points);
        let placed = at(
            Primitive::Hull {
                points: &points,
                topo: Some(&topo),
            },
            [0.0, 0.0, 1.0],
        );
        let got = plane_contact_points(&placed, 0);
        assert_eq!(
            got.len(),
            4,
            "a face-down hull rests on four points: {got:?}"
        );
        for (p, r) in &got {
            assert!(
                *r == 0.0 && p[2].abs() < 1e-12,
                "contact off the plane: {p:?}"
            );
        }
        // The four points are the four bottom corners, in some order.
        let mut xy: Vec<(i64, i64)> = got
            .iter()
            .map(|(p, _)| (p[0].round() as i64, p[1].round() as i64))
            .collect();
        xy.sort_unstable();
        assert_eq!(xy, vec![(-1, -1), (-1, 1), (1, -1), (1, 1)]);

        // Without topology the single-point fallback remains, so a degenerate
        // hull keeps the old honest behaviour.
        let bare = at(
            Primitive::Hull {
                points: &points,
                topo: None,
            },
            [0.0, 0.0, 1.0],
        );
        assert_eq!(plane_contact_points(&bare, 0).len(), 1);
    }

    #[test]
    fn a_tilted_hull_touches_the_plane_at_its_deepest_vertex_first() {
        // Rotated 45° about x, the cube meets the plane along an edge: the
        // support vertex plus the manifold vertices filtered by the caller's
        // depth test. The deepest returned point must be the true lowest
        // corner.
        let points = cube_points();
        let topo = cube_topology(&points);
        let s = core::f64::consts::FRAC_1_SQRT_2;
        let placed = Placed {
            shape: Primitive::Hull {
                points: &points,
                topo: Some(&topo),
            },
            rotation: [[1.0, 0.0, 0.0], [0.0, s, -s], [0.0, s, s]],
            translation: [0.0, 0.0, 2.0],
        };
        let got = plane_contact_points(&placed, 0);
        let lowest = got.iter().map(|(p, _)| p[2]).fold(f64::INFINITY, f64::min);
        // The cube's lowest point after the tilt is sqrt(2) below the centre.
        assert!(
            (lowest - (2.0 - 2.0 * s)).abs() < 1e-12,
            "deepest point at {lowest}"
        );
        // The first point is the support vertex itself.
        assert!((got[0].0[2] - lowest).abs() < 1e-12);
    }

    #[test]
    fn hull4_returns_small_polygons_whole_and_spreads_large_ones() {
        // A regular octagon in the plane: hull4 must keep the anchor and pick
        // a well-spread quadrilateral.
        let n = 8;
        let points: Vec<V3> = (0..n)
            .map(|k| {
                let a = 2.0 * core::f64::consts::PI * k as f64 / n as f64;
                [a.cos(), a.sin(), 0.0]
            })
            .collect();
        let poly: Vec<usize> = (0..n).collect();
        let picked = hull4(&poly, &points, 2);
        assert_eq!(picked.len(), 4);
        assert_eq!(picked[0], 2, "the anchor leads");
        let area = {
            let v = |i: usize| points[picked[i]];
            0.5 * norm(cross(sub(v(0), v(2)), sub(v(1), v(3))))
        };
        // The best quadrilateral in a unit octagon is the inscribed square,
        // area 2; the greedy rule must get close to it.
        assert!(area > 1.5, "picked a thin quadrilateral, area {area}");

        let triangle: Vec<usize> = vec![4, 6, 7];
        assert_eq!(hull4(&triangle, &points, 1), vec![6, 7, 4]);
    }
    /// `try_build` refuses a triangulation that does not address its own
    /// vertices instead of indexing past them while building the adjacency
    /// offsets. The caller already treats "no topology" as a legal state.
    #[test]
    fn a_triangulation_that_does_not_address_its_points_has_no_topology() {
        let points: Vec<V3> = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ];
        let good = [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]];
        assert!(HullTopology::try_build(&points, &good).is_some());
        let past_the_end = [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 4]];
        assert!(HullTopology::try_build(&points, &past_the_end).is_none());
    }
}
