struct ChunkInfo {
    // Use vec4 to match the Rust-side uniform layout (vec4-aligned)
    chunk_pos: vec4<f32>,
    // camera position in world-space (vec4) for view-dependent culling/lighting
    camera_pos: vec4<f32>,
    // size_x is the X/Z dimension (CHUNK_SIZE), size_y is the vertical (CHUNK_HEIGHT)
    size_x: u32,
    size_y: u32,
    lod: u32,
}

struct Vertex {
    // Store position/normal as vec4 so storage layout matches the Rust GpuVertex (two vec4s)
    position: vec4<f32>,
    normal: vec4<f32>,
}

@group(0) @binding(0) var<storage, read_write> density_field: array<f32>;
@group(0) @binding(1) var<storage, read_write> vertices: array<Vertex>; // final triangle vertices
@group(0) @binding(2) var<storage, read_write> vertex_count: atomic<u32>; // atomic counter for final vertices
@group(0) @binding(3) var<uniform> chunk_info: ChunkInfo;
@group(0) @binding(4) var<storage, read_write> indirect_args: array<u32>;
// per-cell dual vertex buffer (one vec4 per cell; w>0 -> valid)
@group(0) @binding(5) var<storage, read_write> cell_vertices: array<vec4<f32>>;

const ISO: f32 = 0.0;

fn edge_interp(p0: vec3<f32>, p1: vec3<f32>, v0: f32, v1: f32) -> vec3<f32> {
    // Linear interp where sign change occurs
    let denom = (v0 - v1);
    if (abs(denom) < 1e-6) {
        return (p0 + p1) * 0.5;
    }
    let t = v0 / denom; // solves v0 + t*(v1-v0) == 0 -> t = v0/(v0-v1)
    return p0 + (p1 - p0) * t;
}

fn corner_pos(local: vec3<f32>) -> vec3<f32> {
    return chunk_info.chunk_pos.xyz + local;
}

fn estimate_normal(pos: vec3<f32>) -> vec3<f32> {
    // central differences on the density field
    let eps: f32 = 0.01;
    let dx = sample_density(pos + vec3<f32>(eps, 0.0, 0.0)) - sample_density(pos - vec3<f32>(eps, 0.0, 0.0));
    let dy = sample_density(pos + vec3<f32>(0.0, eps, 0.0)) - sample_density(pos - vec3<f32>(0.0, eps, 0.0));
    let dz = sample_density(pos + vec3<f32>(0.0, 0.0, eps)) - sample_density(pos - vec3<f32>(0.0, 0.0, eps));
    var n = vec3<f32>(dx, dy, dz);
    let len = length(n);
    if (len <= 1e-6) {
        return vec3<f32>(0.0, 1.0, 0.0);
    }
    return n / len;
}

fn sample_density(pos: vec3<f32>) -> f32 {
    // Multi-octave terrain with caves (original behavior kept for non-debug)
    let terrain = 20.0 + fbm(pos * 0.02) * 25.0 + fbm(pos * 0.1) * 5.0;
    let cave_noise = fbm(pos * 0.08);
    let cave_threshold = 0.6;
    let cave_factor = smoothstep(cave_threshold - 0.1, cave_threshold + 0.1, abs(cave_noise));
    let base_density = pos.y - terrain;
    if (pos.y < terrain - 5.0 && cave_factor < 0.3) {
        return -1.0;
    }
    return base_density;
}

fn fbm(p: vec3<f32>) -> f32 {
    var value: f32 = 0.0;
    var amplitude: f32 = 0.5;
    var frequency: f32 = 1.0;
    var pos: vec3<f32> = p;
    for (var i: i32 = 0; i < 4; i = i + 1) {
        value = value + amplitude * noise3d(pos * frequency);
        frequency = frequency * 2.0;
        amplitude = amplitude * 0.5;
    }
    return value;
}

fn noise3d(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = hash3d(i + vec3(0.0, 0.0, 0.0));
    let b = hash3d(i + vec3(1.0, 0.0, 0.0));
    let c = hash3d(i + vec3(0.0, 1.0, 0.0));
    let d = hash3d(i + vec3(1.0, 1.0, 0.0));
    let e = hash3d(i + vec3(0.0, 0.0, 1.0));
    let f2 = hash3d(i + vec3(1.0, 0.0, 1.0));
    let g = hash3d(i + vec3(0.0, 1.0, 1.0));
    let h = hash3d(i + vec3(1.0, 1.0, 1.0));
    return mix(
        mix(mix(a, b, u.x), mix(c, d, u.x), u.y),
        mix(mix(e, f2, u.x), mix(g, h, u.x), u.y),
        u.z
    ) * 2.0 - 1.0;
}

fn hash3d(p: vec3<f32>) -> f32 {
    var p3 = fract(p * 0.1031);
    p3 = p3 + dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

// write a triangle into the final vertex buffer using smooth per-vertex normals
fn add_triangle(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>) {
    // Backface cull the triangle based on a face normal and camera position
    let face_normal = normalize(cross(b - a, c - a));
    let centroid = (a + b + c) / 3.0;
    let cam = chunk_info.camera_pos.xyz;
    let view_dir = normalize(cam - centroid);
    // If the face normal points away from the camera, skip emitting the triangle
    if (dot(face_normal, view_dir) <= 0.0) {
        return;
    }

    // Simple per-triangle ambient occlusion: sample density along the normal in a few steps
    var occ: f32 = 0.0;
    let steps: i32 = 4;
    let step_size: f32 = 0.5;
    for (var si: i32 = 1; si <= steps; si = si + 1) {
        let t = f32(si) * step_size;
        let spos = centroid + face_normal * t;
        // if density is negative (solid), it contributes occlusion
        let d = sample_density(spos);
        if (d < 0.0) {
            occ = occ + clamp(-d * 0.25, 0.0, 1.0);
        }
    }
    let ao = clamp(1.0 - occ / f32(steps), 0.0, 1.0);

    let idx = atomicAdd(&vertex_count, 3u);
    let pA = vec4<f32>(a, 1.0);
    let pB = vec4<f32>(b, 1.0);
    let pC = vec4<f32>(c, 1.0);
    // compute per-vertex normals from the density field (smooth shading) and store AO in w
    let nA = estimate_normal(a);
    let nB = estimate_normal(b);
    let nC = estimate_normal(c);
    // store AO in normal.w scaled to [0,0.5] so it doesn't conflict with debug marker (>0.5)
    let ao_scaled = ao * 0.5;
    vertices[idx] = Vertex(pA, vec4<f32>(nA, ao_scaled));
    vertices[idx + 1u] = Vertex(pB, vec4<f32>(nB, ao_scaled));
    vertices[idx + 2u] = Vertex(pC, vec4<f32>(nC, ao_scaled));
}

// Pass 1: for each cell compute a dual vertex (surface-net style)
@compute @workgroup_size(4, 4, 4)
fn generate_vertices(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let size_x = chunk_info.size_x;
    let size_y = chunk_info.size_y;
    if (global_id.x >= size_x || global_id.y >= size_y || global_id.z >= size_x) {
        return;
    }
    let ix = global_id.x;
    let iy = global_id.y;
    let iz = global_id.z;
    let size_x_u = size_x;
    let row = size_x_u * size_x_u;
    let idx = iy * row + iz * size_x_u + ix;

    // sample corner densities for this cell
    let base = chunk_info.chunk_pos.xyz + vec3<f32>(f32(ix), f32(iy), f32(iz));
    let c0 = sample_density(base + vec3<f32>(0.0, 0.0, 0.0));
    let c1 = sample_density(base + vec3<f32>(1.0, 0.0, 0.0));
    let c2 = sample_density(base + vec3<f32>(0.0, 1.0, 0.0));
    let c3 = sample_density(base + vec3<f32>(1.0, 1.0, 0.0));
    let c4 = sample_density(base + vec3<f32>(0.0, 0.0, 1.0));
    let c5 = sample_density(base + vec3<f32>(1.0, 0.0, 1.0));
    let c6 = sample_density(base + vec3<f32>(0.0, 1.0, 1.0));
    let c7 = sample_density(base + vec3<f32>(1.0, 1.0, 1.0));

    // quick rejection: all same sign -> no surface in this cell
    let all_pos = (c0 >= ISO) && (c1 >= ISO) && (c2 >= ISO) && (c3 >= ISO) && (c4 >= ISO) && (c5 >= ISO) && (c6 >= ISO) && (c7 >= ISO);
    let all_neg = (c0 < ISO) && (c1 < ISO) && (c2 < ISO) && (c3 < ISO) && (c4 < ISO) && (c5 < ISO) && (c6 < ISO) && (c7 < ISO);
    if (all_pos || all_neg) {
        // mark invalid
        cell_vertices[idx] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        return;
    }

    // edges of the cube (12) - each edge is pair of corner indices and corner offsets
    var intersections: array<vec3<f32>, 12>;
    var icount: u32 = 0u;

    // define corner positions
    let p0 = base + vec3<f32>(0.0, 0.0, 0.0);
    let p1 = base + vec3<f32>(1.0, 0.0, 0.0);
    let p2 = base + vec3<f32>(0.0, 1.0, 0.0);
    let p3 = base + vec3<f32>(1.0, 1.0, 0.0);
    let p4 = base + vec3<f32>(0.0, 0.0, 1.0);
    let p5 = base + vec3<f32>(1.0, 0.0, 1.0);
    let p6 = base + vec3<f32>(0.0, 1.0, 1.0);
    let p7 = base + vec3<f32>(1.0, 1.0, 1.0);

    // check 12 edges — inline push logic (WGSL doesn't allow nested fn)
    if ((c0 < ISO) != (c1 < ISO)) { intersections[icount] = edge_interp(p0, p1, c0, c1); icount = icount + 1u; }
    if ((c2 < ISO) != (c3 < ISO)) { intersections[icount] = edge_interp(p2, p3, c2, c3); icount = icount + 1u; }
    if ((c4 < ISO) != (c5 < ISO)) { intersections[icount] = edge_interp(p4, p5, c4, c5); icount = icount + 1u; }
    if ((c6 < ISO) != (c7 < ISO)) { intersections[icount] = edge_interp(p6, p7, c6, c7); icount = icount + 1u; }

    if ((c0 < ISO) != (c2 < ISO)) { intersections[icount] = edge_interp(p0, p2, c0, c2); icount = icount + 1u; }
    if ((c1 < ISO) != (c3 < ISO)) { intersections[icount] = edge_interp(p1, p3, c1, c3); icount = icount + 1u; }
    if ((c4 < ISO) != (c6 < ISO)) { intersections[icount] = edge_interp(p4, p6, c4, c6); icount = icount + 1u; }
    if ((c5 < ISO) != (c7 < ISO)) { intersections[icount] = edge_interp(p5, p7, c5, c7); icount = icount + 1u; }

    if ((c0 < ISO) != (c4 < ISO)) { intersections[icount] = edge_interp(p0, p4, c0, c4); icount = icount + 1u; }
    if ((c1 < ISO) != (c5 < ISO)) { intersections[icount] = edge_interp(p1, p5, c1, c5); icount = icount + 1u; }
    if ((c2 < ISO) != (c6 < ISO)) { intersections[icount] = edge_interp(p2, p6, c2, c6); icount = icount + 1u; }
    if ((c3 < ISO) != (c7 < ISO)) { intersections[icount] = edge_interp(p3, p7, c3, c7); icount = icount + 1u; }

    // average intersections to get a dual vertex (surface net)
    // If no intersections, mark invalid
    if (icount == 0u) {
        cell_vertices[idx] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        return;
    }

    // Simple robust fallback: average intersections to get the dual vertex (surface-net style)
    var avg: vec3<f32> = vec3<f32>(0.0, 0.0, 0.0);
    for (var i: u32 = 0u; i < icount; i = i + 1u) {
        avg = avg + intersections[i];
    }
    avg = avg / f32(icount);

    // store dual vertex (world position) with w=1.0 to mark valid
    cell_vertices[idx] = vec4<f32>(avg, 1.0);
}

// Pass 2: connect neighboring cell vertices into quads (two triangles) and write into final buffer
@compute @workgroup_size(4, 4, 4)
fn emit_triangles(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let size_x = chunk_info.size_x;
    let size_y = chunk_info.size_y;
    if (global_id.x >= size_x || global_id.y >= size_y || global_id.z >= size_x) {
        return;
    }
    let ix = global_id.x;
    let iy = global_id.y;
    let iz = global_id.z;
    let sx = size_x;
    let row = sx * sx;
    let idx = iy * row + iz * sx + ix;

    // We'll emit faces in +X, +Y and +Z directions when inside bounds and when topology indicates a boundary.
    // For each face we gather four cell-vertices and emit two triangles if all four are valid and the
    // sign boundary crosses between the two cells that share the face.

    // +X face: emit a quad if all four cell-vertices are valid
    if (ix + 1u < size_x && iy + 1u < size_y && iz + 1u < size_x) {
        let a = idx; // (ix,iy,iz)
        let b = iy * row + (iz + 1u) * sx + ix; // (ix,iy,iz+1)
        let c = (iy + 1u) * row + (iz + 1u) * sx + ix; // (ix,iy+1,iz+1)
        let d = (iy + 1u) * row + iz * sx + ix; // (ix,iy+1,iz)
        // Emit face whenever all four dual vertices are valid (w > 0.5)
        if (cell_vertices[a].w > 0.5 && cell_vertices[b].w > 0.5 && cell_vertices[c].w > 0.5 && cell_vertices[d].w > 0.5) {
            add_triangle(cell_vertices[a].xyz, cell_vertices[b].xyz, cell_vertices[c].xyz);
            add_triangle(cell_vertices[a].xyz, cell_vertices[c].xyz, cell_vertices[d].xyz);
        }
    }

    // +Y face: emit when four cell-vertices around the face are all valid
    if (ix + 1u < size_x && iy + 1u < size_y && iz + 1u < size_x) {
        let v0 = idx;
        let v1 = iy * row + iz * sx + (ix + 1u);
        let v2 = iy * row + (iz + 1u) * sx + (ix + 1u);
        let v3 = iy * row + (iz + 1u) * sx + ix;
        if (cell_vertices[v0].w > 0.5 && cell_vertices[v1].w > 0.5 && cell_vertices[v2].w > 0.5 && cell_vertices[v3].w > 0.5) {
            add_triangle(cell_vertices[v0].xyz, cell_vertices[v1].xyz, cell_vertices[v2].xyz);
            add_triangle(cell_vertices[v0].xyz, cell_vertices[v2].xyz, cell_vertices[v3].xyz);
        }
    }

    // +Z face: emit when four cell-vertices around the face are all valid
    if (ix + 1u < size_x && iy + 1u < size_y && iz + 1u < size_x) {
        let u0 = idx;
        let u1 = iy * row + iz * sx + (ix + 1u);
        let u2 = (iy + 1u) * row + iz * sx + (ix + 1u);
        let u3 = (iy + 1u) * row + iz * sx + ix;
        if (cell_vertices[u0].w > 0.5 && cell_vertices[u1].w > 0.5 && cell_vertices[u2].w > 0.5 && cell_vertices[u3].w > 0.5) {
            add_triangle(cell_vertices[u0].xyz, cell_vertices[u1].xyz, cell_vertices[u2].xyz);
            add_triangle(cell_vertices[u0].xyz, cell_vertices[u2].xyz, cell_vertices[u3].xyz);
        }
    }


    // Sparse ghost voxel support: only emit when on the positive chunk face and only for a
    // coarse grid (stride) so ghosts don't overwhelm the scene. This reduces z-fighting and
    // prevents filling the screen when many cells are invalid.
    // Emit only on positive boundaries: ix+1==size_x (+X), iy+1==size_y (+Y), iz+1==size_x (+Z).
    // Use a stride to make ghosts very sparse (every 16th cell by default).
    let sparse_stride: u32 = 16u;
    let is_pos_x_boundary = (ix + 1u == size_x);
    let is_pos_y_boundary = (iy + 1u == size_y);
    let is_pos_z_boundary = (iz + 1u == size_x);

    // Only consider sparse ghost emission when this cell is invalid (no dual-vertex).
    // Restrict ghosts to the bottom layer (iy == 0) so we don't place ghost faces throughout the tall chunk.
    if (cell_vertices[idx].w <= 0.05 && iy == 0u) {
        // Check per-face conditions and a simple stride-based sparsity test.
        let base = chunk_info.chunk_pos.xyz + vec3<f32>(f32(ix), f32(iy), f32(iz));
        let eps: f32 = 0.005;
        // Only emit ghosts if the cell is near the isosurface; sample the center density
        // and skip ghosts in deep air/underground where density is far from zero.
        let center_density = sample_density(base + vec3<f32>(0.5, 0.5, 0.5));
        // Tighten threshold so only very close-to-surface cells produce ghosts
        let ghost_threshold: f32 = 0.2; // only emit ghosts when |density| < threshold
        // Also require the cell center to be at or below the surface (avoid ghosts in air above terrain)
        if (abs(center_density) >= ghost_threshold || center_density > 0.1) { return; }

        // +X face: emit if on +X boundary and sparse condition holds (use iz,iy for pattern)
        if (is_pos_x_boundary && ((iz & (sparse_stride - 1u)) == 0u) && ((iy & (sparse_stride - 1u)) == 0u)) {
            let x = base.x + 1.0 - eps;
            let a0 = vec3<f32>(x, base.y, base.z);
            let a1 = vec3<f32>(x, base.y, base.z + 1.0);
            let a2 = vec3<f32>(x, base.y + 1.0, base.z + 1.0);
            let a3 = vec3<f32>(x, base.y + 1.0, base.z);
            add_triangle(a0, a1, a2);
            add_triangle(a0, a2, a3);
        }

        // +Y ghost emission removed to avoid floating faces above surface

        // +Z face: emit if on +Z boundary and sparse condition holds (use ix,iy for pattern)
        if (is_pos_z_boundary && ((ix & (sparse_stride - 1u)) == 0u) && ((iy & (sparse_stride - 1u)) == 0u)) {
            let z = base.z + 1.0 - eps;
            let c0 = vec3<f32>(base.x, base.y, z);
            let c1 = vec3<f32>(base.x + 1.0, base.y, z);
            let c2 = vec3<f32>(base.x + 1.0, base.y + 1.0, z);
            let c3 = vec3<f32>(base.x, base.y + 1.0, z);
            add_triangle(c0, c1, c2);
            add_triangle(c0, c2, c3);
        }
    }
}