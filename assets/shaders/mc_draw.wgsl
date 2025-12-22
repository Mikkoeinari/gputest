struct GpuVertex {
    position: vec4<f32>,
    normal: vec4<f32>,
};

// Expand the View struct if needed by Bevy later; we only use view_proj here
struct View {
    view_proj: mat4x4<f32>,
};

@group(0) @binding(0) var<storage, read> vertices: array<GpuVertex>;
@group(1) @binding(0) var<uniform> view: View;

// Parameters to control height-based coloring and contrast
const MIN_H: f32 = -20.0; // height mapped to "low" color
const MAX_H: f32 = 80.0;  // height mapped to "high" color
// Debug: when true, color by normal (n*0.5+0.5) so face orientation is visible
const DEBUG_NORMALS: bool = false;


fn clamp01(x: f32) -> f32 {
    return clamp(x, 0.0, 1.0);
}

fn height_t(h: f32) -> f32 {
    // normalize height into [0,1] and apply a smoothstep for nicer gradation
    let t = clamp01((h - MIN_H) / (MAX_H - MIN_H));
    // smoothstep approximation: t*t*(3-2*t)
    return t * t * (3.0 - 2.0 * t);
}

fn height_color(h: f32) -> vec3<f32> {
    // Map low->high heights to a color gradient (dark bluish valleys -> grassy -> pale rock)
    let t = height_t(h);
    let low_col = vec3<f32>(0.10, 0.18, 0.28);   // valley color (damp/dark)
    let mid_col = vec3<f32>(0.18, 0.65, 0.22);   // mid/grass
    let high_col = vec3<f32>(0.85, 0.85, 0.72);  // high rock/snow-ish

    // Two-stage blend: low->mid for first half, mid->high for second half
    if (t < 0.5) {
        let tt = t * 2.0;
        return low_col * (1.0 - tt) + mid_col * tt;
    } else {
        let tt = (t - 0.5) * 2.0;
        return mid_col * (1.0 - tt) + high_col * tt;
    }
}

fn shaded_color(world_pos: vec3<f32>, normal: vec3<f32>) -> vec3<f32> {
    // Base color from height
    let base = height_color(world_pos.y);

    // Simple Lambert lighting
    let n = normalize(normal);
    let LIGHT_DIR: vec3<f32> = normalize(vec3<f32>(-0.5, 0.8, -0.3));
    let lambert = max(dot(n, LIGHT_DIR), 0.0);
    let ambient: f32 = 0.28;
    let light = ambient + lambert * 0.72;

    // Emphasize valleys by darkening lower heights a bit more (contrast)
    let t = height_t(world_pos.y);
    let valley_factor = 0.6 + 0.4 * t; // low t -> 0.6 (darker), high t -> 1.0

    // Emphasize slopes: faces with low normal.y (steeper) get a small darkening
    let slope_factor = 0.5 + 0.5 * n.y; // n.y=1 =>1.0, n.y=0 =>0.5

    let final_color = base * light * valley_factor * slope_factor;
    // subtle gamma correction to keep contrast readable
    return pow(final_color, vec3<f32>(1.0 / 2.2));
}

fn position_world_to_clip(view: View, world_pos: vec3<f32>) -> vec4<f32> {
    return view.view_proj * vec4<f32>(world_pos, 1.0);
}

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) color: vec3<f32>,
};

@vertex
fn vertex(@builtin(vertex_index) vertex_index: u32) -> VertexOutput {
    let v = vertices[vertex_index];
    var out: VertexOutput;
    // If normal.w is set (> 0.5) the vertex position is already in clip space
    // (we use this as a marker for debug vertices). Otherwise, transform from
    // world -> clip using the view uniform.
    if (v.normal.w > 0.5) {
        out.clip_position = v.position;
        // keep debug triangle clearly visible
        out.color = vec3<f32>(0.9, 0.2, 0.2);
    } else {
        let world_pos = v.position.xyz;
        out.clip_position = position_world_to_clip(view, world_pos);
        // Compute color based on world height and normal so valleys/slope contrast is visible
        // Recover AO stored in normal.w (scaled to [0,0.5]); double it to get approx AO in [0,1]
        let ao = clamp(v.normal.w * 2.0, 0.0, 1.0);
        let base_color = shaded_color(world_pos, v.normal.xyz);
        // modulate final color with AO (darken)
        out.color = base_color * (0.6 + 0.4 * ao);
        if (DEBUG_NORMALS) {
            let ncol = normalize(v.normal.xyz) * 0.5 + vec3<f32>(0.5);
            out.color = ncol;
        }
    }
    return out;
}

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    return vec4<f32>(in.color, 1.0);
}