struct GpuVertex {
    position: vec4<f32>,
    normal: vec4<f32>,
};

struct View {
    view_proj: mat4x4<f32>,
    // Add view_position if your Rust struct supports it, otherwise we approximate
};

@group(0) @binding(0) var<storage, read> vertices: array<GpuVertex>;
@group(1) @binding(0) var<uniform> view: View;

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) depth: f32,
};

@vertex
fn vertex(@builtin(vertex_index) vertex_index: u32) -> VertexOutput {
    let v = vertices[vertex_index];
    var out: VertexOutput;

    out.world_pos = v.position.xyz;
    out.world_normal = normalize(v.normal.xyz); // Ensure normalized
    out.clip_position = view.view_proj * vec4<f32>(v.position.xyz, 1.0);
    out.depth = out.clip_position.w;

    return out;
}

// --- Procedural Coloring ---

fn hash(p: vec3<f32>) -> vec3<f32> {
    var p3 = fract(p * vec3<f32>(.1031, .1030, .0973));
    p3 += dot(p3, p3.yxz + 33.33);
    return fract((p3.xxy + p3.yxx) * p3.zyx);
}

// Triplanar noise sampling for "texturing" without UVs
fn triplanar_noise(p: vec3<f32>, n: vec3<f32>) -> f32 {
    let weights = abs(n);
    let total = weights.x + weights.y + weights.z;
    let w = weights / total;

    // Scale the noise frequency
    let scale = 0.2;
    let v_x = hash(p * scale).x; // Replace with texture sample if you have textures
    let v_y = hash(p * scale).y;
    let v_z = hash(p * scale).z;

    return v_x * w.x + v_y * w.y + v_z * w.z;
}

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    let normal = normalize(in.world_normal);
    let pos = in.world_pos;

    // 1. Calculate Slope and Height
    let slope = dot(normal, vec3<f32>(0.0, 1.0, 0.0));
    let height = pos.y;

    // 2. Define Palette
    let col_rock_dark = vec3<f32>(0.15, 0.12, 0.10);
    let col_rock_light = vec3<f32>(0.4, 0.35, 0.3);
    let col_grass = vec3<f32>(0.1, 0.35, 0.15);
    let col_snow = vec3<f32>(0.9, 0.95, 1.0);

    // 3. Noise Texture

    // 4. Mix Materials
    // Base Rock
    var albedo = col_rock_dark;

    // Grass blending (only on flat surfaces, lower altitudes)
    if ((height < 40.0 & slope> 0.8) | height*slope > 50.0) {
        albedo = col_grass;
    }


    // Snow sits on top (slope check)
    if ((height > 80.0 & slope>0.4 )| ( height*slope > 40.0)) {
        albedo = col_snow;
    }

    // 5. Lighting
    let sun_dir = normalize(vec3<f32>(-0.5, 0.8, -0.4));
    let diff = max(dot(normal, sun_dir), 0.0);
    let ambient = vec3<f32>(0.1, 0.15, 0.2); // Blue-ish ambient (sky)
    let light = ambient + vec3<f32>(1.0, 0.95, 0.8) * diff;

    var color = albedo * light;

    // 6. Exponential Fog (Depth cue)
    let fog_density = 0.005;
    let fog_dist = in.depth+20.0;
    let fog_factor = 1.0 / exp(pow(fog_dist * fog_density, 2.0));
    let fog_color = vec3<f32>(0.6, 0.7, 0.8);

    color = mix(fog_color, color, clamp(fog_factor, 0.0, 1.0));

    // Gamma Correction
    return vec4<f32>(pow(color, vec3<f32>(1.0/2.2)), 1.0);
}