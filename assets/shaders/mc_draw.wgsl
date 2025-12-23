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
fn value_noise2d(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);

    let a = hash(vec3<f32>(i.x, i.y, 0.0)).x;
    let b = hash(vec3<f32>(i.x + 1.0, i.y, 0.0)).x;
    let c = hash(vec3<f32>(i.x, i.y + 1.0, 0.0)).x;
    let d = hash(vec3<f32>(i.x + 1.0, i.y + 1.0, 0.0)).x;

    let ab = mix(a, b, u.x);
    let cd = mix(c, d, u.x);
    return mix(ab, cd, u.y);
}

fn fbm(p: vec2<f32>) -> f32 {
    var f = 0.0;
    var amp = 0.5;
    var freq = 1.0;
    for (var i = 0; i < 5; i = i + 1) {
        f = f + amp * value_noise2d(p * freq);
        freq = freq * 2.0;
        amp = amp * 0.5;
    }
    return f;
}

fn triplanar_fbm(p: vec3<f32>, n: vec3<f32>) -> f32 {
    let weights = abs(n);
    let total = weights.x + weights.y + weights.z;
    let w = weights / total;
    let scale = 0.12;
    let v_x = fbm((p.yz) * scale);
    let v_y = fbm((p.xz) * scale);
    let v_z = fbm((p.xy) * scale);
    return v_x * w.x + v_y * w.y + v_z * w.z;
}

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    let normal = normalize(in.world_normal);
    let pos = in.world_pos;

    // Slope and Height
    let slope = dot(normal, vec3<f32>(0.0, 1.0, 0.0));
    let height = pos.y;

    // Palette
    let col_rock_dark = vec3<f32>(0.15, 0.12, 0.10);
    let col_rock_light = vec3<f32>(0.4, 0.35, 0.3);
    let col_grass = vec3<f32>(0.15, 0.35, 0.12);
    let col_snow = vec3<f32>(0.9, 0.95, 1.0);

    // FBM noise for material blending and color variation
    let n = triplanar_fbm(pos, normal);

    // Material blending
    var albedo = mix(col_rock_dark, col_rock_light, n * 0.5 + 0.5);

    // Grass: lower, flatter, and noisy
    let grass_mask = smoothstep(0.7, 0.95, slope) * smoothstep(100.0, 35.0, height + n * 1.0);
    albedo = mix(albedo, col_grass, grass_mask);

    // Snow: higher, less steep, and noisy
    let snow_mask = smoothstep(90.0, 110.0, height + n * 15.0) * smoothstep(0.3, 0.8, slope + n * 0.2);
    albedo = mix(albedo, col_snow, snow_mask);

    // Lighting
    let sun_dir = normalize(vec3<f32>(-0.5, 0.8, -0.4));
    let diff = max(dot(normal, sun_dir), 0.0);
    let ambient = vec3<f32>(0.1, 0.15, 0.2);
    let light = ambient + vec3<f32>(1.0, 0.95, 0.8) * diff;

    var color = albedo * light;
    let view_dir = normalize(pos); // Approximate view direction
    let sky = sky_color(view_dir);
    let clouds = mix(sky, vec3<f32>(1.0, 0.98, 1.0), 0.5 * cloud_mask(pos + vec3<f32>(0.0, 200.0, 0.0)));

    // Blend sky/clouds if looking above the horizon
    let sky_factor = smoothstep(0.0, 0.2, normal.y);
    color = mix(clouds, color, sky_factor);
    // Exponential Fog
    let fog_density = 0.0025;
    let fog_dist = in.depth + 20.0;
    let fog_factor = 1.0 / exp(pow(fog_dist * fog_density, 2.0));
    let fog_color = vec3<f32>(0.6, 0.7, 0.8);

    color = mix(fog_color, color, clamp(fog_factor, 0.0, 1.0));

    // Gamma Correction
    return vec4<f32>(aces_tonemap(color), 1.0);
}
fn sky_color(view_dir: vec3<f32>) -> vec3<f32> {
    // Simple gradient: horizon to zenith
    let t = clamp(view_dir.y * 0.5 + 0.5, 0.0, 1.0);
    let horizon = vec3<f32>(0.68, 0.85, 1.0);
    let zenith = vec3<f32>(0.3, 0.5, 0.85);
    return mix(horizon, zenith, t);
}

fn cloud_mask(pos: vec3<f32>) -> f32 {
    // World-space FBM clouds, adjust scale for effect
    let cloud = fbm(pos.xz * 0.0005 + vec2<f32>(0.0, 0.0));
    return smoothstep(0.5, 0.8, cloud);
}


fn aces_tonemap(color: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((color * (a * color + b)) / (color * (c * color + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}
fn hash(p: vec3<f32>) -> vec3<f32> {
    var p3 = fract(p * vec3<f32>(.1031, .1030, .0973));
    p3 += dot(p3, p3.yxz + 33.33);
    return fract((p3.xxy + p3.yxx) * p3.zyx);
}
//
//// Triplanar noise sampling for "texturing" without UVs
//fn triplanar_noise(p: vec3<f32>, n: vec3<f32>) -> f32 {
//    let weights = abs(n);
//    let total = weights.x + weights.y + weights.z;
//    let w = weights / total;
//
//    // Scale the noise frequency
//    let scale = 0.2;
//    let v_x = hash(p * scale).x; // Replace with texture sample if you have textures
//    let v_y = hash(p * scale).y;
//    let v_z = hash(p * scale).z;
//
//    return v_x * w.x + v_y * w.y + v_z * w.z;
//}
//
//@fragment
//fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
//    let normal = normalize(in.world_normal);
//    let pos = in.world_pos;
//
//    // 1. Calculate Slope and Height
//    let slope = dot(normal, vec3<f32>(0.0, 1.0, 0.0));
//    let height = pos.y;
//
//    // 2. Define Palette
//    let col_rock_dark = vec3<f32>(0.15, 0.12, 0.10);
//    let col_rock_light = vec3<f32>(0.4, 0.35, 0.3);
//    let col_grass = vec3<f32>(0.1, 0.35, 0.15);
//    let col_snow = vec3<f32>(0.9, 0.95, 1.0);
//
//    // 3. Noise Texture
//
//    // 4. Mix Materials
//    // Base Rock
//    var albedo = col_rock_dark;
//
//    // Grass blending (only on flat surfaces, lower altitudes)
//    if ((height < 40.0 & slope> 0.8) | height*slope > 50.0) {
//        albedo = col_grass;
//    }
//
//
//    // Snow sits on top (slope check)
//    if ((height > 80.0 & slope>0.4 )| ( height*slope > 40.0)) {
//        albedo = col_snow;
//    }
//
//    // 5. Lighting
//    let sun_dir = normalize(vec3<f32>(-0.5, 0.8, -0.4));
//    let diff = max(dot(normal, sun_dir), 0.0);
//    let ambient = vec3<f32>(0.1, 0.15, 0.2); // Blue-ish ambient (sky)
//    let light = ambient + vec3<f32>(1.0, 0.95, 0.8) * diff;
//
//    var color = albedo * light;
//
//    // 6. Exponential Fog (Depth cue)
//    let fog_density = 0.005;
//    let fog_dist = in.depth+20.0;
//    let fog_factor = 1.0 / exp(pow(fog_dist * fog_density, 2.0));
//    let fog_color = vec3<f32>(0.6, 0.7, 0.8);
//
//    color = mix(fog_color, color, clamp(fog_factor, 0.0, 1.0));
//
//    // Gamma Correction
//    return vec4<f32>(pow(color, vec3<f32>(1.0/2.2)), 1.0);
//}