use bevy::prelude::*;
use bevy::render::render_resource::*;
use bevy::render::renderer::{RenderDevice, RenderQueue};
use bevy::render::render_graph::{self, RenderGraphContext, RenderLabel};
use bevy::render::{Render, RenderApp};
use std::collections::{HashMap, HashSet};
use bevy::core_pipeline::core_3d::graph::{Core3d, Node3d};
use bevy::diagnostic::FrameTimeDiagnosticsPlugin;
use bevy::input::mouse::MouseMotion;
use bevy::render::view::{ExtractedView, ViewDepthTexture, ViewTarget, ViewUniformOffset};
use bevy::render::camera::ExtractedCamera;
use bevy::render::render_graph::RenderGraphExt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

// Chunks that need compute this frame (populated by prepare_gpu_chunks when new chunks are created).
#[derive(Resource, Default, Debug)]
struct PendingCompute(std::collections::HashSet<IVec3>);

// Event emitted by the main app when a chunk is despawned and needs GPU reset/cleanup
#[derive(Event, Debug)]
struct ChunkResetEvent(pub IVec3);

// When prepare allocates buffers for a chunk it will insert the position into this set
// so the compute node will dispatch the GPU mesh generation exactly once per prepared chunk.
#[derive(Resource, Debug)]
struct ComputePendingOnGpu(Mutex<HashSet<IVec3>>);

impl Default for ComputePendingOnGpu {
    fn default() -> Self { ComputePendingOnGpu(Mutex::new(HashSet::new())) }
}

// Chunks that have finished compute and are ready for rendering (optional usage)
#[derive(Resource, Default, Debug)]
struct ReadyChunks(std::collections::HashSet<IVec3>);

// Minimal reset item holding GPU buffer handles required by the reset compute shader
#[derive(Debug)]
struct ResetItem {
    pub pos: IVec3,
    pub counter_buffer: Buffer,
    pub indirect_buffer: Buffer,
}

#[derive(Resource, Default, Debug)]
struct ResetQueue(pub Vec<ResetItem>);

// Per-frame flag to ensure compute+reset run exactly once per frame (not once per view).
#[derive(Resource, Debug)]
struct ComputeIssued(AtomicBool);

impl Default for ComputeIssued {
    fn default() -> Self {
        ComputeIssued(AtomicBool::new(false))
    }
}

// Clears the per-frame compute-issued flag in the extract stage so the render-phase
// compute node will run exactly once per frame.
fn clear_compute_issued(mut issued: ResMut<ComputeIssued>) {
    issued.0.store(false, Ordering::SeqCst);
}

fn main() {
    App::new()
        .add_plugins(FrameTimeDiagnosticsPlugin::default())
        .add_plugins(DefaultPlugins)
        .add_plugins(VoxelTerrainPlugin)
        .add_systems(Startup, setup)
        .add_systems(Update, (update_camera, update_chunks, update_ui))
        .run();
}

pub struct VoxelTerrainPlugin;

impl Plugin for VoxelTerrainPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<ChunkManager>()
            .init_resource::<TerrainStats>();

        let render_app = app.sub_app_mut(RenderApp);
        // Register our render node into the core 3d subgraph so it runs during the main pass sequence.
        // We'll attach it to `Node3d::MainOpaquePass` so it runs during the main opaque pass.
        // Register the view node to run during the main opaque pass so it runs with the main pipeline.
        // Register compute node to run at the start of the main pass (before drawing)
        render_app.add_render_graph_node::<bevy::render::render_graph::ViewNodeRunner<VoxelComputeNode>>(Core3d, Node3d::StartMainPass);
        render_app.add_render_graph_node::<bevy::render::render_graph::ViewNodeRunner<VoxelRenderNode>>(Core3d, Node3d::MainOpaquePass);
        // Compute dispatch will be performed inside the render ViewNode for now
        // (a dedicated RenderGraph compute node can be added later when trait bounds are stable).

        render_app
            // track compute dispatch per-frame so we only run compute once (not once per view)
            .init_resource::<ComputeIssued>()
            // track per-frame pending compute chunks
            .init_resource::<PendingCompute>()
            // track pending compute chunks that have buffers allocated on GPU (consumed by compute node)
            .init_resource::<ComputePendingOnGpu>()
            // track ready chunks (optional)
            .init_resource::<ReadyChunks>()
            // queue of removed GPU buffers to reset on GPU (filled during extract)
            .init_resource::<ResetQueue>()
            // Defer VoxelPipeline creation until the render sub-app where RenderDevice exists
            .init_resource::<GpuChunkData>()
            // create pipelines during the Render schedule so RenderDevice is available and the resources
            // will be present when render graph nodes run
            .add_systems(Render, setup_voxel_pipeline)
            .add_systems(ExtractSchedule, (clear_compute_issued, extract_chunks, extract_camera_pos))
            .add_systems(Render, (prepare_gpu_chunks, queue_compute_work).chain())
            // Register the render-graph changes during the render app STARTUP so core nodes are present
            .add_systems(Startup, setup_render_graph_node_and_edge);
    }
}

fn setup_render_graph_node_and_edge(mut render_graph: ResMut<render_graph::RenderGraph>, mut done: Local<bool>) {
    if *done {
        debug!("Render graph node and edge already set up (noop)");
        return;
    }
    debug!("Registering render graph node edge: StartMainPass -> MainOpaquePass");
    // Ensure the compute node (StartMainPass) runs before the MainOpaquePass so compute writes
    // to buffers are recorded in the same frame before draw commands execute.
    // add_node_edge takes (output_node, input_node) where each implements RenderLabel; Node3d implements RenderLabel.
    render_graph.add_node_edge(Node3d::StartMainPass, Node3d::MainOpaquePass);
    *done = true;
    debug!("Render graph node edge registered");
}
#[derive(Debug, Hash, PartialEq, Eq, Clone, RenderLabel)]
struct VoxelComputeLabel;

#[derive(Debug, Hash, PartialEq, Eq, Clone, RenderLabel)]
struct VoxelRenderLabel;

#[derive(Component, Clone)]
pub struct VoxelChunk {
    pub position: IVec3,
    pub lod: u32,
}

#[derive(Resource, Default)]
pub struct ChunkManager {
    pub chunks: Vec<ChunkData>,
    pub last_camera_chunk: IVec3,
}

#[derive(Resource, Default)]
pub struct TerrainStats {
    pub chunk_count: usize,
}

#[derive(Clone)]
pub struct ChunkData {
    pub entity: Entity,
    pub position: IVec3,
    pub lod: u32,
}

const CHUNK_SIZE: u32 = 16;
// Use a tall chunk height (256) but only spawn chunks at y=0 to avoid vertical chunk allocation.
const CHUNK_HEIGHT: u32 = 128;
const VIEW_DISTANCE: i32 = 8;
const MAX_LOD: u32 = 3;
const ALIGN_STRIDE: u64 = 256;

#[derive(Resource, Debug)]
struct GlobalCounterPool {
    counter_pool: Buffer,
    stride: u64,
    max_counters: usize,
    next_index: u64,
    free_indices: Vec<u64>,
}

#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct GpuVertex {
    // vec3 in WGSL is padded to 16 bytes; use vec4-sized fields for safe layout
    position: [f32; 4],
    normal: [f32; 4],
}

#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct GpuChunkInfo {
    // chunk origin (world-space) as vec4
    chunk_pos: [f32; 4],
    // camera position (world-space) as vec4 so shaders can perform view-dependent culling/lighting
    camera_pos: [f32; 4],
    // size_x == CHUNK_SIZE (X/Z), size_y == CHUNK_HEIGHT (Y)
    size_x: u32,
    size_y: u32,
    lod: u32,
    // pad to 16 bytes
    _pad: u32,
}

#[derive(Resource, Default, Debug)]
struct GpuChunkData {
    chunks: HashMap<IVec3, ChunkGpuBuffers>,
}

// Extracted camera position passed from extract stage into the render sub-app
#[derive(Resource, Default, Debug)]
struct ExtractedCameraPos(pub Vec3);

// Use a HashSet so membership checks are O(1) instead of O(n).
#[derive(Resource, Default, Debug)]
struct ExtractedChunks(std::collections::HashSet<IVec3>);

#[derive(Resource, Debug)]
struct DebugTriangle {
    bind_group: BindGroup,
    indirect_buffer: Buffer,
    vertex_buffer: Buffer,
}
#[derive(Resource,  Debug)]
struct ChunkGpuBuffers {
    density_buffer: Buffer,
    vertex_buffer: Buffer,
    counter_buffer: Buffer,
    uniform_buffer: Buffer,
    indirect_buffer: Buffer,
    cell_vertices_buffer: Buffer,
    bind_group: BindGroup,
    // draw bind group used by the render pipeline (kept alive in GPU data)
    draw_bind_group: Option<BindGroup>,
}

#[derive(Resource, Debug)]
struct ResetPipeline {
    pipeline: ComputePipeline,
    bind_group_layout: BindGroupLayout,
    meta_buf_one: Buffer,
}

fn setup(mut commands: Commands, mut materials: ResMut<Assets<StandardMaterial>>) {
    debug!("Setup function started");
    commands.spawn((
        Camera3d::default(),
        // Add Projection to set the Far Plane to something huge (e.g., 10,000)
        Projection::Perspective(PerspectiveProjection {
            far: 10000.0,
            ..default()
        }),
        Transform::from_xyz(30.0, 40.0, 30.0).looking_at(Vec3::new(0.0, 0.0, 0.0), Vec3::Y),
        // Use the same MSAA sample count as before (4) — restore the original enum variant used by this Bevy version
        Msaa::Sample4,
    ));
    debug!("Camera spawned");

    commands.spawn((
        DirectionalLight {
            illuminance: 15000.0,
            shadows_enabled: true,
            ..default()
        },
        Transform::from_rotation(Quat::from_euler(EulerRot::XYZ, -0.7, 0.3, 0.0)),
    ));
    debug!("Directional light spawned");

    commands.insert_resource(AmbientLight {
        color: Color::srgb(0.6, 0.7, 0.8),
        brightness: 0.3,
        affects_lightmapped_meshes: false,
    });
    debug!("Ambient light resource inserted");

    commands.insert_resource(TerrainMaterial(materials.add(StandardMaterial {
        base_color: Color::srgb(0.35, 0.65, 0.35),
        perceptual_roughness: 0.95,
        ..default()
    })));
    debug!("Terrain material resource inserted");

    commands.spawn((
        Text::new("GPU Voxel Terrain\nWASD: Move | Space/Ctrl: Up/Down | Right Mouse: Look"),
        Node {
            position_type: PositionType::Absolute,
            top: Val::Px(10.0),
            left: Val::Px(10.0),
            ..default()
        },
        TextColor(Color::WHITE),
        StatsText,
    ));
    debug!("UI text spawned");
}

#[derive(Component)]
struct StatsText;

#[derive(Resource)]
struct TerrainMaterial(Handle<StandardMaterial>);

fn update_ui(
    stats: Res<TerrainStats>,
    camera_query: Query<&Transform, With<Camera3d>>,
    mut text_query: Query<&mut Text, With<StatsText>>,
) {
    debug!("update_ui function called");
    if let Ok(camera_transform) = camera_query.single() {
        debug!("Camera transform retrieved: {:?}", camera_transform.translation);
        if let Ok(mut text) = text_query.single_mut() {
            let pos = camera_transform.translation;
            // Forward vector (direction camera is pointing)
            let forward = camera_transform.forward();
            // Extract yaw/pitch from rotation (YXZ order used elsewhere in project)
            let (yaw, pitch, _roll) = camera_transform.rotation.to_euler(EulerRot::YXZ);
            // Convert to degrees for easier reading
            let yaw_deg = yaw.to_degrees();
            let pitch_deg = pitch.to_degrees();

            // Keep existing HUD but add forward vector and yaw/pitch so you can see where you are looking
            **text = format!(
                "GPU Voxel Terrain (Chunks: {})\nPos: ({:.1}, {:.1}, {:.1})\nForward: ({:.3}, {:.3}, {:.3})\nYaw: {:+.1}° Pitch: {:+.1}°\nWASD: Move | Space/Ctrl: Up/Down | Right Mouse: Look",
                stats.chunk_count,
                pos.x, pos.y, pos.z,
                forward.x, forward.y, forward.z,
                yaw_deg, pitch_deg
            );
            debug!("UI text updated: pos=({:.1},{:.1},{:.1}) forward=({:.3},{:.3},{:.3}) yaw={:+\
            .1} \
            pitch={:+.1}",
                pos.x, pos.y, pos.z, forward.x, forward.y, forward.z, yaw_deg, pitch_deg);
        }
    }
}

fn update_camera(
    mut camera_query: Query<&mut Transform, With<Camera3d>>,
    time: Res<Time>,
    keys: Res<ButtonInput<KeyCode>>,
    mut mouse_motion_events: MessageReader<MouseMotion>,
    mouse_button: Res<ButtonInput<MouseButton>>,
) {
    debug!("update_camera function called");
    let mut transform = match camera_query.single_mut() {
        Ok(t) => t,
        Err(_) => {
            debug!("No camera found");
            return;
        }
    };
    debug!("Camera transform retrieved: {:?}", transform.translation);

    let speed = if keys.pressed(KeyCode::ShiftLeft) { 100.0 } else { 20.0 };
    let move_speed = speed * time.delta_secs();

    // Movement (in local space)
    let forward = transform.forward();
    let right = transform.right();
    if keys.pressed(KeyCode::KeyW) { transform.translation += forward * move_speed; }
    if keys.pressed(KeyCode::KeyS) { transform.translation -= forward * move_speed; }
    if keys.pressed(KeyCode::KeyA) { transform.translation -= right * move_speed; }
    if keys.pressed(KeyCode::KeyD) { transform.translation += right * move_speed; }
    if keys.pressed(KeyCode::Space) { transform.translation.y += move_speed; }
    if keys.pressed(KeyCode::ControlLeft) { transform.translation.y -= move_speed; }

    // Mouse look when right mouse is held
    if mouse_button.pressed(MouseButton::Right) {
        let mut mouse_delta = Vec2::ZERO;
        for event in mouse_motion_events.read() {
            mouse_delta += event.delta;
        }

        if mouse_delta.length_squared() > 0.0 {
            let sensitivity = 0.003;
            let (mut yaw, mut pitch, _) = transform.rotation.to_euler(EulerRot::YXZ);

            yaw -= mouse_delta.x * sensitivity;
            pitch -= mouse_delta.y * sensitivity;
            pitch = pitch.clamp(
                -std::f32::consts::FRAC_PI_2 + 0.1,
                std::f32::consts::FRAC_PI_2 - 0.1,
            );

            transform.rotation = Quat::from_euler(EulerRot::YXZ, yaw, pitch, 0.0);
        }
    }
}

fn update_chunks(
    mut commands: Commands,
    camera_query: Query<&Transform, With<Camera3d>>,
    mut chunk_manager: ResMut<ChunkManager>,
    mut stats: ResMut<TerrainStats>,
) {
    let camera_transform = camera_query.single();
    let mut camera_chunk = world_to_chunk(camera_transform.unwrap().translation);
    // Force camera_chunk Y to 0 so we only create chunks at ground-level (avoid vertical chunk creation)
    camera_chunk.y = 0;

    if camera_chunk == chunk_manager.last_camera_chunk {
        return;
    }
    chunk_manager.last_camera_chunk = camera_chunk;

    chunk_manager.chunks.retain(|chunk_data| {
        let distance = (chunk_data.position - camera_chunk).abs();
        if distance.x > VIEW_DISTANCE  || distance.z > VIEW_DISTANCE {
            // properly schedule entity despawn so extract/prepare won't keep it
            commands.entity(chunk_data.entity).despawn();
            false
        } else {
            true
        }
    });

    for x in -VIEW_DISTANCE..=VIEW_DISTANCE {
        // Only create chunks at y=0 (single vertical layer of tall chunks)
        for y in 0..=0 {
            for z in -VIEW_DISTANCE..=VIEW_DISTANCE {
                let chunk_pos = camera_chunk + IVec3::new(x, y, z);
                let distance = (chunk_pos - camera_chunk).abs();

                if distance.x > VIEW_DISTANCE  || distance.z > VIEW_DISTANCE {
                    continue;
                }

                let exists = chunk_manager.chunks.iter().any(|c| c.position == chunk_pos);
                if exists {
                    continue;
                }


                // Spawn chunk entity (GPU will generate mesh)
                let entity = commands.spawn((
                    Transform::from_translation(chunk_to_world(chunk_pos)),
                    Visibility::default(),
                    VoxelChunk {
                        position: chunk_pos,
                        lod:1,
                    },
                )).id();

                chunk_manager.chunks.push(ChunkData {
                    entity,
                    position: chunk_pos,
                    lod:1,
                });
            }
        }
    }

    stats.chunk_count = chunk_manager.chunks.len();
}

fn world_to_chunk(pos: Vec3) -> IVec3 {
    IVec3::new(
        (pos.x / CHUNK_SIZE as f32).floor() as i32,
        (pos.y / CHUNK_HEIGHT as f32).floor() as i32,
        (pos.z / CHUNK_SIZE as f32).floor() as i32,
    )
}

fn chunk_to_world(chunk: IVec3) -> Vec3 {
    Vec3::new(
        chunk.x as f32 * CHUNK_SIZE as f32,
        chunk.y as f32 * CHUNK_HEIGHT as f32,
        chunk.z as f32 * CHUNK_SIZE as f32,
    )
}


#[derive(Resource)]
struct VoxelPipeline {
    compute_pipeline_gen: ComputePipeline,
    compute_pipeline_emit: ComputePipeline,
    bind_group_layout: BindGroupLayout,
}

impl std::fmt::Debug for VoxelPipeline {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VoxelPipeline")
            .field("compute_pipeline_gen", &"ComputePipeline")
            .field("compute_pipeline_emit", &"ComputePipeline")
            .field("bind_group_layout", &"BindGroupLayout")
            .finish()
    }
}

fn create_voxel_pipeline(render_device: &RenderDevice) -> VoxelPipeline {
    let entries = [
        BindGroupLayoutEntry {
            binding: 0,
            visibility: ShaderStages::COMPUTE,
            ty: BindingType::Buffer {
                ty: BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        },
        BindGroupLayoutEntry {
            binding: 1,
            visibility: ShaderStages::COMPUTE,
            ty: BindingType::Buffer {
                ty: BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        },
        BindGroupLayoutEntry {
            binding: 2,
            visibility: ShaderStages::COMPUTE,
            ty: BindingType::Buffer {
                ty: BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        },
        BindGroupLayoutEntry {
            binding: 3,
            visibility: ShaderStages::COMPUTE,
            ty: BindingType::Buffer {
                ty: BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        },
        // binding 4: indirect args buffer (storage) written by compute and consumed by draw_indirect
        BindGroupLayoutEntry {
            binding: 4,
            visibility: ShaderStages::COMPUTE,
            ty: BindingType::Buffer {
                ty: BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        },
        // binding 5: per-cell dual vertex buffer
        BindGroupLayoutEntry {
            binding: 5,
            visibility: ShaderStages::COMPUTE,
            ty: BindingType::Buffer {
                ty: BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        },
    ];

    let bind_group_layout = render_device.create_bind_group_layout("voxel_bind_group_layout", &entries);

    // create_shader_module is unsafe in some bevy versions; wrap call in unsafe block
    let shader = unsafe {
        render_device.create_shader_module(ShaderModuleDescriptor {
            label: Some("voxel_compute_shader"),
            source: ShaderSource::Wgsl(include_str!("../assets/shaders/mc_compute.wgsl").into()),
        })
    };

    let pipeline_layout = render_device.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: Some("voxel_pipeline_layout"),
        bind_group_layouts: &[&bind_group_layout],
        push_constant_ranges: &[],
    });

    let compute_pipeline_gen = render_device.create_compute_pipeline(&RawComputePipelineDescriptor {
        label: Some("voxel_compute_pipeline_gen"),
        layout: Some(&pipeline_layout),
        module: &shader,
        entry_point: "generate_vertices".into(),
        compilation_options: Default::default(),
        cache: None,
    });

    let compute_pipeline_emit = render_device.create_compute_pipeline(&RawComputePipelineDescriptor {
        label: Some("voxel_compute_pipeline_emit"),
        layout: Some(&pipeline_layout),
        module: &shader,
        entry_point: "emit_triangles".into(),
        compilation_options: Default::default(),
        cache: None,
    });

    VoxelPipeline { compute_pipeline_gen, compute_pipeline_emit, bind_group_layout }
}

#[derive(Resource, Clone)]
struct VoxelRenderPipeline {
    pipeline: RenderPipeline,
    // draw bind group layout (group 0) containing vertex buffer
    bind_group_layout: BindGroupLayout,
    // view bind group layout (group 1) for the clip_from_world uniform
    view_bind_group_layout: BindGroupLayout,
    // number of MSAA samples used when creating the pipeline
    msaa_samples: u32,
}

impl std::fmt::Debug for VoxelRenderPipeline {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VoxelRenderPipeline")
            .field("pipeline", &"RenderPipeline")
            .field("bind_group_layout", &"BindGroupLayout")
            .finish()
    }
}

fn create_voxel_render_pipeline(render_device: &RenderDevice, msaa_samples: u32) -> VoxelRenderPipeline {
    // Vertex/fragment shader from assets/shaders/mc_draw.wgsl
    let shader = unsafe {
        render_device.create_shader_module(ShaderModuleDescriptor {
            label: Some("mc_draw_shader"),
            source: ShaderSource::Wgsl(include_str!("../assets/shaders/mc_draw.wgsl").into()),
        })
    };

    // Bind group layout: group(0) binding(0) -> read-only storage buffer with mesh vertices
    let draw_bind_group_layout = render_device.create_bind_group_layout("mc_draw_bindgroup_layout", &[
        BindGroupLayoutEntry {
            binding: 0,
            visibility: ShaderStages::VERTEX | ShaderStages::FRAGMENT,
            ty: BindingType::Buffer {
                ty: BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }
    ]);

    let view_bind_group_layout = render_device.create_bind_group_layout("mc_view_bindgroup_layout", &[
        BindGroupLayoutEntry {
            binding: 0,
            visibility: ShaderStages::VERTEX,
            ty: BindingType::Buffer {
                ty: BufferBindingType::Uniform,
                has_dynamic_offset: true,
                min_binding_size: None,
            },
            count: None,
        }
    ]);

    // Create pipeline layout
    let pipeline_layout = render_device.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: Some("mc_draw_pipeline_layout"),
        // draw_bind_group_layout is group(0), view_bind_group_layout is group(1)
        bind_group_layouts: &[&draw_bind_group_layout, &view_bind_group_layout],
        push_constant_ranges: &[],
    });

    let raw_desc = RawRenderPipelineDescriptor {
        label: Some("mc_draw_raw_pipeline"),
        layout: Some(&pipeline_layout),
        vertex: RawVertexState {
            module: &shader,
            entry_point: Some("vertex"),
            buffers: &[],
            compilation_options: PipelineCompilationOptions { constants: &[], zero_initialize_workgroup_memory: false },
        },
        primitive: PrimitiveState {
            topology: PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: FrontFace::Ccw,
            // Disable culling for debugging so single-triangle tests aren't culled.
            cull_mode: None,
            polygon_mode: PolygonMode::Fill,
            unclipped_depth: false,
            conservative: false,
        },
        // Disable depth/stencil for debug so triangles are not hidden by depth testing.
        depth_stencil: None,
        fragment: Some(RawFragmentState {
            module: &shader,
            entry_point: Some("fragment"),
            targets: &[Some(ColorTargetState {
                format: TextureFormat::bevy_default(),
                blend: None,
                write_mask: ColorWrites::ALL,
            })],
            compilation_options: PipelineCompilationOptions { constants: &[], zero_initialize_workgroup_memory: false },
        }),
        multisample: MultisampleState { count: msaa_samples, mask: !0, alpha_to_coverage_enabled: false },
        multiview: None,
        cache: None,
    };

    let render_pipeline = render_device.create_render_pipeline(&raw_desc);

    VoxelRenderPipeline { pipeline: render_pipeline, bind_group_layout: draw_bind_group_layout, view_bind_group_layout, msaa_samples }
}

// Update setup_voxel_pipeline to also create the render pipeline resource
fn setup_voxel_pipeline(mut commands: Commands, render_device: Res<RenderDevice>) {
    // Use a fixed sample count (4) — you reported this stopped the encoder crashes during testing.
    debug!("setup_voxel_pipeline function started");
    let pipeline = create_voxel_pipeline(&render_device);
    debug!("VoxelPipeline created: {:?}", pipeline);
    commands.insert_resource(pipeline);
    debug!("VoxelPipeline resource inserted");

    // Use 4x MSAA to match the camera setting and original configuration.
    let samples = 4u32;
    debug!("Creating voxel render pipeline with msaa samples = {}", samples);
    let render_pipeline = create_voxel_render_pipeline(&render_device, samples);
    debug!("VoxelRenderPipeline created: {:?}", render_pipeline);
    commands.insert_resource(render_pipeline.clone());
    debug!("VoxelRenderPipeline resource inserted");

    // Create the global counter pool buffer (1 buffer for all chunks)
    // Size it to the max number of chunks that may be visible based on VIEW_DISTANCE
    let pool_chunks = ((2 * VIEW_DISTANCE + 1) as usize).pow(3);
    let counter_pool_size = ALIGN_STRIDE * (pool_chunks as u64);
    let counter_pool = render_device.create_buffer(&BufferDescriptor {
        label: Some("global_counter_pool"),
        size: counter_pool_size,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });

    commands.insert_resource(GlobalCounterPool {
        counter_pool: counter_pool.clone(),
        stride: ALIGN_STRIDE,
        max_counters: pool_chunks,
        next_index: 0,
        free_indices: Vec::new(),
    });

    // Create reset compute pipeline and bind group so we can zero counters on the GPU each frame
    let reset_shader = unsafe {
        render_device.create_shader_module(ShaderModuleDescriptor {
            label: Some("voxel_reset_shader"),
            source: ShaderSource::Wgsl(include_str!("../assets/shaders/reset_counters.wgsl").into()),
        })
    };

    let reset_bind_group_layout = render_device.create_bind_group_layout("reset_bind_group_layout", &[
        BindGroupLayoutEntry {
            binding: 0,
            visibility: ShaderStages::COMPUTE,
            ty: BindingType::Buffer { ty: BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        },
        BindGroupLayoutEntry {
            binding: 1,
            visibility: ShaderStages::COMPUTE,
            ty: BindingType::Buffer { ty: BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        }
    ]);

    let reset_pipeline_layout = render_device.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: Some("voxel_reset_pipeline_layout"),
        bind_group_layouts: &[&reset_bind_group_layout],
        push_constant_ranges: &[],
    });

    let reset_pipeline_gpu = render_device.create_compute_pipeline(&RawComputePipelineDescriptor {
        label: Some("voxel_reset_pipeline"),
        layout: Some(&reset_pipeline_layout),
        module: &reset_shader,
        entry_point: "main".into(),
        compilation_options: Default::default(),
        cache: None,
    });

    // meta uniform with number of counters (u32) for single-counter dispatch
    let meta_buf_one = render_device.create_buffer_with_data(&BufferInitDescriptor {
        label: Some("reset_meta_one"),
        contents: bytemuck::cast_slice(&[1u32, 0u32]),
        usage: BufferUsages::UNIFORM,
    });

    commands.insert_resource(ResetPipeline { pipeline: reset_pipeline_gpu, bind_group_layout: reset_bind_group_layout, meta_buf_one });
    debug!("Reset pipeline/resource inserted (per-chunk mode)");
}
fn extract_chunks(
    mut commands: Commands,
    mut gpu_data: ResMut<GpuChunkData>,
    chunks: bevy::render::Extract<Query<&VoxelChunk>>,
) {
    // Build the set of active chunk positions from the main world (via Extract wrapper)
    let active_chunks: HashSet<IVec3> = chunks.iter().map(|c| c.position).collect();
    debug!("extract_chunks: extracted {} chunks", active_chunks.len());

    // Efficiently prune old GPU entries using O(1) HashSet lookups
    let before = gpu_data.chunks.len();
    gpu_data.chunks.retain(|pos, _| active_chunks.contains(pos));
    let after = gpu_data.chunks.len();
    if before != after {
        debug!("extract_chunks: pruned gpu_data.chunks from {} -> {}", before, after);
    }

    // Publish the set of extracted chunk positions as a resource for the Render schedule to consume
    commands.insert_resource(ExtractedChunks(active_chunks));
}

// Extract camera world position from the main world into the render sub-app.
fn extract_camera_pos(mut commands: Commands, camera_query: bevy::render::Extract<Query<&Transform, With<Camera3d>>>) {
    // Take the first camera (if any) and publish its translation.
    let cam_pos = camera_query.iter().next().map(|t| t.translation).unwrap_or(Vec3::ZERO);
    commands.insert_resource(ExtractedCameraPos(cam_pos));
}

fn prepare_gpu_chunks(
    mut gpu_data: ResMut<GpuChunkData>,
    mut pending: Option<ResMut<PendingCompute>>, // keep optional but not used here
    extracted: Option<Res<ExtractedChunks>>,
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
    pipeline: Option<Res<VoxelPipeline>>,
    render_pipeline: Option<Res<VoxelRenderPipeline>>,
    on_gpu: Option<Res<ComputePendingOnGpu>>,
    camera_pos: Option<Res<ExtractedCameraPos>>,
) {
    // If the pipeline resource isn't ready yet (e.g. render startup hasn't inserted it), skip work.
    let pipeline = match pipeline {
        Some(p) => p,
        None => return,
    };

    let chunk_set = match extracted {
        Some(res) => res.0.clone(),
        None => {
            // Nothing extracted this frame yet
            debug!("prepare_gpu_chunks: no extracted chunk list available");
            return;
        }
    };

    debug!("prepare_gpu_chunks: preparing GPU buffers for {} extracted chunks", chunk_set.len());
    for chunk_pos in chunk_set.iter() {
        // We don't have the VoxelChunk struct here (only positions). For LOD, default to 0 for now.
        let lod = 0u32;
        debug!("prepare_gpu_chunks: processing chunk at {:?}", chunk_pos);
        if gpu_data.chunks.contains_key(chunk_pos) {
            debug!("prepare_gpu_chunks: already have GPU buffers for chunk {:?}", chunk_pos);
            continue;
        }

        // use separate XZ and Y sizes; grid size = CHUNK_SIZE+1 so shaders iterate over the full grid
        let grid_x = (CHUNK_SIZE + 1) as usize;
        let grid_y = (CHUNK_HEIGHT + 1) as usize;
        let density_size = grid_x * grid_y * grid_x;
        // Number of cells per chunk (including the extra ring)
        let cell_count = grid_x * grid_y * grid_x;
        // Conservative upper bound: allow up to 12 triangles per cell -> 36 vertices per cell
        let max_vertices = cell_count * 2;

        let density_buffer = render_device.create_buffer(&BufferDescriptor {
            label: Some("density_buffer"),
            size: (density_size * std::mem::size_of::<f32>()) as u64,
            usage: BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let vertex_buffer = render_device.create_buffer(&BufferDescriptor {
            label: Some("vertex_buffer"),
            size: (max_vertices * std::mem::size_of::<GpuVertex>()) as u64,
            // Need COPY_DST so CPU-side write_buffer is valid.
            usage: BufferUsages::STORAGE | BufferUsages::VERTEX | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });


        let world_pos = chunk_to_world(*chunk_pos);

        // Allocate per-chunk counter buffer with stride ALIGN_STRIDE so it's compatible with the reset WGSL layout
        let counter_buffer = render_device.create_buffer(&BufferDescriptor {
            label: Some("counter_buffer"),
            size: ALIGN_STRIDE,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Allocate per-cell dual vertex buffer (vec4 per cell). Use grid counts so the buffer includes
        // the extra ring at chunk boundaries. w>0 indicates valid.
        let cell_vertices_buffer = render_device.create_buffer(&BufferDescriptor {
            label: Some("cell_vertices_buffer"),
            size: (cell_count * std::mem::size_of::<[f32;4]>()) as u64,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        // Zero-init the cell_vertices buffer so w==0 for all cells until the compute shader writes valid vertices.
        // This prevents GPU/driver garbage from being interpreted as valid vertex data.
        {
            let zeros: Vec<f32> = vec![0.0f32; cell_count * 4];
            render_queue.write_buffer(&cell_vertices_buffer, 0, bytemuck::cast_slice(&zeros));
        }

        // Camera position (if available) — default to far away if missing
        let cam = if let Some(cp) = &camera_pos {
            cp.0
        } else {
            Vec3::new(0.0, 0.0, 0.0)
        };
        let chunk_info = GpuChunkInfo {
            // build primitive array [x,y,z,w]
            chunk_pos: [world_pos.x, world_pos.y, world_pos.z, 1.0],
            camera_pos: [cam.x, cam.y, cam.z, 1.0],
            // Store grid dimensions (CHUNK_SIZE+1 etc) so shaders iterate over the larger grid
            size_x: CHUNK_SIZE + 1,
            size_y: CHUNK_HEIGHT + 1,
            lod,
            _pad: 0u32,
        };

        let uniform_buffer = render_device.create_buffer_with_data(&BufferInitDescriptor {
            label: Some("chunk_uniform"),
            contents: bytemuck::cast_slice(&[chunk_info]),
            usage: BufferUsages::UNIFORM,
        });

        // Initialize the indirect args so draw_indirect has instance_count=1. We'll copy the
        // actual vertex count (u32) from the per-chunk counter buffer into indirect_args[0]
        // after the compute pass completes on the GPU.
        // Layout: [vertex_count, instance_count, first_vertex, first_instance]
        let indirect_args: [u32; 4] = [0, 1, 0, 0];
        let indirect_buffer = render_device.create_buffer_with_data(&BufferInitDescriptor {
            label: Some("chunk_indirect_args"),
            contents: bytemuck::cast_slice(&[indirect_args]),
            usage: BufferUsages::INDIRECT | BufferUsages::STORAGE | BufferUsages::COPY_DST,
        });

        let bind_group = render_device.create_bind_group(
            "voxel_bind_group",
            &pipeline.bind_group_layout,
            &BindGroupEntries::sequential((
                density_buffer.as_entire_binding(),
                vertex_buffer.as_entire_binding(),
                counter_buffer.as_entire_binding(),
                uniform_buffer.as_entire_binding(),
                indirect_buffer.as_entire_binding(),
                cell_vertices_buffer.as_entire_binding(),
            )),
        );

        // Create draw bind group if the render pipeline (and its bind group layout) is available.
        let draw_bg = if let Some(render_pipeline) = &render_pipeline {
            Some(render_device.create_bind_group(
                "voxel_draw_bg",
                &render_pipeline.bind_group_layout,
                &BindGroupEntries::sequential((vertex_buffer.as_entire_binding(),)),
            ))
        } else {
            None
        };

        debug!("prepare_gpu_chunks: creating GPU buffers for chunk {:?}: density={} bytes, \
        vertex={} \
        bytes, counter={} bytes, indirect={} bytes",
            chunk_pos,
            (density_size * std::mem::size_of::<f32>()),
            (max_vertices * std::mem::size_of::<GpuVertex>()),
            std::mem::size_of::<u32>(),
            std::mem::size_of::<[u32;4]>()
        );

        // Zero the atomic counter initially so atomicAdd starts from 0.
        render_queue.write_buffer(&counter_buffer, 0, bytemuck::cast_slice(&[0u32]));

        gpu_data.chunks.insert(*chunk_pos, ChunkGpuBuffers {
            density_buffer,
            vertex_buffer,
            counter_buffer,
            uniform_buffer,
            indirect_buffer,
            cell_vertices_buffer,
            bind_group,
            draw_bind_group: draw_bg,
        });
        // Register the newly-allocated chunk with the GPU-pending set so the compute node will process it once
        if let Some(on_gpu) = &on_gpu {
            if let Ok(mut guard) = on_gpu.0.lock() {
                guard.insert(*chunk_pos);
            }
        }
        debug!("prepare_gpu_chunks: inserted GPU buffers for chunk {:?}", chunk_pos);
    }
}
fn queue_compute_work(gpu_data: Res<GpuChunkData>, render_queue: Res<RenderQueue>, reset_pipeline: Option<Res<ResetPipeline>>) {
    // If we have a GPU-side reset compute pipeline available, prefer that and skip CPU writes.
    if reset_pipeline.is_some() {
        return;
    }
    // Fallback: reset per-chunk atomic counters on the CPU if GPU reset isn't available.
    let zero = [0u32];
    for buffers in gpu_data.chunks.values() {
        render_queue.write_buffer(&buffers.counter_buffer, 0, bytemuck::cast_slice(&zero));
    }
}

// VoxelRenderNode implemented as a ViewNode so it runs once per view
#[derive(Default)]
struct VoxelRenderNode;

impl bevy::render::render_graph::ViewNode for VoxelRenderNode {
    // Bevy's ViewNode runner expects the view query order to be
    // (&ViewTarget, &ExtractedCamera, &ExtractedView, &ViewDepthTexture, &ViewUniformOffset)
    type ViewQuery = (
        &'static ViewTarget,
        &'static ExtractedCamera,
        &'static ExtractedView,
        &'static ViewDepthTexture,
        &'static ViewUniformOffset,
    );

    // Correct the `run` method signature to match the `ViewNode` trait
    fn run<'w>(
        &self,
        _graph: &mut RenderGraphContext,
        render_context: &mut bevy::render::renderer::RenderContext<'w>,
        (target, _camera, extracted_view, _depth, view_uniform_offset): bevy::ecs::query::QueryItem<'w, '_, Self::ViewQuery>,
        world: &'w World,
    ) -> Result<(), bevy::render::render_graph::NodeRunError> {
        debug!("VoxelRenderNode run method called");
        debug!("Checking resources in VoxelRenderNode");

        // Compute is handled by extract/prepare stages and by the queued compute system.
        // Avoid issuing compute passes or buffer-to-buffer copies here to prevent conflicts
        // with Bevy's renderer and the command encoder lifecycle.
        if world.get_resource::<VoxelPipeline>().is_none() {
            debug!("VoxelPipeline resource not found (compute skipped)");
        }

        // Get the render pipeline and GPU chunk data into variables for use by reset/compute/draw.
        let render_pipeline = match world.get_resource::<VoxelRenderPipeline>() {
            Some(rp) => rp,
            None => {
                debug!("VoxelRenderNode: no VoxelRenderPipeline available yet");
                return Ok(());
            }
        };

        let gpu_data = match world.get_resource::<GpuChunkData>() {
            Some(gd) => gd,
            None => {
                debug!("VoxelRenderNode: no GpuChunkData resource available yet");
                return Ok(());
            }
        };

        // Ensure we have a RenderDevice to create ephemeral bind groups if needed
        let render_device = match world.get_resource::<RenderDevice>() {
            Some(d) => d,
            None => return Ok(()),
        };

        // No compute/reset here — a separate VoxelComputeNode runs before the main pass.
        debug!("VoxelRenderNode: gpu_data has {} chunks", gpu_data.chunks.len());

        // Prepare view uniform (clip_from_world matrix) and bind group using the pipeline's view layout
        debug!("VoxelRenderNode: gpu_data has {} chunks", gpu_data.chunks.len());
        // Debug: print basic availability info so we don't rely on Debug impls for internal types.
        debug!("VoxelRenderNode: extracted camera present");
        debug!("VoxelRenderNode: extracted_view.clip_from_world present={}", extracted_view.clip_from_world.is_some());
        debug!("VoxelRenderNode: view_uniform_offset available");

        // Build clip_from_world array (use identity when the extracted view lacks one)
        let clip_from_world_array = if let Some(mat) = extracted_view.clip_from_world {
            mat.to_cols_array()
        } else {
            Mat4::IDENTITY.to_cols_array()
        };

        // Log the extracted view matrix presence for debugging so we can verify panning updates it.
        if extracted_view.clip_from_world.is_some() {
            debug!("VoxelRenderNode: extracted view matrix present (first 4 cols): [{:.3}, {:.3}, {:.3}, {:.3}]",
                clip_from_world_array[0], clip_from_world_array[1], clip_from_world_array[2], clip_from_world_array[3]);
        } else {
            debug!("VoxelRenderNode: extracted view matrix missing; using identity");
        }

        // Use Bevy's shared ViewUniforms resource instead of creating a new buffer every frame.
        // This provides a single large uniform buffer containing all views; we create a bind
        // group that references that buffer and use the per-view dynamic offset when binding.
        let view_uniforms = world.resource::<bevy::render::view::ViewUniforms>();
        let view_binding = view_uniforms.uniforms.binding().unwrap();
        let view_bg = render_device.create_bind_group(
            "voxel_view_bg",
            &render_pipeline.view_bind_group_layout,
            &BindGroupEntries::sequential((view_binding,)),
        );

        // DEBUG: CPU-side check — transform a sample vertex from a few chunks into clip/NDC space
        // to verify whether they end up inside the view frustum.
        // Convert array->[f32;16] into Mat4 (column-major) the same way WGSL uses it.
        let clip_from_world_mat = Mat4::from_cols_array(&clip_from_world_array);
        let mut tested = 0usize;
        for (pos, _buffers) in gpu_data.chunks.iter() {
            if tested >= 3 { break; }
            let base = chunk_to_world(*pos);
            let debug_vs = [
                base + Vec3::new(1.0, 0.0, 1.0),
                base + Vec3::new(2.0, 0.0, 1.0),
                base + Vec3::new(1.0, 1.0, 1.0),
            ];
            for (i, v) in debug_vs.iter().enumerate() {
                let v4 = clip_from_world_mat * v.extend(1.0);
                if v4.w.abs() > f32::EPSILON {
                    let ndc = v4.truncate() / v4.w;
                    debug!("Debug clip chunk {:?} vertex {} world=({:.2},{:.2},{:.2}) clip=({:\
                    .3},{:\
                    .3},{:.3},{:.3}) ndc=({:.3},{:.3},{:.3})",
                        pos, i, v.x, v.y, v.z, v4.x, v4.y, v4.z, v4.w, ndc.x, ndc.y, ndc.z);
                } else {
                    debug!("Debug clip chunk {:?} vertex {} world=({:.2},{:.2},{:.2}) clip w == 0 \
                    (clip=({:.3},{:.3},{:.3},{:.3}))",
                        pos, i, v.x, v.y, v.z, v4.x, v4.y, v4.z, v4.w);
                }
            }
            tested += 1;
        }

        let mut render_pass = render_context.begin_tracked_render_pass(RenderPassDescriptor {
            label: Some("voxel_draw_pass"),
            color_attachments: &[Some(target.get_color_attachment())],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        debug!("Render pass begun");
        // Bind the render pipeline created during setup so draws are valid.
        render_pass.set_render_pipeline(&render_pipeline.pipeline);


        for (pos, buffers) in gpu_data.chunks.iter() {
            let has_draw_bg = buffers.draw_bind_group.is_some();
            debug!("VoxelRenderNode: chunk {:?} draw_bind_group present={}", pos, has_draw_bg);
            let mesh_bg = match &buffers.draw_bind_group {
                Some(bg) => bg,
                None => { debug!("VoxelRenderNode: skipping chunk {:?} (no draw bind group)", pos);
                    continue; },
            };
            render_pass.set_bind_group(0, mesh_bg, &[]);
            // set view uniform at group index 1; provide the per-view dynamic offset
            render_pass.set_bind_group(1, &view_bg, &[view_uniform_offset.offset]);
            // Issue draw_indirect using the chunk's indirect buffer (contains: vertex_count, instance_count, first_vertex, first_instance)
            debug!("VoxelRenderNode: issuing draw_indirect for chunk {:?}", pos);
            render_pass.draw_indirect(&buffers.indirect_buffer, 0);
        }
        debug!("Dropping render_pass (end draw)");
        drop(render_pass);
        debug!("Render pass dropped");

        debug!("voxel render node drew {} chunks for view", gpu_data.chunks.len());

         Ok(())
     }
 }

// VoxelComputeNode implemented as a ViewNode to run compute passes before the main render pass
#[derive(Default)]
struct VoxelComputeNode;

impl bevy::render::render_graph::ViewNode for VoxelComputeNode {
    type ViewQuery = (
        &'static ViewTarget,
        &'static ExtractedCamera,
        &'static ExtractedView,
        &'static ViewDepthTexture,
        &'static ViewUniformOffset,
    );

    fn run<'w>(
        &self,
        _graph: &mut RenderGraphContext,
        render_context: &mut bevy::render::renderer::RenderContext<'w>,
        (target, _camera, extracted_view, _depth, view_uniform_offset): bevy::ecs::query::QueryItem<'w, '_, Self::ViewQuery>,
        world: &'w World,
    ) -> Result<(), bevy::render::render_graph::NodeRunError> {
        debug!("VoxelComputeNode run method called");

        let gpu_data = world.get_resource::<GpuChunkData>().unwrap();
        let render_device = world.get_resource::<RenderDevice>().unwrap();

        // Only run the reset+compute once per frame. `clear_compute_issued` resets the
        // flag at extract time (once per frame). Here we CAS false->true; if we lose the
        // race (another view already ran compute), skip.
        if let Some(issued) = world.get_resource::<ComputeIssued>() {
            let did_set = issued.0.compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst).is_ok();
            if !did_set {
                debug!("VoxelComputeNode: compute already issued this frame, skipping");
                return Ok(());
            }
            debug!("VoxelComputeNode: issuing compute (first view this frame)");
        } else {
            debug!("VoxelComputeNode: ComputeIssued resource missing, proceeding with compute");
        }

        // GPU-side counter reset for chunks that were removed (ResetQueue filled during extract)
        if let Some(reset) = world.get_resource::<ResetPipeline>() {
            if let Some(reset_queue) = world.get_resource::<ResetQueue>() {
                if !reset_queue.0.is_empty() {
                    debug!("VoxelComputeNode: dispatching reset pipeline for {} removed chunks", reset_queue.0.len());
                    let mut rpass = render_context.command_encoder().begin_compute_pass(&ComputePassDescriptor { label: Some("voxel_reset_pass"), timestamp_writes: None });
                    rpass.set_pipeline(&reset.pipeline);
                    for item in reset_queue.0.iter() {
                        let reset_bg = render_device.create_bind_group("reset_per_chunk", &reset.bind_group_layout, &BindGroupEntries::sequential((item.counter_buffer.as_entire_binding(), reset.meta_buf_one.as_entire_binding())));
                        rpass.set_bind_group(0, &reset_bg, &[]);
                        rpass.dispatch_workgroups(1, 1, 1);
                    }
                    drop(rpass);
                    info!("voxel: reset dispatched for {} removed chunks", reset_queue.0.len());
                }
            }
        }

        // Dispatch compute passes only for chunks that are pending on the GPU (newly allocated buffers)
        if let Some(voxel_pipe) = world.get_resource::<VoxelPipeline>() {
            if let Some(on_gpu) = world.get_resource::<ComputePendingOnGpu>() {
                // Drain the pending set under the mutex so we can issue compute for each once
                if let Ok(mut guard) = on_gpu.0.lock() {
                    if !guard.is_empty() {
                        let pending_list: Vec<IVec3> = guard.drain().collect();
                        debug!("VoxelComputeNode: dispatching voxel compute for {} pending chunks", pending_list.len());
                        let mut cpass = render_context.command_encoder().begin_compute_pass(&ComputePassDescriptor { label: Some("voxel_compute_pass"), timestamp_writes: None });
                        // compute workgroup counts using ceil division to cover the full range when sizes
                        // are not exact multiples of the WGSL workgroup size (4)
                        const WG_SIZE: u32 = 4;
                        // Shader expects grid dimensions = CHUNK_SIZE+1 and CHUNK_HEIGHT+1
                        let grid_x = CHUNK_SIZE + 1;
                        let grid_y = CHUNK_HEIGHT + 1;
                        let workgroups_xz = ((grid_x + WG_SIZE - 1) / WG_SIZE).max(1);
                        let workgroups_y = ((grid_y + WG_SIZE - 1) / WG_SIZE).max(1);

                        // First pass: generate per-cell dual vertices
                        cpass.set_pipeline(&voxel_pipe.compute_pipeline_gen);
                        for pos in pending_list.iter() {
                            if let Some(buffers) = gpu_data.chunks.get(pos) {
                                cpass.set_bind_group(0, &buffers.bind_group, &[]);
                                cpass.dispatch_workgroups(workgroups_xz, workgroups_y, workgroups_xz);
                            }
                        }

                        // Second pass: emit triangles connecting dual vertices
                        cpass.set_pipeline(&voxel_pipe.compute_pipeline_emit);
                        for pos in pending_list.iter() {
                            if let Some(buffers) = gpu_data.chunks.get(pos) {
                                cpass.set_bind_group(0, &buffers.bind_group, &[]);
                                cpass.dispatch_workgroups(workgroups_xz, workgroups_y, workgroups_xz);
                            }
                        }
                        drop(cpass);
                        info!("voxel: compute dispatched for {} pending chunks", pending_list.len());

                        // Copy per-chunk counter (u32) into the indirect buffer's vertex_count field so draw_indirect uses it.
                        // This must happen after compute dispatch in the same encoder to preserve ordering.
                        for pos in pending_list.iter() {
                            if let Some(buffers) = gpu_data.chunks.get(pos) {
                                // Copy 4 bytes (u32) from counter_buffer offset 0 -> indirect_buffer offset 0
                                render_context.command_encoder().copy_buffer_to_buffer(
                                    &buffers.counter_buffer,
                                    0,
                                    &buffers.indirect_buffer,
                                    0,
                                    4u64,
                                );
                            }
                        }
                     }
                 }
             } else {
                debug!("VoxelComputeNode: no VoxelPipeline available to dispatch compute");
             }
        }

        Ok(())
    }
}

