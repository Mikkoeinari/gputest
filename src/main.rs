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

#[derive(Resource, Debug)]
struct ComputePendingOnGpu(Mutex<HashSet<IVec3>>);

impl Default for ComputePendingOnGpu {
    fn default() -> Self { ComputePendingOnGpu(Mutex::new(HashSet::new())) }
}

#[derive(Debug)]
struct ResetItem {
    pub counter_buffer: Buffer,
}

#[derive(Resource, Default, Debug)]
struct ResetQueue(pub Vec<ResetItem>);

#[derive(Resource, Debug)]
struct ComputeIssued(AtomicBool);

impl Default for ComputeIssued {
    fn default() -> Self {
        ComputeIssued(AtomicBool::new(false))
    }
}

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

        render_app.add_render_graph_node::<bevy::render::render_graph::ViewNodeRunner<VoxelComputeNode>>(Core3d, Node3d::StartMainPass);
        render_app.add_render_graph_node::<bevy::render::render_graph::ViewNodeRunner<VoxelRenderNode>>(Core3d, Node3d::MainOpaquePass);

        render_app
            .init_resource::<ComputeIssued>()
            .init_resource::<ComputePendingOnGpu>()
            .init_resource::<ResetQueue>()
            .init_resource::<GpuChunkData>()

            .add_systems(Render, setup_voxel_pipeline)
            .add_systems(ExtractSchedule, (clear_compute_issued, extract_chunks))
            .add_systems(Render, (prepare_gpu_chunks, queue_compute_work).chain())
            .add_systems(Startup, setup_render_graph_node_and_edge);
    }
}

fn setup_render_graph_node_and_edge(mut render_graph: ResMut<render_graph::RenderGraph>, mut done: Local<bool>) {
    if *done {
        return;
    }
    render_graph.add_node_edge(Node3d::StartMainPass, Node3d::MainOpaquePass);
    *done = true;
}

#[derive(Component, Clone)]
pub struct VoxelChunk {
    pub position: IVec3,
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
}

const CHUNK_SIZE: u32 = 16;
const CHUNK_HEIGHT: u32 = 196;
const VIEW_DISTANCE: i32 = 12;
const ALIGN_STRIDE: u64 = 256;
const MAX_VERTICES_MUL: usize = 1;

#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct GpuVertex {
    position: [f32; 4],
    normal: [f32; 4],
}

#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct GpuChunkInfo {
    chunk_pos_xz: [i32; 2],
    pad0: u32,
    pad1: u32,
}

#[derive(Resource, Default, Debug)]
struct GpuChunkData {
    chunks: HashMap<IVec3, ChunkGpuBuffers>,
}

#[derive(Resource, Default, Debug)]
struct ExtractedChunks(std::collections::HashSet<IVec3>);


#[derive(Resource,  Debug)]
struct ChunkGpuBuffers {
    density_buffer: Buffer,
    vertex_buffer: Buffer,
    counter_buffer: Buffer,
    uniform_buffer: Buffer,
    indirect_buffer: Buffer,
    cell_vertices_buffer: Buffer,
    bind_group: BindGroup,
    draw_bind_group: Option<BindGroup>,
}

#[derive(Resource, Debug)]
struct ResetPipeline {
    pipeline: ComputePipeline,
    bind_group_layout: BindGroupLayout,
    meta_buf_one: Buffer,
}
#[derive(Resource, Default)]
struct LastCameraPos(pub Vec3);
fn setup(mut commands: Commands, mut materials: ResMut<Assets<StandardMaterial>>) {
    let camera_start = Vec3::new(30.0, 120.0, 30.0);
    commands.spawn((
        Camera3d::default(),
        Projection::Perspective(PerspectiveProjection {
            far: 10000.0,
            ..default()
        }),
        Transform::from_xyz(camera_start.x, camera_start.y, camera_start.z).looking_at(Vec3::new(0.0, 0.0, 0.0), Vec3::Y),
        Msaa::Sample4,
    ));
    commands.insert_resource(LastCameraPos(camera_start));

    commands.spawn((
        DirectionalLight {
            illuminance: 15000.0,
            shadows_enabled: true,
            ..default()
        },
        Transform::from_rotation(Quat::from_euler(EulerRot::XYZ, -0.7, 0.3, 0.0)),
    ));

    commands.insert_resource(AmbientLight {
        color: Color::srgb(0.6, 0.7, 0.8),
        brightness: 0.3,
        affects_lightmapped_meshes: false,
    });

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
}

#[derive(Component)]
struct StatsText;

fn update_ui(
    stats: Res<TerrainStats>,
    camera_query: Query<&Transform, With<Camera3d>>,
    mut text_query: Query<&mut Text, With<StatsText>>,
    time: Res<Time>,
    mut last_pos: ResMut<LastCameraPos>,
) {
    if let Ok(camera_transform) = camera_query.single() {
        if let Ok(mut text) = text_query.single_mut() {
            let pos = camera_transform.translation;
            let forward = camera_transform.forward();
            let (yaw, pitch, _roll) = camera_transform.rotation.to_euler(EulerRot::YXZ);

            let dt = time.delta_secs().max(1e-6);
            let delta = pos - last_pos.0;
            let speed_m_s = delta.length() / dt; // meters per second (one voxel = 1 m)
            let speed_kmh = speed_m_s * 3.6;

            last_pos.0 = pos;

            let yaw_deg = yaw.to_degrees();
            let pitch_deg = pitch.to_degrees();

            **text = format!(
                "GPU Voxel Terrain (Chunks: {})\nSpeed: {:.1} km/h\nPos: ({:.1}, {:.1}, {:.1})\nForward: ({:.3}, {:.3}, {:.3})\nYaw: {:+.1}° Pitch: {:+.1}°\nWASD: Move | Space/Ctrl: Up/Down | Right Mouse: Look",
                stats.chunk_count,
                speed_kmh,
                pos.x, pos.y, pos.z,
                forward.x, forward.y, forward.z,
                yaw_deg, pitch_deg
            );
        }
    }
}

fn update_camera(
    mut camera_query: Query<&mut Transform, With<Camera3d>>,
    time: Res<Time>,
    keys: Res<ButtonInput<KeyCode>>,
    mut mouse_motion_events: MessageReader<MouseMotion>,
    _mouse_button: Res<ButtonInput<MouseButton>>,
) {
    let mut transform = match camera_query.single_mut() {
        Ok(t) => t,
        Err(_) => {
            return;
        }
    };

    let speed = if keys.pressed(KeyCode::ShiftLeft) { 200.0 } else { 20.0 };
    let move_speed = speed * time.delta_secs();

    let forward = transform.forward();
    let right = transform.right();
    let mut proposed = transform.translation;
    if keys.pressed(KeyCode::KeyW) { proposed += forward * move_speed; }
    if keys.pressed(KeyCode::KeyS) { proposed -= forward * move_speed; }
    if keys.pressed(KeyCode::KeyA) { proposed -= right * move_speed; }
    if keys.pressed(KeyCode::KeyD) { proposed += right * move_speed; }
    if keys.pressed(KeyCode::Space) { proposed.y += move_speed; }
    if keys.pressed(KeyCode::ControlLeft) { proposed.y -= move_speed; }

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

    transform.translation = proposed;
}

fn update_chunks(
    mut commands: Commands,
    camera_query: Query<&Transform, With<Camera3d>>,
    mut chunk_manager: ResMut<ChunkManager>,
    mut stats: ResMut<TerrainStats>,
) {
    let camera_transform = camera_query.single();
    let mut camera_chunk = world_to_chunk(camera_transform.unwrap().translation);
    camera_chunk.y = 0;

    if camera_chunk == chunk_manager.last_camera_chunk {
        return;
    }
    chunk_manager.last_camera_chunk = camera_chunk;

    chunk_manager.chunks.retain(|chunk_data| {
        let distance = (chunk_data.position - camera_chunk).abs();
        if distance.x > VIEW_DISTANCE  || distance.z > VIEW_DISTANCE {
            commands.entity(chunk_data.entity).despawn();
            false
        } else {
            true
        }
    });

    for x in -VIEW_DISTANCE..=VIEW_DISTANCE {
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

                let entity = commands.spawn((
                    Transform::from_translation(chunk_to_world(chunk_pos)),
                    Visibility::default(),
                    VoxelChunk {
                        position: chunk_pos,
                    },
                )).id();

                chunk_manager.chunks.push(ChunkData {
                    entity,
                    position: chunk_pos,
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
    bind_group_layout: BindGroupLayout,
    view_bind_group_layout: BindGroupLayout,
    _msaa_samples: u32,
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
    let shader = unsafe {
        render_device.create_shader_module(ShaderModuleDescriptor {
            label: Some("mc_draw_shader"),
            source: ShaderSource::Wgsl(include_str!("../assets/shaders/mc_draw.wgsl").into()),
        })
    };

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
            visibility: ShaderStages::VERTEX | ShaderStages::FRAGMENT,
            ty: BindingType::Buffer {
                ty: BufferBindingType::Uniform,
                has_dynamic_offset: true,
                min_binding_size: None,
            },
            count: None,
        }
    ]);

    let pipeline_layout = render_device.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: Some("mc_draw_pipeline_layout"),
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
            cull_mode: None,
            polygon_mode: PolygonMode::Fill,
            unclipped_depth: false,
            conservative: false,
        },
        depth_stencil: Some(DepthStencilState {
            format: TextureFormat::Depth32Float,
            depth_write_enabled: true,
            depth_compare: CompareFunction::GreaterEqual,
            stencil: StencilState::default(),
            bias: DepthBiasState::default(),
        }),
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

    VoxelRenderPipeline { pipeline: render_pipeline, bind_group_layout: draw_bind_group_layout, view_bind_group_layout, _msaa_samples: msaa_samples }
}

fn setup_voxel_pipeline(mut commands: Commands, render_device: Res<RenderDevice>) {
    let pipeline = create_voxel_pipeline(&render_device);
    commands.insert_resource(pipeline);

    let samples = 4u32;
    let render_pipeline = create_voxel_render_pipeline(&render_device, samples);
    commands.insert_resource(render_pipeline.clone());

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

    let meta_buf_one = render_device.create_buffer_with_data(&BufferInitDescriptor {
        label: Some("reset_meta_one"),
        contents: bytemuck::cast_slice(&[1u32, 0u32]),
        usage: BufferUsages::UNIFORM,
    });

    commands.insert_resource(ResetPipeline { pipeline: reset_pipeline_gpu, bind_group_layout: reset_bind_group_layout, meta_buf_one });
}
fn extract_chunks(
    mut commands: Commands,
    mut gpu_data: ResMut<GpuChunkData>,
    chunks: bevy::render::Extract<Query<&VoxelChunk>>,
) {
    let active_chunks: HashSet<IVec3> = chunks.iter().map(|c| c.position).collect();

    let before = gpu_data.chunks.len();
    gpu_data.chunks.retain(|pos, _| active_chunks.contains(pos));
    let after = gpu_data.chunks.len();
    if before != after {
    }

    commands.insert_resource(ExtractedChunks(active_chunks));
}

fn prepare_gpu_chunks(
    mut gpu_data: ResMut<GpuChunkData>,
    extracted: Option<Res<ExtractedChunks>>,
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
    pipeline: Option<Res<VoxelPipeline>>,
    render_pipeline: Option<Res<VoxelRenderPipeline>>,
    on_gpu: Option<Res<ComputePendingOnGpu>>,
) {
    let pipeline = match pipeline {
        Some(p) => p,
        None => return,
    };

    let chunk_set = match extracted {
        Some(res) => res.0.clone(),
        None => {
            return;
        }
    };

    for chunk_pos in chunk_set.iter() {
        let _lod = 0u32;
        if gpu_data.chunks.contains_key(chunk_pos) {
            continue;
        }

        let grid_x = (CHUNK_SIZE + 1) as usize;
        let grid_y = (CHUNK_HEIGHT + 1) as usize;
        let density_size = grid_x * grid_y * grid_x;
        let cell_count = grid_x * grid_y * grid_x;
        let max_vertices = cell_count * MAX_VERTICES_MUL;

        let density_buffer = render_device.create_buffer(&BufferDescriptor {
            label: Some("density_buffer"),
            size: (density_size * std::mem::size_of::<f32>()) as u64,
            usage: BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let vertex_buffer = render_device.create_buffer(&BufferDescriptor {
            label: Some("vertex_buffer"),
            size: (max_vertices * std::mem::size_of::<GpuVertex>()) as u64,
            usage: BufferUsages::STORAGE | BufferUsages::VERTEX | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });



        let counter_buffer = render_device.create_buffer(&BufferDescriptor {
            label: Some("counter_buffer"),
            size: ALIGN_STRIDE,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let cell_vertices_buffer = render_device.create_buffer(&BufferDescriptor {
            label: Some("cell_vertices_buffer"),
            size: (cell_count * std::mem::size_of::<[f32;4]>()) as u64,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        {
            let zeros: Vec<f32> = vec![0.0f32; cell_count * 4];
            render_queue.write_buffer(&cell_vertices_buffer, 0, bytemuck::cast_slice(&zeros));
        }

        let chunk_info = GpuChunkInfo {
            chunk_pos_xz: [chunk_pos.x, chunk_pos.z],
            pad0: 0,
            pad1: 0,
        };

        let uniform_buffer = render_device.create_buffer_with_data(&BufferInitDescriptor {
            label: Some("chunk_uniform"),
            contents: bytemuck::cast_slice(&[chunk_info]),
            usage: BufferUsages::UNIFORM,
        });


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

        let draw_bg = if let Some(render_pipeline) = &render_pipeline {
            Some(render_device.create_bind_group(
                "voxel_draw_bg",
                &render_pipeline.bind_group_layout,
                &BindGroupEntries::sequential((vertex_buffer.as_entire_binding(),)),
            ))
        } else {
            None
        };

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
        if let Some(on_gpu) = &on_gpu {
            if let Ok(mut guard) = on_gpu.0.lock() {
                guard.insert(*chunk_pos);
            }
        }
    }
}
fn queue_compute_work(gpu_data: Res<GpuChunkData>, render_queue: Res<RenderQueue>, reset_pipeline: Option<Res<ResetPipeline>>) {
    if reset_pipeline.is_some() {
        return;
    }
    let zero = [0u32];
    for buffers in gpu_data.chunks.values() {
        render_queue.write_buffer(&buffers.counter_buffer, 0, bytemuck::cast_slice(&zero));
    }
}

#[derive(Default)]
struct VoxelRenderNode;

impl bevy::render::render_graph::ViewNode for VoxelRenderNode {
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
        (target, _camera, _extracted_view, view_depth, view_uniform_offset): bevy::ecs::query::QueryItem<'w, '_, Self::ViewQuery>,
        world: &'w World,
    ) -> Result<(), bevy::render::render_graph::NodeRunError> {
        if world.get_resource::<VoxelPipeline>().is_none() {
            debug!("VoxelPipeline resource not found (compute skipped)");
        }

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

        let render_device = match world.get_resource::<RenderDevice>() {
            Some(d) => d,
            None => return Ok(()),
        };

        let clip_from_world_array = if let Some(mat) = _extracted_view.clip_from_world {
            mat.to_cols_array()
        } else {
            Mat4::IDENTITY.to_cols_array()
        };

        let view_uniforms = world.resource::<bevy::render::view::ViewUniforms>();
        let view_binding = view_uniforms.uniforms.binding().unwrap();
        let view_bg = render_device.create_bind_group(
            "voxel_view_bg",
            &render_pipeline.view_bind_group_layout,
            &BindGroupEntries::sequential((view_binding,)),
        );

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
            for v in debug_vs.iter() {
                let v4 = clip_from_world_mat * v.extend(1.0);
                if v4.w.abs() > f32::EPSILON {
                }
            }
            tested += 1;
        }

        let depth_attachment = view_depth.get_attachment(StoreOp::Store);

        let mut render_pass = render_context.begin_tracked_render_pass(RenderPassDescriptor {
            label: Some("voxel_draw_pass"),
            color_attachments: &[Some(target.get_color_attachment())],
            depth_stencil_attachment: Some(depth_attachment),
            timestamp_writes: None,
            occlusion_query_set: None,
        });

        render_pass.set_render_pipeline(&render_pipeline.pipeline);


        for (_pos, buffers) in gpu_data.chunks.iter() {
            let mesh_bg = match &buffers.draw_bind_group {
                Some(bg) => bg,
                None => continue,
            };
            render_pass.set_bind_group(0, mesh_bg, &[]);
            render_pass.set_bind_group(1, &view_bg, &[view_uniform_offset.offset]);
            render_pass.draw_indirect(&buffers.indirect_buffer, 0);
        }

        drop(render_pass);

         Ok(())
     }
 }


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
        (_target, _camera, _extracted_view, _depth, _view_uniform_offset): bevy::ecs::query::QueryItem<'w, '_, Self::ViewQuery>,
        world: &'w World,
    ) -> Result<(), bevy::render::render_graph::NodeRunError> {

        let gpu_data = world.get_resource::<GpuChunkData>().unwrap();
        let render_device = world.get_resource::<RenderDevice>().unwrap();

        if let Some(issued) = world.get_resource::<ComputeIssued>() {
            let did_set = issued.0.compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst).is_ok();
            if !did_set {
                return Ok(());
            }
        } else {
        }

        if let Some(reset) = world.get_resource::<ResetPipeline>() {
            if let Some(reset_queue) = world.get_resource::<ResetQueue>() {
                if !reset_queue.0.is_empty() {
                    let mut rpass = render_context.command_encoder().begin_compute_pass(&ComputePassDescriptor { label: Some("voxel_reset_pass"), timestamp_writes: None });
                    rpass.set_pipeline(&reset.pipeline);
                    for item in reset_queue.0.iter() {
                        let reset_bg = render_device.create_bind_group("reset_per_chunk", &reset.bind_group_layout, &BindGroupEntries::sequential((item.counter_buffer.as_entire_binding(), reset.meta_buf_one.as_entire_binding())));
                        rpass.set_bind_group(0, &reset_bg, &[]);
                        rpass.dispatch_workgroups(1, 1, 1);
                    }
                    drop(rpass);
                }
            }
        }

        if let Some(voxel_pipe) = world.get_resource::<VoxelPipeline>() {
            if let Some(on_gpu) = world.get_resource::<ComputePendingOnGpu>() {
                if let Ok(mut guard) = on_gpu.0.lock() {
                    if !guard.is_empty() {
                        let pending_list: Vec<IVec3> = guard.drain().collect();
                        let mut cpass = render_context.command_encoder().begin_compute_pass(&ComputePassDescriptor { label: Some("voxel_compute_pass"), timestamp_writes: None });

                        const WG_SIZE: u32 = 4;
                        let grid_x = CHUNK_SIZE + 1;
                        let grid_y = CHUNK_HEIGHT + 1;
                        let workgroups_xz = ((grid_x + WG_SIZE - 1) / WG_SIZE).max(1);
                        let workgroups_y = ((grid_y + WG_SIZE - 1) / WG_SIZE).max(1);

                        cpass.set_pipeline(&voxel_pipe.compute_pipeline_gen);
                        for pos in pending_list.iter() {
                            if let Some(buffers) = gpu_data.chunks.get(pos) {
                                cpass.set_bind_group(0, &buffers.bind_group, &[]);
                                cpass.dispatch_workgroups(workgroups_xz, workgroups_y, workgroups_xz);
                            }
                        }

                        cpass.set_pipeline(&voxel_pipe.compute_pipeline_emit);
                        for pos in pending_list.iter() {
                            if let Some(buffers) = gpu_data.chunks.get(pos) {
                                cpass.set_bind_group(0, &buffers.bind_group, &[]);
                                cpass.dispatch_workgroups(workgroups_xz, workgroups_y, workgroups_xz);
                            }
                        }
                        drop(cpass);

                        for pos in pending_list.iter() {
                            if let Some(buffers) = gpu_data.chunks.get(pos) {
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
             }
        }

        Ok(())
    }
}
