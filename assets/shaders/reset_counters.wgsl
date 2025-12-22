struct Counter {
    counter: atomic<u32>,
    pad: array<u32, 63u>,
};

struct ResetMeta {
    num_counters: u32,
    _pad: u32,
};

@group(0) @binding(0) var<storage, read_write> counters: array<Counter>;
@group(0) @binding(1) var<uniform> reset_meta: ResetMeta;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let idx = id.x;
    if (idx >= reset_meta.num_counters) { return; }
    atomicStore(&counters[idx].counter, 0u);
}
