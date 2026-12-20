// Categorical node-wise accumulator (4 u8 realizations packed per u32).

struct CatAccParams {
    n_nodes: u32,
    batch: u32,
    n_categories: u32,
    words_per_node: u32,
};

@group(0) @binding(0) var<uniform> params: CatAccParams;
@group(0) @binding(1) var<storage, read> packed_cats: array<u32>;
@group(0) @binding(2) var<storage, read_write> cat_counts: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let node = gid.x + gid.y * 4194240u;
    if node >= params.n_nodes {
        return;
    }
    let k = params.n_categories;
    let base = node * params.words_per_node;
    let out_base = node * k;
    for (var b: u32 = 0u; b < params.batch; b = b + 1u) {
        let word = packed_cats[base + (b >> 2u)];
        let shift = (b & 3u) * 8u;
        let c = (word >> shift) & 0xFFu;
        if c < k {
            cat_counts[out_base + c] = cat_counts[out_base + c] + 1u;
        }
    }
}
