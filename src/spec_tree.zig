//! Lossless 12-Node 2-Branch DFlash2 Token Tree (Phase 7A — Speculative Tree Decoding).
//!
//! Exploits the already-computed DFlash2 `top-16` logits + rank-256 `CandidateSelector`
//! (`pred_cb`, `succ_cb`, `sel_hidden_out`) on CPU (< 0.03 ms) to expand up to 2 early
//! ambiguous spine positions into a 12-node causal tree (`MAX_TREE_NODES = 12`,
//! `MAX_TREE_DEPTH = 8`) with zero extra draft GPU passes.
//!
//! Exact mathematical losslessness:
//!   - Greedy (`T <= 0`): walks from root 0 checking exact target argmax at each visited
//!     node against its children; bitwise identical token stream to non-speculative decode.
//!   - Stochastic (`T > 0`): exact multi-round SpecInfer / Leviathan-Chen tree rejection
//!     sampling. For sibling children `{c0, c1}` of the same parent, `c0 ~ q_0` and
//!     `c1 ~ q_1 = renorm(q_0 \ {tok(c0)})`. Conditioned on `(tok(c0), Round 0 rejected)`,
//!     Round 1 emits exactly `p_res = norm(max(0, p - q_0))` for every `tok(c0)`, so
//!     marginalizing yields `P(emit v) = min(p(v), q_0(v)) + max(0, p(v) - q_0(v)) = p(v)`.

const std = @import("std");
const tiger = @import("tiger.zig");
const kernels_mod = @import("kernels.zig");
const spec = @import("speculative.zig");

pub const MAX_TREE_NODES: usize = 16;
pub const DEFAULT_TREE_NODES: usize = 12;
pub const MIN_TREE_NODES: usize = 8;
pub const MAX_TREE_DEPTH: usize = 8; // depths 0..7 inclusive (root + up to 7 draft steps)
pub const MAX_CHILDREN: usize = 3;
pub const DEFAULT_BRANCH_PROB_THRESH: f64 = 0.12;
pub const DEFAULT_GREEDY_LOGIT_GAP: f64 = 2.0;
pub const DEFAULT_TREE_ADAPTIVE_CONF_THRESH: f64 = 0.18;

inline fn bf16ToF32(v: u16) f32 {
    return @bitCast(@as(u32, v) << 16);
}

/// Merged global top-16 candidates for a single DFlash2 draft slot.
pub const SlotCandidates = struct {
    count: usize = 0,
    entries: [spec.DFLASH2_SELECTOR_TOP_K]kernels_mod.TopKEntry = @splat(.{
        .logit = -std.math.inf(f32),
        .token_id = 0,
    }),
};

/// Merge local (and optional TP peer) `LocalTopKOutput` into global sorted top-16 `SlotCandidates`.
pub fn mergeSlotTopK(
    local: *const kernels_mod.LocalTopKOutput,
    peer: ?*const kernels_mod.LocalTopKOutput,
) SlotCandidates {
    var merged: [2 * spec.DFLASH2_SELECTOR_TOP_K]kernels_mod.TopKEntry = undefined;
    var n: usize = 0;

    const c0: usize = @min(local.count, spec.DFLASH2_SELECTOR_TOP_K);
    for (0..c0) |i| {
        merged[n] = local.entries[i];
        n += 1;
    }
    if (peer) |p| {
        const c1: usize = @min(p.count, spec.DFLASH2_SELECTOR_TOP_K);
        for (0..c1) |i| {
            merged[n] = p.entries[i];
            n += 1;
        }
    }
    std.mem.sort(kernels_mod.TopKEntry, merged[0..n], {}, struct {
        fn lessThan(_: void, a: kernels_mod.TopKEntry, b: kernels_mod.TopKEntry) bool {
            if (a.logit != b.logit) return a.logit > b.logit;
            return a.token_id < b.token_id;
        }
    }.lessThan);

    var out = SlotCandidates{};
    const topk_n = @min(n, spec.DFLASH2_SELECTOR_TOP_K);
    out.count = topk_n;
    for (0..topk_n) |i| {
        out.entries[i] = merged[i];
    }
    return out;
}

/// Value-type view of a single node in a `DraftTree`.
pub const TreeNode = struct {
    token: u32 = 0,
    parent: i8 = -1,
    depth: u8 = 0,
    slot_idx: u8 = 0,
    pos_delta: u32 = 0,
    ancestor_mask: u16 = 1,
    q_dist: spec.CandidateDist = .{},
    children: [MAX_CHILDREN]u8 = @splat(0),
    child_count: u8 = 0,
};

/// Structure-of-Arrays representation of a causal speculative verification tree (`1..12` nodes).
/// Node 0 is always the anchor token; nodes `1..count-1` are draft tokens in topological order.
pub const DraftTree = struct {
    count: usize = 1,
    tokens: [MAX_TREE_NODES]u32 = @splat(0),
    parent: [MAX_TREE_NODES]i8 = @splat(-1),
    depth: [MAX_TREE_NODES]u8 = @splat(0),
    slot_idx: [MAX_TREE_NODES]u8 = @splat(0),
    pos_deltas: [MAX_TREE_NODES]u32 = @splat(0),
    ancestor_masks: [MAX_TREE_NODES]u16 = @splat(0),
    q_dists: [MAX_TREE_NODES]spec.CandidateDist = @splat(.{}),
    children: [MAX_TREE_NODES][MAX_CHILDREN]u8 = @splat(@splat(0)),
    child_count: [MAX_TREE_NODES]u8 = @splat(0),

    pub fn initRoot(anchor_tok: u32) DraftTree {
        var t = DraftTree{};
        t.count = 1;
        t.tokens[0] = anchor_tok;
        t.parent[0] = -1;
        t.depth[0] = 0;
        t.slot_idx[0] = 0;
        t.pos_deltas[0] = 0;
        t.ancestor_masks[0] = 1; // bit 0 set: root attends to itself
        return t;
    }

    /// Append a child node under `parent_idx`, maintaining topological order and exact bitmasks.
    pub fn addChild(
        self: *DraftTree,
        parent_idx: u8,
        token: u32,
        slot_idx: u8,
        q_dist: spec.CandidateDist,
    ) u8 {
        tiger.assertAlways(self.count < MAX_TREE_NODES, "DraftTree exceeds MAX_TREE_NODES");
        tiger.assertAlways(parent_idx < self.count, "DraftTree parent_idx out of bounds");
        const p: usize = parent_idx;
        const p_cc: usize = self.child_count[p];
        tiger.assertAlways(p_cc < MAX_CHILDREN, "DraftTree parent exceeds MAX_CHILDREN");

        const child_depth: u8 = self.depth[p] + 1;
        tiger.assertAlways(child_depth < MAX_TREE_DEPTH, "DraftTree depth exceeds MAX_TREE_DEPTH");
        tiger.assertAlways(slot_idx < spec.MAX_DRAFT_TOKENS, "DraftTree slot_idx out of bounds");

        const idx: usize = self.count;
        const idx_u8: u8 = @intCast(idx);
        const shift: u4 = @intCast(idx);

        self.tokens[idx] = token;
        self.parent[idx] = @intCast(parent_idx);
        self.depth[idx] = child_depth;
        self.slot_idx[idx] = slot_idx;
        self.pos_deltas[idx] = @as(u32, child_depth);
        self.ancestor_masks[idx] = self.ancestor_masks[p] | (@as(u16, 1) << shift);
        self.q_dists[idx] = q_dist;
        self.child_count[idx] = 0;

        self.children[p][p_cc] = idx_u8;
        self.child_count[p] = @intCast(p_cc + 1);
        self.count = idx + 1;
        return idx_u8;
    }

    pub fn node(self: *const DraftTree, idx: usize) TreeNode {
        tiger.assertAlways(idx < self.count, "DraftTree.node index out of bounds");
        return .{
            .token = self.tokens[idx],
            .parent = self.parent[idx],
            .depth = self.depth[idx],
            .slot_idx = self.slot_idx[idx],
            .pos_delta = self.pos_deltas[idx],
            .ancestor_mask = self.ancestor_masks[idx],
            .q_dist = self.q_dists[idx],
            .children = self.children[idx],
            .child_count = self.child_count[idx],
        };
    }

    /// TigerStyle structural invariant verification (release-active).
    pub fn validate(self: *const DraftTree) void {
        tiger.assertAlways(self.count >= 1 and self.count <= MAX_TREE_NODES, "DraftTree count out of [1..12]");
        tiger.assertAlways(self.parent[0] == -1, "DraftTree root parent must be -1");
        tiger.assertAlways(self.depth[0] == 0, "DraftTree root depth must be 0");
        tiger.assertAlways(self.pos_deltas[0] == 0, "DraftTree root pos_delta must be 0");
        tiger.assertAlways(self.ancestor_masks[0] == 1, "DraftTree root ancestor_mask must be 1");

        var total_edges: usize = 0;
        for (0..self.count) |i| {
            const cc: usize = self.child_count[i];
            tiger.assertAlways(cc <= MAX_CHILDREN, "DraftTree child_count > MAX_CHILDREN");
            total_edges += cc;
            for (0..cc) |ci| {
                const c: usize = self.children[i][ci];
                tiger.assertAlways(c > i and c < self.count, "DraftTree child index non-topological or OOB");
                tiger.assertAlways(self.parent[c] == @as(i8, @intCast(i)), "DraftTree parent/child mismatch");
            }
            if (i == 0) continue;

            tiger.assertAlways(self.parent[i] >= 0 and @as(usize, @intCast(self.parent[i])) < i, "DraftTree non-topological parent");
            const p: usize = @intCast(self.parent[i]);
            tiger.assertAlways(self.depth[i] == self.depth[p] + 1, "DraftTree depth != parent.depth + 1");
            tiger.assertAlways(self.depth[i] < MAX_TREE_DEPTH, "DraftTree depth >= MAX_TREE_DEPTH");
            tiger.assertAlways(self.pos_deltas[i] == @as(u32, self.depth[i]), "DraftTree pos_delta != depth");
            const expected_mask: u16 = self.ancestor_masks[p] | (@as(u16, 1) << @as(u4, @intCast(i)));
            tiger.assertAlways(self.ancestor_masks[i] == expected_mask, "DraftTree ancestor_mask mismatch");
        }
        tiger.assertAlways(total_edges == self.count - 1, "DraftTree edge count != count - 1");
    }
};

/// Result of verifying a `DraftTree` against target `LocalTopKOutput` slots `[0..tree.count)`.
pub const TreeVerifyResult = struct {
    accepted_count: usize = 0,
    accepted_nodes: [spec.MAX_DRAFT_TOKENS]u8 = @splat(0),
    accepted_tokens: [spec.MAX_DRAFT_TOKENS]u32 = @splat(0),
    bonus_token: u32 = 0,
    last_node: u8 = 0,
};

/// Remove `exclude_tok` from `dist` and renormalize remaining probabilities to sum to 1.0.
/// Used for without-replacement sibling draft distributions `q_1 = renorm(q_0 \ {tok_0})`.
pub fn removeCandidateAndRenorm(dist: *const spec.CandidateDist, exclude_tok: u32) spec.CandidateDist {
    var out = spec.CandidateDist{};
    var rem_sum: f64 = 0.0;
    for (0..dist.count) |i| {
        if (dist.ids[i] == exclude_tok) continue;
        out.ids[out.count] = dist.ids[i];
        out.probs[out.count] = dist.probs[i];
        rem_sum += dist.probs[i];
        out.count += 1;
    }
    if (out.count == 0 or rem_sum <= 1e-12 or !std.math.isFinite(rem_sum)) {
        return .{};
    }
    const inv_sum = 1.0 / rem_sum;
    for (0..out.count) |i| {
        out.probs[i] *= inv_sum;
    }
    return out;
}

const SlotEval = struct {
    chosen_tok: u32,
    chosen_idx: usize,
    best_idx: usize,
    best_score: f64,
    top1_prob: f64,
    n_cands: usize,
    scores: [spec.DFLASH2_SELECTOR_TOP_K]f64,
    q_dist: spec.CandidateDist,
};

fn sampleCandidateDist(dist: *const spec.CandidateDist, rng: anytype) usize {
    tiger.assertAlways(dist.count > 0, "sampleCandidateDist requires count > 0");
    const u = rng.nextF64();
    var acc: f64 = 0.0;
    for (0..dist.count) |c| {
        acc += dist.probs[c];
        if (u < acc) return c;
    }
    return dist.count - 1;
}

fn sampleTargetDist(dist: *const spec.TargetDist, rng: anytype) u32 {
    tiger.assertAlways(dist.count > 0, "sampleTargetDist requires count > 0");
    const u = rng.nextF64();
    var acc: f64 = 0.0;
    for (0..dist.count) |i| {
        acc += dist.probs[i];
        if (u < acc) return dist.ids[i];
    }
    return dist.ids[dist.count - 1];
}

/// Exact DFlash2 `CandidateSelector` scoring for one `(prev_tok, slot)` step:
///   `score(c) = base_logit(c) + dot(pred_cb[prev_tok] * g[slot], succ_cb[c])`.
fn evalSelectorSlot(
    prev_tok: u32,
    slot: usize,
    cands: *const SlotCandidates,
    sel_hidden_out: []const u16,
    pred_cb: []const u16,
    succ_cb: []const u16,
    temperature: f32,
    rng: anytype,
) SlotEval {
    const rank = spec.DFLASH2_SELECTOR_RANK;
    const n_cands = @min(cands.count, spec.DFLASH2_SELECTOR_TOP_K);
    tiger.assertAlways(n_cands > 0, "evalSelectorSlot requires >= 1 candidate");

    const p_off = @as(usize, prev_tok) * rank;
    const g_off = slot * rank;
    tiger.assertAlways(p_off + rank <= pred_cb.len, "pred_cb index out of bounds");
    tiger.assertAlways(g_off + rank <= sel_hidden_out.len, "sel_hidden_out index out of bounds");

    var q_vec: [rank]f32 = undefined;
    for (0..rank) |r_i| {
        q_vec[r_i] = bf16ToF32(pred_cb[p_off + r_i]) * bf16ToF32(sel_hidden_out[g_off + r_i]);
    }

    var scores: [spec.DFLASH2_SELECTOR_TOP_K]f64 = @splat(-std.math.inf(f64));
    var q_dist = spec.CandidateDist{ .count = n_cands };
    var best_idx: usize = 0;
    var best_score: f64 = -std.math.inf(f64);

    for (0..n_cands) |c| {
        const cid = cands.entries[c].token_id;
        const s_off = @as(usize, cid) * rank;
        tiger.assertAlways(s_off + rank <= succ_cb.len, "succ_cb index out of bounds");

        var dot_val: f32 = 0.0;
        for (0..rank) |r_i| {
            dot_val += q_vec[r_i] * bf16ToF32(succ_cb[s_off + r_i]);
        }
        const sc = @as(f64, cands.entries[c].logit) + @as(f64, dot_val);
        scores[c] = sc;
        q_dist.ids[c] = cid;

        if (sc > best_score or (sc == best_score and cid < q_dist.ids[best_idx])) {
            best_score = sc;
            best_idx = c;
        }
    }

    var chosen_idx: usize = best_idx;
    var top1_prob: f64 = 1.0;
    if (temperature <= 0.0) {
        var sum_e: f64 = 0.0;
        for (0..n_cands) |c| {
            q_dist.probs[c] = if (c == best_idx) 1.0 else 0.0;
            sum_e += @exp(scores[c] - best_score);
        }
        top1_prob = if (sum_e > 0.0 and std.math.isFinite(sum_e)) (1.0 / sum_e) else 1.0;
    } else {
        const inv_t: f64 = 1.0 / @as(f64, temperature);
        var sum_p: f64 = 0.0;
        for (0..n_cands) |c| {
            const pr = @exp((scores[c] - best_score) * inv_t);
            q_dist.probs[c] = pr;
            sum_p += pr;
        }
        if (sum_p <= 0.0 or !std.math.isFinite(sum_p)) {
            for (0..n_cands) |c| {
                q_dist.probs[c] = if (c == best_idx) 1.0 else 0.0;
            }
            chosen_idx = best_idx;
            top1_prob = 1.0;
        } else {
            const inv_sum = 1.0 / sum_p;
            for (0..n_cands) |c| {
                q_dist.probs[c] *= inv_sum;
            }
            top1_prob = q_dist.probs[best_idx];
            chosen_idx = sampleCandidateDist(&q_dist, rng);
        }
    }

    return .{
        .chosen_tok = q_dist.ids[chosen_idx],
        .chosen_idx = chosen_idx,
        .best_idx = best_idx,
        .best_score = best_score,
        .top1_prob = top1_prob,
        .n_cands = n_cands,
        .scores = scores,
        .q_dist = q_dist,
    };
}

/// Build a 100% lossless 12-node 2-branch `DFlash2` draft tree from pre-merged slot top-16
/// logits and `CandidateSelector` outputs.
///
/// - Builds the primary spine (nodes `1..K` for slots `0..K-1`).
/// - When `enable_branches` is true and `K >= 2`, evaluates up to 2 early branch points
///   (root `0` -> slot `0` runner-up, and spine node `1` -> slot `1` runner-up).
///   A branch is expanded iff:
///     * `T > 0`: best non-primary candidate probability `>= branch_prob_thresh`, with
///       `q_1 = renorm(q_0 \ {primary_tok})` and branch token sampled strictly from `q_1`.
///     * `T <= 0`: runner-up score gap `best_score - runner_score <= 2.0`.
/// - Expands 1 continuation child per branch using `pred_cb[branch_tok] * g[next_slot]`,
///   and if spare nodes remain within `MAX_TREE_NODES = 12` (e.g. only 1 branch fired or `K < 7`),
///   continues extending active branch tails up to depth `K` while keeping `count <= 12`.
pub fn buildDFlash2Tree(
    anchor_tok: u32,
    K: usize,
    merged_topks: []const SlotCandidates,
    sel_hidden_out: []const u16,
    pred_cb: []const u16,
    succ_cb: []const u16,
    temperature: f32,
    enable_branches: bool,
    branch_prob_thresh: f64,
    rng: anytype,
) DraftTree {
    return buildDFlash2TreeWithBudget(
        anchor_tok,
        K,
        merged_topks,
        sel_hidden_out,
        pred_cb,
        succ_cb,
        temperature,
        enable_branches,
        branch_prob_thresh,
        DEFAULT_TREE_NODES,
        2,
        false,
        rng,
    );
}

/// Configurable lossless DFlash2 tree builder (`max_nodes <= 16`, `max_children <= 3`).
/// Supports compact FP8-optimal trees (`8..12` nodes), 16-node 3-branch trees, and optional
/// tree-aware `adaptive_k` confidence early-stop (`slot >= 2` with `top1_prob < 0.18`).
pub fn buildDFlash2TreeWithBudget(
    anchor_tok: u32,
    K: usize,
    merged_topks: []const SlotCandidates,
    sel_hidden_out: []const u16,
    pred_cb: []const u16,
    succ_cb: []const u16,
    temperature: f32,
    enable_branches: bool,
    branch_prob_thresh: f64,
    max_nodes_in: usize,
    max_children_in: usize,
    adaptive_k: bool,
    rng: anytype,
) DraftTree {
    const max_nodes = @min(@max(max_nodes_in, 2), MAX_TREE_NODES);
    const max_children = @min(@max(max_children_in, 2), MAX_CHILDREN);
    tiger.assertAlways(K <= spec.MAX_DRAFT_TOKENS, "buildDFlash2Tree K > MAX_DRAFT_TOKENS");
    tiger.assertAlways(merged_topks.len >= K, "buildDFlash2Tree merged_topks.len < K");
    tiger.assertAlways(sel_hidden_out.len >= K * spec.DFLASH2_SELECTOR_RANK, "buildDFlash2Tree sel_hidden_out too small");

    var tree = DraftTree.initRoot(anchor_tok);
    if (K == 0) {
        tree.validate();
        return tree;
    }

    // For tight budgets (e.g. --spec-tree-nodes 8 with K=7), reserve 2 nodes so an ambiguous root
    // can still expand a 2-node runner-up branch; if no branch fires, the spine extends to full K below.
    const spine_cap: usize = @min(K, max_nodes - 1);
    const reserve_for_branch: usize = if (enable_branches and spine_cap >= 3 and max_nodes <= 1 + spine_cap and max_nodes >= 4) 2 else 0;
    const initial_spine_k: usize = spine_cap - reserve_for_branch;

    // 1. Primary spine: slots 0..initial_spine_k-1 (stopping early under adaptive_k when uncertain)
    var early_evals: [3]SlotEval = undefined;
    var early_eval_cnt: usize = 0;
    var prev_node: u8 = 0;
    var prev_tok: u32 = anchor_tok;
    var spine_len: usize = 0;
    var spine_stopped_early: bool = false;

    for (0..initial_spine_k) |slot| {
        const ev = evalSelectorSlot(
            prev_tok,
            slot,
            &merged_topks[slot],
            sel_hidden_out,
            pred_cb,
            succ_cb,
            temperature,
            rng,
        );
        if (slot < 3) {
            early_evals[slot] = ev;
            early_eval_cnt = slot + 1;
        }
        prev_node = tree.addChild(prev_node, ev.chosen_tok, @intCast(slot), ev.q_dist);
        prev_tok = ev.chosen_tok;
        spine_len = slot + 1;
        if (adaptive_k and slot >= 2 and ev.top1_prob < DEFAULT_TREE_ADAPTIVE_CONF_THRESH) {
            spine_stopped_early = true;
            break;
        }
    }

    const effective_k: usize = if (spine_stopped_early) spine_len else spine_cap;
    const effective_max_nodes: usize = if (spine_stopped_early) @min(max_nodes, tree.count + 4) else max_nodes;

    // 2. Optional branch expansion at early spine parents (node 0 -> slot 0, node 1 -> slot 1, and if max_nodes > 12 node 2 -> slot 2)
    if (enable_branches and spine_len >= 2) {
        const BranchTail = struct {
            node_idx: u8,
            tok: u32,
            next_slot: usize,
        };
        var tails: [4]BranchTail = undefined;
        var num_tails: usize = 0;
        const max_bps: usize = @min(early_eval_cnt, if (effective_max_nodes > DEFAULT_TREE_NODES and spine_len >= 3) @as(usize, 3) else @as(usize, 2));

        for (0..max_bps) |bp| {
            if (tree.count >= effective_max_nodes) break;
            const parent_node: u8 = @intCast(bp);
            const slot: usize = bp;
            const ev = &early_evals[bp];
            if (ev.n_cands < 2) continue;

            // Expand up to (max_children - 1) runner-up siblings at bp==0 (root), or 1 runner-up at bp>=1
            const extra_siblings: usize = if (bp == 0 and max_children >= 3) 2 else 1;
            var q_rem = ev.q_dist;
            var excl_toks: [2]u32 = .{ ev.chosen_tok, 0 };
            var excl_cnt: usize = 1;

            for (0..extra_siblings) |sib_i| {
                if (tree.count >= effective_max_nodes or num_tails >= tails.len) break;
                if (tree.child_count[parent_node] >= max_children) break;

                var branch_tok: u32 = 0;
                var q_branch = spec.CandidateDist{};
                var should_branch = false;

                if (temperature <= 0.0) {
                    var runner_idx: usize = 0;
                    var runner_score: f64 = -std.math.inf(f64);
                    var found = false;
                    for (0..ev.n_cands) |c| {
                        const cid = ev.q_dist.ids[c];
                        var already = false;
                        for (0..excl_cnt) |ei| {
                            if (excl_toks[ei] == cid) {
                                already = true;
                                break;
                            }
                        }
                        if (already) continue;
                        if (!found or ev.scores[c] > runner_score or (ev.scores[c] == runner_score and cid < ev.q_dist.ids[runner_idx])) {
                            runner_score = ev.scores[c];
                            runner_idx = c;
                            found = true;
                        }
                    }
                    if (found and (ev.best_score - runner_score) <= DEFAULT_GREEDY_LOGIT_GAP) {
                        branch_tok = ev.q_dist.ids[runner_idx];
                        q_branch.count = 1;
                        q_branch.ids[0] = branch_tok;
                        q_branch.probs[0] = 1.0;
                        should_branch = true;
                    }
                } else {
                    const last_excl = excl_toks[excl_cnt - 1];
                    const next_q = removeCandidateAndRenorm(&q_rem, last_excl);
                    // Gate by remaining candidate probability in original q_dist (so 3rd child only fires when genuinely likely)
                    var max_other_prob: f64 = 0.0;
                    for (0..ev.n_cands) |c| {
                        const cid = ev.q_dist.ids[c];
                        var already = false;
                        for (0..excl_cnt) |ei| {
                            if (excl_toks[ei] == cid) {
                                already = true;
                                break;
                            }
                        }
                        if (already) continue;
                        if (ev.q_dist.probs[c] > max_other_prob) max_other_prob = ev.q_dist.probs[c];
                    }
                    if (next_q.count > 0 and max_other_prob >= branch_prob_thresh) {
                        q_branch = next_q;
                        const pick = sampleCandidateDist(&q_branch, rng);
                        branch_tok = q_branch.ids[pick];
                        q_rem = next_q;
                        should_branch = true;
                    }
                }

                if (!should_branch) break;
                if (sib_i == 0 and excl_cnt < 2) {
                    excl_toks[excl_cnt] = branch_tok;
                    excl_cnt += 1;
                }

                const b_node = tree.addChild(parent_node, branch_tok, @intCast(slot), q_branch);
                var tail = BranchTail{
                    .node_idx = b_node,
                    .tok = branch_tok,
                    .next_slot = slot + 1,
                };

                // Expand 1 continuation child using pred_cb[branch_tok] * g[slot + 1]
                if (tail.next_slot < effective_k and tree.count < effective_max_nodes) {
                    const cont = evalSelectorSlot(
                        tail.tok,
                        tail.next_slot,
                        &merged_topks[tail.next_slot],
                        sel_hidden_out,
                        pred_cb,
                        succ_cb,
                        temperature,
                        rng,
                    );
                    const c_node = tree.addChild(tail.node_idx, cont.chosen_tok, @intCast(tail.next_slot), cont.q_dist);
                    const stopped_tail = adaptive_k and tail.next_slot >= 2 and cont.top1_prob < DEFAULT_TREE_ADAPTIVE_CONF_THRESH;
                    tail = .{
                        .node_idx = c_node,
                        .tok = cont.chosen_tok,
                        .next_slot = if (stopped_tail) effective_k else tail.next_slot + 1,
                    };
                }

                tails[num_tails] = tail;
                num_tails += 1;
            }
        }

        // If reserved nodes were not consumed by branches (confident step on tight budget), extend primary spine first.
        if (!spine_stopped_early) {
            while (spine_len < spine_cap and tree.count < effective_max_nodes) {
                const slot = spine_len;
                const ev = evalSelectorSlot(
                    prev_tok,
                    slot,
                    &merged_topks[slot],
                    sel_hidden_out,
                    pred_cb,
                    succ_cb,
                    temperature,
                    rng,
                );
                prev_node = tree.addChild(prev_node, ev.chosen_tok, @intCast(slot), ev.q_dist);
                prev_tok = ev.chosen_tok;
                spine_len += 1;
                if (adaptive_k and slot >= 2 and ev.top1_prob < DEFAULT_TREE_ADAPTIVE_CONF_THRESH) {
                    spine_stopped_early = true;
                    break;
                }
            }
        }

        // If spare capacity remains within effective_max_nodes, extend active branch tails round-robin.
        while (tree.count < effective_max_nodes and num_tails > 0) {
            var progressed = false;
            for (0..num_tails) |ti| {
                if (tree.count >= effective_max_nodes) break;
                if (tails[ti].next_slot >= effective_k) continue;
                const cont = evalSelectorSlot(
                    tails[ti].tok,
                    tails[ti].next_slot,
                    &merged_topks[tails[ti].next_slot],
                    sel_hidden_out,
                    pred_cb,
                    succ_cb,
                    temperature,
                    rng,
                );
                const c_node = tree.addChild(tails[ti].node_idx, cont.chosen_tok, @intCast(tails[ti].next_slot), cont.q_dist);
                const stopped_tail = adaptive_k and tails[ti].next_slot >= 2 and cont.top1_prob < DEFAULT_TREE_ADAPTIVE_CONF_THRESH;
                tails[ti] = .{
                    .node_idx = c_node,
                    .tok = cont.chosen_tok,
                    .next_slot = if (stopped_tail) effective_k else tails[ti].next_slot + 1,
                };
                progressed = true;
            }
            if (!progressed) break;
        }
    }

    tree.validate();
    return tree;
}

/// Sequoia / EAGLE-2 Priority-Queue Lossless DFlash2 Tree Builder (`--spec-tree-sequoia`).
/// Expands candidate nodes up to `max_nodes` in descending exact cumulative path probability
/// `P(path)` across all depths `0..K-1` and up to `max_children` (3) without-replacement
/// siblings per parent (`q_0`, `q_1 = renorm(q_0 \ {c0})`, `q_2 = renorm(q_1 \ {c1})`).
/// Supports lossless draft temperature calibration `eff_temp = temperature * draft_temp_scale`.
pub fn buildDFlash2TreeSequoia(
    anchor_tok: u32,
    K: usize,
    merged_topks: []const SlotCandidates,
    sel_hidden_out: []const u16,
    pred_cb: []const u16,
    succ_cb: []const u16,
    temperature: f32,
    draft_temp_scale: f32,
    max_nodes_in: usize,
    max_children_in: usize,
    min_node_prob: f64,
    rng: anytype,
) DraftTree {
    const max_nodes = @min(@max(max_nodes_in, 2), MAX_TREE_NODES);
    const max_children = @min(@max(max_children_in, 2), MAX_CHILDREN);
    tiger.assertAlways(K <= spec.MAX_DRAFT_TOKENS, "buildDFlash2TreeSequoia K > MAX_DRAFT_TOKENS");
    tiger.assertAlways(merged_topks.len >= K, "buildDFlash2TreeSequoia merged_topks.len < K");
    tiger.assertAlways(sel_hidden_out.len >= K * spec.DFLASH2_SELECTOR_RANK, "buildDFlash2TreeSequoia sel_hidden_out too small");

    var tree = DraftTree.initRoot(anchor_tok);
    if (K == 0) {
        tree.validate();
        return tree;
    }

    const eff_temp: f32 = if (temperature > 0.0)
        @max(@as(f32, 1e-4), temperature * (if (draft_temp_scale > 0.0) draft_temp_scale else 1.0))
    else
        0.0;

    // Per-parent sibling generator state so sibling `m+1` is unlocked strictly after sibling `m`
    // is added to `tree`, guaranteeing exact topological order and without-replacement `q_m`.
    const ParentState = struct {
        initialized: bool = false,
        slot: usize = 0,
        parent_path_prob: f64 = 1.0,
        ev: SlotEval = undefined,
        q_rem: spec.CandidateDist = .{},
        excl_toks: [MAX_CHILDREN]u32 = @splat(0),
        excl_cnt: usize = 0,
    };

    const FrontierItem = struct {
        active: bool = false,
        parent: u8 = 0,
        slot: u8 = 0,
        /// Deterministic token for greedy (`temp <= 0`); for `temp > 0`, sampled ONLY after pop
        /// so tree inclusion never introduces selection bias into SpecInfer!
        greedy_tok: u32 = 0,
        path_prob: f64 = 0.0,
        q_dist: spec.CandidateDist = .{},
    };

    var pstates: [MAX_TREE_NODES]ParentState = @splat(.{});
    var frontier: [MAX_TREE_NODES]FrontierItem = @splat(.{});

    const helper = struct {
        fn greedySoftProb(ev: *const SlotEval, idx: usize) f64 {
            var sum_e: f64 = 0.0;
            for (0..ev.n_cands) |c| {
                sum_e += @exp(ev.scores[c] - ev.best_score);
            }
            if (sum_e <= 0.0 or !std.math.isFinite(sum_e)) return if (idx == ev.best_idx) 1.0 else 0.0;
            return @exp(ev.scores[idx] - ev.best_score) / sum_e;
        }

        fn maxOrigProbInDist(orig_q: *const spec.CandidateDist, rem_q: *const spec.CandidateDist) f64 {
            var best: f64 = 0.0;
            for (0..rem_q.count) |i| {
                const p = orig_q.probOf(rem_q.ids[i]);
                if (p > best) best = p;
            }
            return best;
        }

        /// Enqueue the next sibling slot under `parent` using a strictly deterministic priority
        /// (function ONLY of `q_k` and already-committed ancestors/prior siblings).
        /// For stochastic decoding (`temp > 0`), the token is sampled from `q_k` ONLY AFTER this
        /// frontier entry is popped and committed into the tree — guaranteeing 0% selection bias!
        fn pushNextSibling(
            parent: u8,
            ps: *ParentState,
            fr: *[MAX_TREE_NODES]FrontierItem,
            temp: f32,
            max_ch: usize,
        ) void {
            if (!ps.initialized or ps.excl_cnt >= max_ch or ps.excl_cnt >= ps.ev.n_cands) return;
            if (ps.excl_cnt == 0) {
                const p_det: f64 = if (temp <= 0.0)
                    greedySoftProb(&ps.ev, ps.ev.best_idx)
                else
                    ps.ev.top1_prob;
                fr[parent] = .{
                    .active = true,
                    .parent = parent,
                    .slot = @intCast(ps.slot),
                    .greedy_tok = ps.ev.q_dist.ids[ps.ev.best_idx],
                    .path_prob = ps.parent_path_prob * p_det,
                    .q_dist = ps.ev.q_dist,
                };
                return;
            }

            if (temp <= 0.0) {
                var runner_idx: usize = 0;
                var runner_score: f64 = -std.math.inf(f64);
                var found = false;
                for (0..ps.ev.n_cands) |c| {
                    const cid = ps.ev.q_dist.ids[c];
                    var used = false;
                    for (0..ps.excl_cnt) |ei| {
                        if (ps.excl_toks[ei] == cid) {
                            used = true;
                            break;
                        }
                    }
                    if (used) continue;
                    if (!found or ps.ev.scores[c] > runner_score or (ps.ev.scores[c] == runner_score and cid < ps.ev.q_dist.ids[runner_idx])) {
                        runner_score = ps.ev.scores[c];
                        runner_idx = c;
                        found = true;
                    }
                }
                if (!found) return;
                const btok = ps.ev.q_dist.ids[runner_idx];
                var q_b = spec.CandidateDist{ .count = 1 };
                q_b.ids[0] = btok;
                q_b.probs[0] = 1.0;
                fr[parent] = .{
                    .active = true,
                    .parent = parent,
                    .slot = @intCast(ps.slot),
                    .greedy_tok = btok,
                    .path_prob = ps.parent_path_prob * greedySoftProb(&ps.ev, runner_idx),
                    .q_dist = q_b,
                };
            } else {
                const last_tok = ps.excl_toks[ps.excl_cnt - 1];
                const next_q = removeCandidateAndRenorm(&ps.q_rem, last_tok);
                if (next_q.count == 0) return;
                ps.q_rem = next_q;
                const p_det = maxOrigProbInDist(&ps.ev.q_dist, &next_q);
                fr[parent] = .{
                    .active = true,
                    .parent = parent,
                    .slot = @intCast(ps.slot),
                    .greedy_tok = next_q.ids[0],
                    .path_prob = ps.parent_path_prob * p_det,
                    .q_dist = next_q,
                };
            }
        }
    };

    // Seed root (node 0 -> slot 0)
    const root_ev = evalSelectorSlot(anchor_tok, 0, &merged_topks[0], sel_hidden_out, pred_cb, succ_cb, eff_temp, rng);
    pstates[0] = .{
        .initialized = true,
        .slot = 0,
        .parent_path_prob = 1.0,
        .ev = root_ev,
        .q_rem = root_ev.q_dist,
    };
    helper.pushNextSibling(0, &pstates[0], &frontier, eff_temp, max_children);

    while (tree.count < max_nodes) {
        var best_p: ?usize = null;
        var best_prob: f64 = -1.0;
        for (0..tree.count) |pi| {
            if (!frontier[pi].active) continue;
            if (frontier[pi].path_prob > best_prob) {
                best_prob = frontier[pi].path_prob;
                best_p = pi;
            }
        }
        const pi = best_p orelse break;
        if (tree.count >= 2 and best_prob < min_node_prob) break;

        const item = frontier[pi];
        frontier[pi].active = false;

        // Sample token ONLY AFTER committing this node into the tree -> 100% unbiased q_k!
        const tok: u32 = if (eff_temp <= 0.0)
            item.greedy_tok
        else
            item.q_dist.ids[sampleCandidateDist(&item.q_dist, rng)];

        const new_node = tree.addChild(item.parent, tok, item.slot, item.q_dist);
        const ps = &pstates[pi];
        ps.excl_toks[ps.excl_cnt] = tok;
        ps.excl_cnt += 1;

        // Unlock next sibling under the same parent
        if (tree.child_count[pi] < max_children) {
            helper.pushNextSibling(@intCast(pi), ps, &frontier, eff_temp, max_children);
        }

        // Seed continuation slot for the newly added child if within K
        const next_slot: usize = @as(usize, item.slot) + 1;
        if (next_slot < K and tree.count < max_nodes) {
            const child_ev = evalSelectorSlot(tok, next_slot, &merged_topks[next_slot], sel_hidden_out, pred_cb, succ_cb, eff_temp, rng);
            const tok_prob = if (eff_temp <= 0.0) item.path_prob else (ps.parent_path_prob * ps.ev.q_dist.probOf(tok));
            pstates[new_node] = .{
                .initialized = true,
                .slot = next_slot,
                .parent_path_prob = tok_prob,
                .ev = child_ev,
                .q_rem = child_ev.q_dist,
            };
            helper.pushNextSibling(new_node, &pstates[new_node], &frontier, eff_temp, max_children);
        }
    }

    tree.validate();
    return tree;
}

/// Compute `DFlash2` `CandidateSelector` distribution `q_dist` for `(prev_tok, slot)` WITHOUT sampling.
/// Used by `buildDFlash2TreeAdaptive` so inclusion decisions depend strictly on `q_dist` (never on sampled `tok`),
/// preserving 100.000% exact SpecInfer lossless marginal distributions!
fn evalSelectorDist(
    prev_tok: u32,
    slot: usize,
    cands: *const SlotCandidates,
    sel_hidden_out: []const u16,
    pred_cb: []const u16,
    succ_cb: []const u16,
    temperature: f32,
) spec.CandidateDist {
    const rank = spec.DFLASH2_SELECTOR_RANK;
    const n_cands = @min(cands.count, spec.DFLASH2_SELECTOR_TOP_K);
    tiger.assertAlways(n_cands > 0, "evalSelectorDist requires >= 1 candidate");

    const p_off = @as(usize, prev_tok) * rank;
    const g_off = slot * rank;
    tiger.assertAlways(p_off + rank <= pred_cb.len, "pred_cb index out of bounds");
    tiger.assertAlways(g_off + rank <= sel_hidden_out.len, "sel_hidden_out index out of bounds");

    var q_vec: [rank]f32 = undefined;
    for (0..rank) |r_i| {
        q_vec[r_i] = bf16ToF32(pred_cb[p_off + r_i]) * bf16ToF32(sel_hidden_out[g_off + r_i]);
    }

    var scores: [spec.DFLASH2_SELECTOR_TOP_K]f64 = @splat(-std.math.inf(f64));
    var q_dist = spec.CandidateDist{ .count = n_cands };
    var best_idx: usize = 0;
    var best_score: f64 = -std.math.inf(f64);

    for (0..n_cands) |c| {
        const cid = cands.entries[c].token_id;
        const s_off = @as(usize, cid) * rank;
        tiger.assertAlways(s_off + rank <= succ_cb.len, "succ_cb index out of bounds");
        var dot_val: f32 = 0.0;
        for (0..rank) |r_i| {
            dot_val += q_vec[r_i] * bf16ToF32(succ_cb[s_off + r_i]);
        }
        const sc = @as(f64, cands.entries[c].logit) + @as(f64, dot_val);
        scores[c] = sc;
        q_dist.ids[c] = cid;
        if (sc > best_score or (sc == best_score and cid < q_dist.ids[best_idx])) {
            best_score = sc;
            best_idx = c;
        }
    }

    if (temperature <= 0.0) {
        for (0..n_cands) |c| q_dist.probs[c] = if (c == best_idx) 1.0 else 0.0;
    } else {
        const inv_t: f64 = 1.0 / @as(f64, temperature);
        var sum_p: f64 = 0.0;
        for (0..n_cands) |c| {
            const pr = @exp((scores[c] - best_score) * inv_t);
            q_dist.probs[c] = pr;
            sum_p += pr;
        }
        if (sum_p <= 0.0 or !std.math.isFinite(sum_p)) {
            for (0..n_cands) |c| q_dist.probs[c] = if (c == best_idx) 1.0 else 0.0;
        } else {
            const inv_sum = 1.0 / sum_p;
            for (0..n_cands) |c| q_dist.probs[c] *= inv_sum;
        }
    }
    return q_dist;
}

/// Expected conditional acceptance probability `sum_v q_dist(v) * q_orig(v)` BEFORE sampling from `q_dist`.
/// Pure deterministic function of `(q_dist, q_orig)` -> zero post-selection bias!
fn expectedSiblingAccept(q_dist: *const spec.CandidateDist, q_orig: *const spec.CandidateDist) f64 {
    var acc: f64 = 0.0;
    for (0..q_dist.count) |i| {
        acc += q_dist.probs[i] * q_orig.probOf(q_dist.ids[i]);
    }
    return acc;
}

/// Phase 14 Lever P14-L3 (FP8-g32 cost-calibrated): MoE-Aware Entropy-Adaptive Lossless DFlash2 Tree Builder.
/// Always retains full K=7 spine (`MIN_ADAPTIVE_NODES = 8`), and adaptively gates extra sibling branches
/// in `[8..max_nodes]` strictly BEFORE sampling (`E_acc = sum_v q_dist(v) * q_orig(v)` -> 0% selection bias).
pub fn buildDFlash2TreeAdaptive(
    anchor_tok: u32,
    K: usize,
    merged_topks: []const SlotCandidates,
    sel_hidden_out: []const u16,
    pred_cb: []const u16,
    succ_cb: []const u16,
    temperature: f32,
    enable_branches: bool,
    max_nodes_in: usize,
    max_children_in: usize,
    rng: anytype,
) DraftTree {
    const max_nodes = @min(@max(max_nodes_in, 2), MAX_TREE_NODES);
    const max_children = @min(@max(max_children_in, 2), MAX_CHILDREN);
    tiger.assertAlways(K <= spec.MAX_DRAFT_TOKENS, "buildDFlash2TreeAdaptive K > MAX_DRAFT_TOKENS");
    tiger.assertAlways(merged_topks.len >= K, "buildDFlash2TreeAdaptive merged_topks.len < K");
    tiger.assertAlways(sel_hidden_out.len >= K * spec.DFLASH2_SELECTOR_RANK, "buildDFlash2TreeAdaptive sel_hidden_out too small");

    if (K == 0) {
        var t0 = DraftTree.initRoot(anchor_tok);
        t0.validate();
        return t0;
    }

    // Move 37 R2: Dominance-Guaranteed Multi-Branch Greedy Tree (T <= 0.0)!
    // Always commits the FULL greedy primary spine (K=7, nodes 0..7 = 8 nodes) FIRST so accepted
    // tokens >= linear K=7 on EVERY single cycle. Uses spare slots [8..max_nodes-1] ONLY for
    // high-probability runner-up branches at early spine slots (0..2) where softmax runner_prob >= 0.20,
    // staying lean at N=8 on confident code/math and expanding to N=9..12 ONLY on ambiguous tokens!
    if (temperature <= 0.0) {
        var tree = DraftTree.initRoot(anchor_tok);
        const spine_cap: usize = @min(K, max_nodes - 1);

        const BranchCand = struct {
            parent_node: u8 = 0,
            slot: usize = 0,
            runner_tok: u32 = 0,
            exp_gain: f64 = 0.0,
        };
        var bcands: [4]BranchCand = @splat(.{});
        var n_bcands: usize = 0;

        var prev_node: u8 = 0;
        var prev_tok: u32 = anchor_tok;
        var spine_reach: f64 = 1.0;

        for (0..spine_cap) |slot| {
            const ev = evalSelectorSlot(
                prev_tok,
                slot,
                &merged_topks[slot],
                sel_hidden_out,
                pred_cb,
                succ_cb,
                0.0,
                rng,
            );
            var sum_e: f64 = 0.0;
            for (0..ev.n_cands) |c| sum_e += @exp(ev.scores[c] - ev.best_score);
            const p_top1: f64 = if (sum_e > 0.0 and std.math.isFinite(sum_e)) (1.0 / sum_e) else 1.0;

            if (enable_branches and slot <= 2 and ev.n_cands >= 2 and n_bcands < bcands.len) {
                var r_idx: usize = if (ev.best_idx == 0) 1 else 0;
                var r_score: f64 = -std.math.inf(f64);
                for (0..ev.n_cands) |c| {
                    if (c == ev.best_idx) continue;
                    if (ev.scores[c] > r_score or (ev.scores[c] == r_score and ev.q_dist.ids[c] < ev.q_dist.ids[r_idx])) {
                        r_score = ev.scores[c];
                        r_idx = c;
                    }
                }
                const p_run: f64 = if (sum_e > 0.0 and std.math.isFinite(sum_e)) (@exp(r_score - ev.best_score) / sum_e) else 0.0;
                const gain = spine_reach * p_run;
                if (p_run >= 0.20 and gain >= 0.16) {
                    bcands[n_bcands] = .{
                        .parent_node = prev_node,
                        .slot = slot,
                        .runner_tok = ev.q_dist.ids[r_idx],
                        .exp_gain = gain,
                    };
                    n_bcands += 1;
                }
            }

            var q_det = spec.CandidateDist{ .count = 1 };
            q_det.ids[0] = ev.chosen_tok;
            q_det.probs[0] = 1.0;
            prev_node = tree.addChild(prev_node, ev.chosen_tok, @intCast(slot), q_det);
            prev_tok = ev.chosen_tok;
            spine_reach *= p_top1;
        }

        // Sort eligible branches by descending expected gain and attach up to max_nodes (<= 12)
        var used: [4]bool = @splat(false);
        while (tree.count < max_nodes) {
            var best_bi: ?usize = null;
            var best_g: f64 = -1.0;
            for (0..n_bcands) |bi| {
                if (used[bi]) continue;
                if (bcands[bi].exp_gain > best_g) {
                    best_g = bcands[bi].exp_gain;
                    best_bi = bi;
                }
            }
            const bi = best_bi orelse break;
            used[bi] = true;
            const bc = bcands[bi];
            if (tree.child_count[bc.parent_node] >= max_children) continue;

            var q_b = spec.CandidateDist{ .count = 1 };
            q_b.ids[0] = bc.runner_tok;
            q_b.probs[0] = 1.0;
            const b_node = tree.addChild(bc.parent_node, bc.runner_tok, @intCast(bc.slot), q_b);

            // Attach 1 greedy continuation under runner-up if confident & budget permits
            if (tree.count < max_nodes and bc.slot + 1 < K) {
                const cont = evalSelectorSlot(
                    bc.runner_tok,
                    bc.slot + 1,
                    &merged_topks[bc.slot + 1],
                    sel_hidden_out,
                    pred_cb,
                    succ_cb,
                    0.0,
                    rng,
                );
                var c_sum: f64 = 0.0;
                for (0..cont.n_cands) |c| c_sum += @exp(cont.scores[c] - cont.best_score);
                const c_p1: f64 = if (c_sum > 0.0 and std.math.isFinite(c_sum)) (1.0 / c_sum) else 1.0;
                if (c_p1 >= 0.55 and bc.exp_gain * c_p1 >= 0.14) {
                    var q_c = spec.CandidateDist{ .count = 1 };
                    q_c.ids[0] = cont.chosen_tok;
                    q_c.probs[0] = 1.0;
                    _ = tree.addChild(b_node, cont.chosen_tok, @intCast(bc.slot + 1), q_c);
                }
            }
        }

        tree.validate();
        return tree;
    }

    const FrontierSlot = struct {
        active: bool = false,
        parent_node: u8 = 0,
        slot: usize = 0,
        sib_idx: usize = 0,
        q_dist: spec.CandidateDist = .{},
        q_orig: spec.CandidateDist = .{},
        exp_reach: f64 = 0.0,
    };

    const GAMMA: f64 = 0.92;
    const T_BASE_MS: f64 = 88.0; // FP8-g32 fixed draft (~11 ms) + dense/attn/base MoE overhead (~77 ms)
    const T_PER_NODE_MS: f64 = 10.5; // FP8-g32 marginal MoE unique-expert cost per verified tree node
    const MIN_ADAPTIVE_NODES: usize = 8; // Always keep full K=7 (N=8) spine; adaptively gate branches in [8..max_nodes]!

    var tree = DraftTree.initRoot(anchor_tok);
    var reach: [MAX_TREE_NODES]f64 = @splat(0.0);
    reach[0] = 1.0;
    var cum_tok: f64 = 1.0;

    var frontier: [MAX_TREE_NODES * 2]FrontierSlot = @splat(.{});
    var num_front: usize = 0;

    const q0_root = evalSelectorDist(anchor_tok, 0, &merged_topks[0], sel_hidden_out, pred_cb, succ_cb, temperature);
    frontier[num_front] = .{
        .active = true,
        .parent_node = 0,
        .slot = 0,
        .sib_idx = 0,
        .q_dist = q0_root,
        .q_orig = q0_root,
        .exp_reach = GAMMA * expectedSiblingAccept(&q0_root, &q0_root),
    };
    num_front += 1;

    while (tree.count < max_nodes) {
        var best_fi: ?usize = null;
        var best_r: f64 = -1.0;
        for (0..num_front) |fi| {
            if (!frontier[fi].active) continue;
            if (frontier[fi].exp_reach > best_r) {
                best_r = frontier[fi].exp_reach;
                best_fi = fi;
            }
        }
        const fi = best_fi orelse break;
        const cand = frontier[fi];

        if (tree.count >= MIN_ADAPTIVE_NODES) {
            const cur_t = T_BASE_MS + T_PER_NODE_MS * @as(f64, @floatFromInt(tree.count));
            const cur_tps = cum_tok / cur_t;
            const marginal_tps = cand.exp_reach / T_PER_NODE_MS;
            if (marginal_tps < cur_tps * 0.95) break;
        }

        frontier[fi].active = false;
        const pick = sampleCandidateDist(&cand.q_dist, rng);
        const tok = cand.q_dist.ids[pick];
        const new_idx = tree.addChild(cand.parent_node, tok, @intCast(cand.slot), cand.q_dist);
        const exact_node_reach = reach[cand.parent_node] * GAMMA * cand.q_orig.probOf(tok);
        reach[new_idx] = exact_node_reach;
        cum_tok += cand.exp_reach;

        const parent_sib_cap: usize = if (cand.parent_node == 0) max_children else 2;
        const allow_more_sibs = enable_branches and (tree.depth[cand.parent_node] <= 2) and (cand.sib_idx + 1 < parent_sib_cap);
        if (allow_more_sibs and num_front < frontier.len) {
            const next_q = removeCandidateAndRenorm(&cand.q_dist, tok);
            if (next_q.count > 0) {
                const sib_exp_acc = expectedSiblingAccept(&next_q, &cand.q_orig);
                const sib_exp_reach = reach[cand.parent_node] * GAMMA * sib_exp_acc;
                if (sib_exp_reach >= 0.02) {
                    frontier[num_front] = .{
                        .active = true,
                        .parent_node = cand.parent_node,
                        .slot = cand.slot,
                        .sib_idx = cand.sib_idx + 1,
                        .q_dist = next_q,
                        .q_orig = cand.q_orig,
                        .exp_reach = sib_exp_reach,
                    };
                    num_front += 1;
                }
            }
        }

        if (cand.slot + 1 < K and num_front < frontier.len) {
            const next_slot = cand.slot + 1;
            const cq = evalSelectorDist(tok, next_slot, &merged_topks[next_slot], sel_hidden_out, pred_cb, succ_cb, temperature);
            const child_exp_reach = exact_node_reach * GAMMA * expectedSiblingAccept(&cq, &cq);
            frontier[num_front] = .{
                .active = true,
                .parent_node = new_idx,
                .slot = next_slot,
                .sib_idx = 0,
                .q_dist = cq,
                .q_orig = cq,
                .exp_reach = child_exp_reach,
            };
            num_front += 1;
        }
    }

    tree.validate();
    return tree;
}

/// 100% lossless verification of a `DraftTree` against target top-K logits at nodes `0..tree.count`.
///
/// - Greedy (`temperature <= 0.0`): exact target argmax match along tree paths.
/// - Stochastic (`temperature > 0.0`): exact multi-round SpecInfer / Leviathan-Chen
///   rejection sampling with iterative residual updates `p_res <- norm(max(0, p_res - q_c))`.
pub fn verifyTree(
    tree: *const DraftTree,
    local_topks: []const kernels_mod.LocalTopKOutput,
    peer_topks: []const kernels_mod.LocalTopKOutput,
    temperature: f32,
    top_p: f32,
    top_k: u32,
    rng: anytype,
) TreeVerifyResult {
    tree.validate();
    tiger.assertAlways(
        local_topks.len >= tree.count and peer_topks.len >= tree.count,
        "verifyTree needs tree.count target topk slots",
    );

    var res = TreeVerifyResult{};
    var cur: usize = 0;

    // 1. Greedy fast path: 100% bitwise identical to non-speculative target argmax!
    if (temperature <= 0.0) {
        while (true) {
            const p = spec.buildTargetDistribution(&local_topks[cur], &peer_topks[cur], 0.0, 1.0, 0);
            const t_tok = p.ids[0];

            var matched: ?u8 = null;
            const nc: usize = tree.child_count[cur];
            for (0..nc) |ci| {
                const c = tree.children[cur][ci];
                if (tree.tokens[c] == t_tok) {
                    matched = c;
                    break;
                }
            }

            if (matched) |c| {
                tiger.assertAlways(res.accepted_count < spec.MAX_DRAFT_TOKENS, "verifyTree accepted_count overflow");
                res.accepted_nodes[res.accepted_count] = c;
                res.accepted_tokens[res.accepted_count] = t_tok;
                res.accepted_count += 1;
                res.last_node = c;
                cur = c;
            } else {
                res.bonus_token = t_tok;
                return res;
            }
        }
    }

    // 2. Stochastic exact multi-round SpecInfer / Leviathan-Chen tree verification:
    while (tree.child_count[cur] > 0) {
        var p_res = spec.buildTargetDistribution(&local_topks[cur], &peer_topks[cur], temperature, top_p, top_k);
        var accepted_child: ?u8 = null;

        const nc: usize = tree.child_count[cur];
        for (0..nc) |ci| {
            const c_u8 = tree.children[cur][ci];
            const c: usize = c_u8;
            const tok_c = tree.tokens[c];
            const q_c = &tree.q_dists[c];

            const p_c = p_res.probOf(tok_c);
            const q_tok = if (q_c.count == 0) 1.0 else q_c.probOf(tok_c);
            const accept_prob: f64 = if (q_tok <= 0.0) 0.0 else @min(1.0, p_c / q_tok);

            const u = rng.nextF64();
            if (u < accept_prob) {
                accepted_child = c_u8;
                break;
            }

            // Rejected: update residual p_res <- norm(max(0, p_res - q_c))
            var next_probs: [128]f64 = undefined;
            var res_sum: f64 = 0.0;
            for (0..p_res.count) |i| {
                const q_v = if (q_c.count == 0)
                    (if (p_res.ids[i] == tok_c) @as(f64, 1.0) else @as(f64, 0.0))
                else
                    q_c.probOf(p_res.ids[i]);
                const diff = @max(0.0, p_res.probs[i] - q_v);
                next_probs[i] = diff;
                res_sum += diff;
            }
            if (res_sum > 1e-12 and std.math.isFinite(res_sum)) {
                const inv_sum = 1.0 / res_sum;
                for (0..p_res.count) |i| {
                    p_res.probs[i] = next_probs[i] * inv_sum;
                }
            }
            // Guard: if res_sum <= 1e-12 (degenerate p_res == q_c), preserve p_res safely.
        }

        if (accepted_child) |c_u8| {
            tiger.assertAlways(res.accepted_count < spec.MAX_DRAFT_TOKENS, "verifyTree accepted_count overflow");
            res.accepted_nodes[res.accepted_count] = c_u8;
            res.accepted_tokens[res.accepted_count] = tree.tokens[c_u8];
            res.accepted_count += 1;
            res.last_node = c_u8;
            cur = c_u8;
        } else {
            res.bonus_token = sampleTargetDist(&p_res, rng);
            return res;
        }
    }

    // Reached a leaf node -> sample bonus token from exact target distribution at `cur`.
    const p_leaf = spec.buildTargetDistribution(&local_topks[cur], &peer_topks[cur], temperature, top_p, top_k);
    res.bonus_token = sampleTargetDist(&p_leaf, rng);
    return res;
}

// ============================================================================
// Comprehensive CPU Unit Tests
// ============================================================================

const SplitMix64 = struct {
    state: u64,

    pub fn init(seed: u64) SplitMix64 {
        return .{ .state = seed };
    }

    pub fn nextU64(self: *SplitMix64) u64 {
        self.state +%= 0x9E3779B97F4A7C15;
        var z = self.state;
        z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
        z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
        return z ^ (z >> 31);
    }

    pub fn nextF64(self: *SplitMix64) f64 {
        // Uniform in [0, 1) with full 53-bit mantissa precision
        return @as(f64, @floatFromInt(self.nextU64() >> 11)) * (1.0 / 9007199254740992.0);
    }
};

fn f32ToBf16(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    return @truncate((bits +% 0x7FFF +% ((bits >> 16) & 1)) >> 16);
}

fn makeLocalTopK(ids: []const u32, logits: []const f32) kernels_mod.LocalTopKOutput {
    var out = kernels_mod.LocalTopKOutput{
        .max_logit = if (logits.len > 0) logits[0] else 0.0,
        .sum_exp = 1.0,
        .count = @intCast(ids.len),
        ._pad = 0,
        .entries = @splat(.{ .logit = -1e9, .token_id = 0xFFFF_FFFF }),
    };
    for (0..ids.len) |i| {
        out.entries[i] = .{ .logit = logits[i], .token_id = ids[i] };
        if (logits[i] > out.max_logit) out.max_logit = logits[i];
    }
    return out;
}

fn emptyLocalTopK() kernels_mod.LocalTopKOutput {
    return .{
        .max_logit = -1e9,
        .sum_exp = 0.0,
        .count = 0,
        ._pad = 0,
        .entries = @splat(.{ .logit = -1e9, .token_id = 0xFFFF_FFFF }),
    };
}

fn makeSlotCands(ids: []const u32, logits: []const f32) SlotCandidates {
    var sc = SlotCandidates{ .count = ids.len };
    for (0..ids.len) |i| {
        sc.entries[i] = .{ .logit = logits[i], .token_id = ids[i] };
    }
    return sc;
}

test "spec_tree: ancestor mask & tree topology invariants across K and temperatures" {
    const V: usize = 32;
    const rank = spec.DFLASH2_SELECTOR_RANK;
    const alloc = std.testing.allocator;

    const sel_hidden = try alloc.alloc(u16, spec.MAX_DRAFT_TOKENS * rank);
    defer alloc.free(sel_hidden);
    const pred_cb = try alloc.alloc(u16, V * rank);
    defer alloc.free(pred_cb);
    const succ_cb = try alloc.alloc(u16, V * rank);
    defer alloc.free(succ_cb);

    @memset(sel_hidden, f32ToBf16(0.25));
    @memset(pred_cb, f32ToBf16(0.0));
    @memset(succ_cb, f32ToBf16(0.0));
    // Give small distinct selector embeddings so pred_cb * g * succ_cb is non-trivial
    for (0..V) |tok| {
        pred_cb[tok * rank + (tok % rank)] = f32ToBf16(1.0);
        succ_cb[tok * rank + ((tok + 1) % rank)] = f32ToBf16(1.0);
    }

    var slots: [spec.MAX_DRAFT_TOKENS]SlotCandidates = undefined;
    for (0..spec.MAX_DRAFT_TOKENS) |s| {
        const base: u32 = @intCast(2 + s * 3);
        // Close top-2 logits so both branch points trigger at T=0 and T=0.6
        slots[s] = makeSlotCands(
            &[_]u32{ base, base + 1, base + 2 },
            &[_]f32{ 5.0, 4.4, 1.0 },
        );
    }

    var rng = SplitMix64.init(0xC0FFEE_2026);

    for ([_]usize{ 0, 1, 2, 4, 7 }) |K| {
        for ([_]bool{ false, true }) |en_br| {
            for ([_]f32{ 0.0, 0.6 }) |temp| {
                const tree = buildDFlash2Tree(
                    1,
                    K,
                    slots[0..K],
                    sel_hidden[0 .. K * rank],
                    pred_cb,
                    succ_cb,
                    temp,
                    en_br,
                    DEFAULT_BRANCH_PROB_THRESH,
                    &rng,
                );
                tree.validate();

                try std.testing.expect(tree.count >= 1 + K);
                try std.testing.expect(tree.count <= MAX_TREE_NODES);
                try std.testing.expectEqual(@as(u32, 1), tree.tokens[0]);
                try std.testing.expectEqual(@as(i8, -1), tree.parent[0]);
                try std.testing.expectEqual(@as(u8, 0), tree.depth[0]);
                try std.testing.expectEqual(@as(u16, 1), tree.ancestor_masks[0]);

                // Verify exact ancestor mask recursion, depth bounds, and distinct sibling tokens
                for (1..tree.count) |i| {
                    const p: usize = @intCast(tree.parent[i]);
                    const expected_mask: u16 = tree.ancestor_masks[p] | (@as(u16, 1) << @as(u4, @intCast(i)));
                    try std.testing.expectEqual(expected_mask, tree.ancestor_masks[i]);
                    try std.testing.expect(tree.depth[i] >= 1 and tree.depth[i] <= 7);
                    try std.testing.expectEqual(@as(u32, tree.depth[i]), tree.pos_deltas[i]);

                    // Popcount of ancestor_mask must equal depth + 1 (path from root to i inclusive)
                    try std.testing.expectEqual(@as(u5, @intCast(tree.depth[i] + 1)), @popCount(tree.ancestor_masks[i]));

                    // q_dist must sum to 1.0
                    var q_sum: f64 = 0.0;
                    for (0..tree.q_dists[i].count) |ci| q_sum += tree.q_dists[i].probs[ci];
                    try std.testing.expectApproxEqAbs(@as(f64, 1.0), q_sum, 1e-9);
                }

                // Every branching parent must have distinct sibling tokens
                for (0..tree.count) |u| {
                    if (tree.child_count[u] == 2) {
                        const c0 = tree.children[u][0];
                        const c1 = tree.children[u][1];
                        try std.testing.expect(tree.tokens[c0] != tree.tokens[c1]);
                        if (temp > 0.0) {
                            // Without-replacement invariant: q_1(tok(c0)) == 0.0
                            try std.testing.expectEqual(@as(f64, 0.0), tree.q_dists[c1].probOf(tree.tokens[c0]));
                        }
                    }
                }

                // Specifically at K=7 with enable_branches=true, both early branch points fire -> exact 12 nodes!
                if (K == 7 and en_br) {
                    try std.testing.expectEqual(@as(usize, DEFAULT_TREE_NODES), tree.count);
                    try std.testing.expectEqual(@as(u8, 2), tree.child_count[0]);
                    try std.testing.expectEqual(@as(u8, 2), tree.child_count[1]);
                }
            }
        }
    }
}

test "spec_tree: greedy exactness (primary spine, runner-up branch recovery, early rejection)" {
    const V: usize = 32;
    const rank = spec.DFLASH2_SELECTOR_RANK;
    const alloc = std.testing.allocator;

    const sel_hidden = try alloc.alloc(u16, spec.MAX_DRAFT_TOKENS * rank);
    defer alloc.free(sel_hidden);
    const pred_cb = try alloc.alloc(u16, V * rank);
    defer alloc.free(pred_cb);
    const succ_cb = try alloc.alloc(u16, V * rank);
    defer alloc.free(succ_cb);

    // Encode transition preference in CandidateSelector:
    //   After token 10 (primary slot 0), slot 1 prefers 11;
    //   After token 20 (runner-up slot 0), slot 1 prefers 21!
    //   After token 21, slot 2 prefers 22; after 22, slot 3 prefers 23!
    @memset(sel_hidden, f32ToBf16(1.0));
    @memset(pred_cb, f32ToBf16(0.0));
    @memset(succ_cb, f32ToBf16(0.0));
    // Channel 0: 10 -> 11 (+3.0); Channel 1: 20 -> 21 (+3.0); Channel 2: 21 -> 22 (+3.0); Channel 3: 22 -> 23 (+3.0)
    pred_cb[10 * rank + 0] = f32ToBf16(1.5);
    succ_cb[11 * rank + 0] = f32ToBf16(2.0);
    pred_cb[20 * rank + 1] = f32ToBf16(1.5);
    succ_cb[21 * rank + 1] = f32ToBf16(2.0);
    pred_cb[21 * rank + 2] = f32ToBf16(1.5);
    succ_cb[22 * rank + 2] = f32ToBf16(2.0);
    pred_cb[22 * rank + 3] = f32ToBf16(1.5);
    succ_cb[23 * rank + 3] = f32ToBf16(2.0);

    var slots: [spec.MAX_DRAFT_TOKENS]SlotCandidates = undefined;
    // Slot 0: close race between 10 (5.0) and runner-up 20 (4.5, gap 0.5 <= 2.0)
    slots[0] = makeSlotCands(&[_]u32{ 10, 20 }, &[_]f32{ 5.0, 4.5 });
    // Slot 1: 11 and 21 tie in base logit, but selector boosts 11 after 10 (8.0 vs 5.0 -> gap 3.0 > 2.0, so node 1 won't branch!)
    //         and boosts 21 after 20 (8.0 vs 5.0 -> picks 21 as continuation of branch 20!)
    slots[1] = makeSlotCands(&[_]u32{ 11, 21 }, &[_]f32{ 5.0, 5.0 });
    slots[2] = makeSlotCands(&[_]u32{ 12, 22 }, &[_]f32{ 5.0, 4.0 }); // 21 -> 22 gets +3.0 => 7.0 > 5.0!
    slots[3] = makeSlotCands(&[_]u32{ 13, 23 }, &[_]f32{ 5.0, 4.0 }); // 22 -> 23 gets +3.0 => 7.0 > 5.0!
    slots[4] = makeSlotCands(&[_]u32{14}, &[_]f32{5.0});
    slots[5] = makeSlotCands(&[_]u32{15}, &[_]f32{5.0});
    slots[6] = makeSlotCands(&[_]u32{16}, &[_]f32{5.0});

    var rng = SplitMix64.init(42);
    const linear_tree = buildDFlash2Tree(1, 7, &slots, sel_hidden, pred_cb, succ_cb, 0.0, false, DEFAULT_BRANCH_PROB_THRESH, &rng);
    const branch_tree = buildDFlash2Tree(1, 7, &slots, sel_hidden, pred_cb, succ_cb, 0.0, true, DEFAULT_BRANCH_PROB_THRESH, &rng);

    try std.testing.expectEqual(@as(usize, 8), linear_tree.count);
    try std.testing.expectEqual(@as(usize, DEFAULT_TREE_NODES), branch_tree.count);
    // Primary spine is 10 -> 11 -> 12 -> 13 -> 14 -> 15 -> 16
    try std.testing.expectEqual(@as(u32, 10), branch_tree.tokens[1]);
    try std.testing.expectEqual(@as(u32, 11), branch_tree.tokens[2]);
    // Branch from root 0 is 20 -> 21 -> 22 -> 23 (nodes 8, 9, 10, 11)
    try std.testing.expectEqual(@as(u32, 20), branch_tree.tokens[8]);
    try std.testing.expectEqual(@as(u32, 21), branch_tree.tokens[9]);
    try std.testing.expectEqual(@as(u32, 22), branch_tree.tokens[10]);
    try std.testing.expectEqual(@as(u32, 23), branch_tree.tokens[11]);

    var locals: [MAX_TREE_NODES]kernels_mod.LocalTopKOutput = @splat(emptyLocalTopK());
    var peers: [MAX_TREE_NODES]kernels_mod.LocalTopKOutput = @splat(emptyLocalTopK());

    // Case A: Full primary spine match (accepts all 7 tokens + bonus 31)
    const spine_expected = [_]u32{ 10, 11, 12, 13, 14, 15, 16, 31 };
    for (0..8) |i| {
        locals[i] = makeLocalTopK(&[_]u32{spine_expected[i]}, &[_]f32{10.0});
    }
    const r_spine = verifyTree(&branch_tree, locals[0..branch_tree.count], peers[0..branch_tree.count], 0.0, 1.0, 0, &rng);
    try std.testing.expectEqual(@as(usize, 7), r_spine.accepted_count);
    try std.testing.expectEqual(@as(u8, 7), r_spine.last_node);
    try std.testing.expectEqual(@as(u32, 31), r_spine.bonus_token);
    try std.testing.expectEqualSlices(u32, &[_]u32{ 10, 11, 12, 13, 14, 15, 16 }, r_spine.accepted_tokens[0..7]);
    try std.testing.expectEqualSlices(u8, &[_]u8{ 1, 2, 3, 4, 5, 6, 7 }, r_spine.accepted_nodes[0..7]);

    // Case B: Runner-up branch recovery!
    // Target disagrees with primary slot 0 (10) and chooses runner-up 20 -> 21 -> 22 -> 23 -> bonus 30!
    // Linear chain gets 0 accepted drafts (1 token); branch tree recovers 4 accepted drafts + bonus = 5 tokens!
    locals[0] = makeLocalTopK(&[_]u32{20}, &[_]f32{10.0});
    locals[8] = makeLocalTopK(&[_]u32{21}, &[_]f32{10.0});
    locals[9] = makeLocalTopK(&[_]u32{22}, &[_]f32{10.0});
    locals[10] = makeLocalTopK(&[_]u32{23}, &[_]f32{10.0});
    locals[11] = makeLocalTopK(&[_]u32{30}, &[_]f32{10.0});

    const r_linear = verifyTree(&linear_tree, locals[0..linear_tree.count], peers[0..linear_tree.count], 0.0, 1.0, 0, &rng);
    try std.testing.expectEqual(@as(usize, 0), r_linear.accepted_count);
    try std.testing.expectEqual(@as(u8, 0), r_linear.last_node);
    try std.testing.expectEqual(@as(u32, 20), r_linear.bonus_token);

    const r_branch = verifyTree(&branch_tree, locals[0..branch_tree.count], peers[0..branch_tree.count], 0.0, 1.0, 0, &rng);
    try std.testing.expectEqual(@as(usize, 4), r_branch.accepted_count);
    try std.testing.expectEqual(@as(u8, 11), r_branch.last_node);
    try std.testing.expectEqual(@as(u32, 30), r_branch.bonus_token);
    try std.testing.expectEqualSlices(u32, &[_]u32{ 20, 21, 22, 23 }, r_branch.accepted_tokens[0..4]);
    try std.testing.expectEqualSlices(u8, &[_]u8{ 8, 9, 10, 11 }, r_branch.accepted_nodes[0..4]);

    // Case C: Early rejection when target chooses an un-drafted token 29 at root 0
    locals[0] = makeLocalTopK(&[_]u32{29}, &[_]f32{10.0});
    const r_rej = verifyTree(&branch_tree, locals[0..branch_tree.count], peers[0..branch_tree.count], 0.0, 1.0, 0, &rng);
    try std.testing.expectEqual(@as(usize, 0), r_rej.accepted_count);
    try std.testing.expectEqual(@as(u8, 0), r_rej.last_node);
    try std.testing.expectEqual(@as(u32, 29), r_rej.bonus_token);
}

test "spec_tree: Monte Carlo lossless statistical proof (N = 200,000 trials, skewed & uniform)" {
    const N_TRIALS: usize = 200_000;
    const V: usize = 5;
    const tok_ids = [V]u32{ 100, 101, 102, 103, 104 };

    const Case = struct {
        name: []const u8,
        target_logits: [V]f32,
        draft_probs: [V]f64,
        temperature: f32,
    };
    const cases = [_]Case{
        .{
            .name = "skewed_mismatched",
            // Exact target distribution at T=1.0 is skewed; draft q_0 is deliberately mismatched!
            .target_logits = .{ 2.2, 1.6, 0.9, 0.2, -0.5 },
            .draft_probs = .{ 0.12, 0.42, 0.28, 0.12, 0.06 },
            .temperature = 1.0,
        },
        .{
            .name = "uniform_vs_peaked_draft",
            // Exact target distribution is uniform [0.2, 0.2, 0.2, 0.2, 0.2]; draft is sharply skewed!
            .target_logits = .{ 0.0, 0.0, 0.0, 0.0, 0.0 },
            .draft_probs = .{ 0.52, 0.24, 0.14, 0.07, 0.03 },
            .temperature = 0.6,
        },
    };

    var rng = SplitMix64.init(0x5EED_CAFE_BABE_0007);

    for (cases) |tc| {
        const local_root = makeLocalTopK(&tok_ids, &tc.target_logits);
        const peer_empty = emptyLocalTopK();
        const exact_p = spec.buildTargetDistribution(&local_root, &peer_empty, tc.temperature, 1.0, 0);

        var q0 = spec.CandidateDist{ .count = V };
        for (0..V) |i| {
            q0.ids[i] = tok_ids[i];
            q0.probs[i] = tc.draft_probs[i];
        }

        // Fixed dummy leaf slots (never affect 1st emitted token, only bonus if accepted)
        const locals = [3]kernels_mod.LocalTopKOutput{ local_root, local_root, local_root };
        const peers = [3]kernels_mod.LocalTopKOutput{ peer_empty, peer_empty, peer_empty };

        var counts_tree: [V]u64 = @splat(0);
        var accepted_tree: u64 = 0;
        var accepted_linear: u64 = 0;

        for (0..N_TRIALS) |_| {
            // Draw c0 ~ q0, and sibling c1 ~ q1 = renorm(q0 \ {c0})
            const pick0 = sampleCandidateDist(&q0, &rng);
            const tok0 = q0.ids[pick0];
            const q1 = removeCandidateAndRenorm(&q0, tok0);
            const pick1 = sampleCandidateDist(&q1, &rng);
            const tok1 = q1.ids[pick1];

            var tree = DraftTree.initRoot(1);
            _ = tree.addChild(0, tok0, 0, q0);
            _ = tree.addChild(0, tok1, 0, q1);

            const r = verifyTree(&tree, &locals, &peers, tc.temperature, 1.0, 0, &rng);
            const first_emitted = if (r.accepted_count > 0) r.accepted_tokens[0] else r.bonus_token;
            if (r.accepted_count > 0) accepted_tree += 1;

            // Track linear (1-child) acceptance for comparison
            var lin = DraftTree.initRoot(1);
            _ = lin.addChild(0, tok0, 0, q0);
            const r_lin = verifyTree(&lin, locals[0..2], peers[0..2], tc.temperature, 1.0, 0, &rng);
            if (r_lin.accepted_count > 0) accepted_linear += 1;

            var matched_v = false;
            for (0..V) |vi| {
                if (first_emitted == tok_ids[vi]) {
                    counts_tree[vi] += 1;
                    matched_v = true;
                    break;
                }
            }
            try std.testing.expect(matched_v);
        }

        // Check BOTH max-abs error and L1 error < 0.005!
        var max_abs_err: f64 = 0.0;
        var l1_err: f64 = 0.0;
        for (0..V) |vi| {
            const emp = @as(f64, @floatFromInt(counts_tree[vi])) / @as(f64, @floatFromInt(N_TRIALS));
            const exact = exact_p.probOf(tok_ids[vi]);
            const diff = @abs(emp - exact);
            if (diff > max_abs_err) max_abs_err = diff;
            l1_err += diff;
        }
        try std.testing.expect(max_abs_err < 0.005);
        try std.testing.expect(l1_err < 0.005);

        // 2-child tree must strictly outperform 1-child linear chain on mismatched distributions!
        try std.testing.expect(accepted_tree > accepted_linear);
    }
}

test "spec_tree: end-to-end buildDFlash2Tree + verifyTree 2-branch greedy node-1 recovery & stochastic MC (N=200,000)" {
    const V: usize = 16;
    const rank = spec.DFLASH2_SELECTOR_RANK;
    const alloc = std.testing.allocator;

    const sel_hidden = try alloc.alloc(u16, spec.MAX_DRAFT_TOKENS * rank);
    defer alloc.free(sel_hidden);
    const pred_cb = try alloc.alloc(u16, V * rank);
    defer alloc.free(pred_cb);
    const succ_cb = try alloc.alloc(u16, V * rank);
    defer alloc.free(succ_cb);

    @memset(sel_hidden, f32ToBf16(1.0));
    @memset(pred_cb, f32ToBf16(0.0));
    @memset(succ_cb, f32ToBf16(0.0));
    // Selector preference: after 2 -> boost 5 (+1.2); after 4 -> boost 7 (+2.5)
    pred_cb[2 * rank + 0] = f32ToBf16(1.2);
    succ_cb[5 * rank + 0] = f32ToBf16(1.0);
    pred_cb[4 * rank + 1] = f32ToBf16(2.5);
    succ_cb[7 * rank + 1] = f32ToBf16(1.0);

    // 1. Verify mergeSlotTopK TP=2 merge and node-1 branch recovery in greedy mode
    const local_s0 = makeLocalTopK(&[_]u32{ 2, 3 }, &[_]f32{ 5.0, 4.5 });
    const peer_s0 = makeLocalTopK(&[_]u32{ 8, 9 }, &[_]f32{ 3.0, 1.0 });
    const merged0 = mergeSlotTopK(&local_s0, &peer_s0);
    try std.testing.expectEqual(@as(usize, 4), merged0.count);
    try std.testing.expectEqual(@as(u32, 2), merged0.entries[0].token_id);
    try std.testing.expectEqual(@as(u32, 3), merged0.entries[1].token_id);

    const slots_greedy = [_]SlotCandidates{
        merged0,
        // After node 1 (tok 2): tok 5 gets 5.0+1.2=6.2, tok 4 gets 5.2 (gap 1.0 <= 2.0 -> branches at node 1!)
        makeSlotCands(&[_]u32{ 5, 4, 6 }, &[_]f32{ 5.0, 5.2, 1.0 }),
        // After branch tok 4: tok 7 gets 4.0+2.5=6.5 > tok 6 (5.0)!
        makeSlotCands(&[_]u32{ 6, 7 }, &[_]f32{ 5.0, 4.0 }),
        makeSlotCands(&[_]u32{10}, &[_]f32{5.0}),
        makeSlotCands(&[_]u32{11}, &[_]f32{5.0}),
        makeSlotCands(&[_]u32{12}, &[_]f32{5.0}),
        makeSlotCands(&[_]u32{13}, &[_]f32{5.0}),
    };
    var rng = SplitMix64.init(0xA1B2_C3D4_E5F6_7890);
    const t_greedy = buildDFlash2Tree(1, 7, &slots_greedy, sel_hidden, pred_cb, succ_cb, 0.0, true, DEFAULT_BRANCH_PROB_THRESH, &rng);
    try std.testing.expectEqual(@as(usize, DEFAULT_TREE_NODES), t_greedy.count);
    try std.testing.expectEqual(@as(u8, 2), t_greedy.child_count[0]);
    try std.testing.expectEqual(@as(u8, 2), t_greedy.child_count[1]);
    const b1_node = t_greedy.children[1][1]; // runner-up child of spine node 1
    const b1_cont = t_greedy.children[b1_node][0];
    try std.testing.expectEqual(@as(u32, 4), t_greedy.node(b1_node).token);
    try std.testing.expectEqual(@as(u32, 7), t_greedy.node(b1_cont).token);

    var locals_g: [MAX_TREE_NODES]kernels_mod.LocalTopKOutput = @splat(emptyLocalTopK());
    var peers_g: [MAX_TREE_NODES]kernels_mod.LocalTopKOutput = @splat(emptyLocalTopK());
    // Target matches node 1 (tok 2), then branches to node 1's runner-up (tok 4) -> cont (tok 7) -> bonus 14!
    locals_g[0] = makeLocalTopK(&[_]u32{2}, &[_]f32{10.0});
    locals_g[1] = makeLocalTopK(&[_]u32{4}, &[_]f32{10.0});
    locals_g[b1_node] = makeLocalTopK(&[_]u32{7}, &[_]f32{10.0});
    locals_g[b1_cont] = makeLocalTopK(&[_]u32{14}, &[_]f32{10.0});
    const rg = verifyTree(&t_greedy, &locals_g, &peers_g, 0.0, 1.0, 0, &rng);
    try std.testing.expectEqual(@as(usize, 3), rg.accepted_count);
    try std.testing.expectEqual(b1_cont, rg.last_node);
    try std.testing.expectEqual(@as(u32, 14), rg.bonus_token);
    try std.testing.expectEqualSlices(u32, &[_]u32{ 2, 4, 7 }, rg.accepted_tokens[0..3]);

    // 2. End-to-end buildDFlash2Tree + verifyTree stochastic lossless Monte Carlo (N = 200,000, T = 0.6)
    const N_TRIALS: usize = 200_000;
    const M_TOK: usize = 5;
    const vocab = [M_TOK]u32{ 2, 3, 4, 5, 6 };
    // Draft logits deliberately mismatched from target logits
    const draft_slots = [_]SlotCandidates{
        makeSlotCands(&vocab, &[_]f32{ 1.8, 1.4, 1.0, 0.5, 0.1 }),
        makeSlotCands(&vocab, &[_]f32{ 0.3, 1.7, 1.2, 0.8, 0.2 }),
        makeSlotCands(&vocab, &[_]f32{ 1.0, 0.9, 0.8, 0.7, 0.6 }),
    };
    const target_s0 = makeLocalTopK(&vocab, &[_]f32{ 1.1, 1.9, 0.7, 0.4, 0.0 });
    const target_s1 = makeLocalTopK(&vocab, &[_]f32{ 1.5, 0.6, 1.3, 0.2, -0.3 });
    const peer_empty = emptyLocalTopK();
    const exact_p0 = spec.buildTargetDistribution(&target_s0, &peer_empty, 0.6, 1.0, 0);
    const exact_p1 = spec.buildTargetDistribution(&target_s1, &peer_empty, 0.6, 1.0, 0);

    var counts_0: [M_TOK]u64 = @splat(0);
    var counts_1: [M_TOK]u64 = @splat(0);
    var total_1: u64 = 0;

    var locals_mc: [MAX_TREE_NODES]kernels_mod.LocalTopKOutput = @splat(target_s1);
    locals_mc[0] = target_s0;
    const peers_mc: [MAX_TREE_NODES]kernels_mod.LocalTopKOutput = @splat(peer_empty);

    for (0..N_TRIALS) |_| {
        const tr = buildDFlash2Tree(
            1,
            3,
            &draft_slots,
            sel_hidden[0 .. 3 * rank],
            pred_cb,
            succ_cb,
            0.6,
            true,
            DEFAULT_BRANCH_PROB_THRESH,
            &rng,
        );
        const r = verifyTree(&tr, locals_mc[0..tr.count], peers_mc[0..tr.count], 0.6, 1.0, 0, &rng);
        const tok0 = if (r.accepted_count > 0) r.accepted_tokens[0] else r.bonus_token;
        for (0..M_TOK) |vi| {
            if (tok0 == vocab[vi]) counts_0[vi] += 1;
        }
        // Whenever tok0 was accepted, the 2nd emitted token must follow exact_p1!
        if (r.accepted_count >= 1) {
            const tok1 = if (r.accepted_count >= 2) r.accepted_tokens[1] else r.bonus_token;
            for (0..M_TOK) |vi| {
                if (tok1 == vocab[vi]) counts_1[vi] += 1;
            }
            total_1 += 1;
        }
    }

    var l1_0: f64 = 0.0;
    var max_0: f64 = 0.0;
    for (0..M_TOK) |vi| {
        const diff = @abs(@as(f64, @floatFromInt(counts_0[vi])) / @as(f64, @floatFromInt(N_TRIALS)) - exact_p0.probOf(vocab[vi]));
        l1_0 += diff;
        if (diff > max_0) max_0 = diff;
    }
    try std.testing.expect(max_0 < 0.005);
    try std.testing.expect(l1_0 < 0.005);

    try std.testing.expect(total_1 > 100_000);
    var l1_1: f64 = 0.0;
    var max_1: f64 = 0.0;
    for (0..M_TOK) |vi| {
        const diff = @abs(@as(f64, @floatFromInt(counts_1[vi])) / @as(f64, @floatFromInt(total_1)) - exact_p1.probOf(vocab[vi]));
        l1_1 += diff;
        if (diff > max_1) max_1 = diff;
    }
    try std.testing.expect(max_1 < 0.005);
    try std.testing.expect(l1_1 < 0.005);
}

test "P10-L7a spec_tree: 16-node 3-branch tree topology & 200k-trial lossless Monte Carlo proof" {
    const N_TRIALS: usize = 200_000;
    const V: usize = 6;
    const rank = spec.DFLASH2_SELECTOR_RANK;
    const alloc = std.testing.allocator;

    const sel_hidden = try alloc.alloc(u16, spec.MAX_DRAFT_TOKENS * rank);
    defer alloc.free(sel_hidden);
    const pred_cb = try alloc.alloc(u16, 32 * rank);
    defer alloc.free(pred_cb);
    const succ_cb = try alloc.alloc(u16, 32 * rank);
    defer alloc.free(succ_cb);
    @memset(sel_hidden, f32ToBf16(0.1));
    @memset(pred_cb, f32ToBf16(0.0));
    @memset(succ_cb, f32ToBf16(0.0));

    const vocab = [V]u32{ 2, 3, 4, 5, 6, 7 };
    var slots_16: [spec.MAX_DRAFT_TOKENS]SlotCandidates = undefined;
    for (0..spec.MAX_DRAFT_TOKENS) |s| {
        slots_16[s] = makeSlotCands(&vocab, &[_]f32{ 2.0, 1.8, 1.6, 0.9, 0.4, 0.1 });
    }
    var rng = SplitMix64.init(0x16_3B_2026);
    const t16 = buildDFlash2TreeWithBudget(1, 7, &slots_16, sel_hidden, pred_cb, succ_cb, 0.6, true, DEFAULT_BRANCH_PROB_THRESH, MAX_TREE_NODES, MAX_CHILDREN, false, &rng);
    t16.validate();
    try std.testing.expectEqual(@as(usize, MAX_TREE_NODES), t16.count);
    try std.testing.expectEqual(@as(u8, 3), t16.child_count[0]);

    // 3-child without-replacement SpecInfer lossless Monte Carlo proof
    const target_s0 = makeLocalTopK(&vocab, &[_]f32{ 1.2, 2.0, 1.5, 0.8, 0.3, -0.2 });
    const peer_empty = emptyLocalTopK();
    const exact_p0 = spec.buildTargetDistribution(&target_s0, &peer_empty, 0.8, 1.0, 0);

    var counts: [V]u64 = @splat(0);
    const locals_mc: [MAX_TREE_NODES]kernels_mod.LocalTopKOutput = @splat(target_s0);
    const peers_mc: [MAX_TREE_NODES]kernels_mod.LocalTopKOutput = @splat(peer_empty);
    for (0..N_TRIALS) |_| {
        const tr = buildDFlash2TreeWithBudget(1, 3, slots_16[0..3], sel_hidden[0 .. 3 * rank], pred_cb, succ_cb, 0.8, true, DEFAULT_BRANCH_PROB_THRESH, MAX_TREE_NODES, MAX_CHILDREN, false, &rng);
        const r = verifyTree(&tr, locals_mc[0..tr.count], peers_mc[0..tr.count], 0.8, 1.0, 0, &rng);
        const tok0 = if (r.accepted_count > 0) r.accepted_tokens[0] else r.bonus_token;
        for (0..V) |vi| {
            if (tok0 == vocab[vi]) counts[vi] += 1;
        }
    }
    var l1: f64 = 0.0;
    for (0..V) |vi| {
        l1 += @abs(@as(f64, @floatFromInt(counts[vi])) / @as(f64, @floatFromInt(N_TRIALS)) - exact_p0.probOf(vocab[vi]));
    }
    try std.testing.expect(l1 < 0.005);
}

test "spec_tree: parameterized N=8/10 budgets and lossless tree-aware adaptive_k early-stop" {
    const rank = spec.DFLASH2_SELECTOR_RANK;
    const alloc = std.testing.allocator;

    const sel_hidden = try alloc.alloc(u16, spec.MAX_DRAFT_TOKENS * rank);
    defer alloc.free(sel_hidden);
    const pred_cb = try alloc.alloc(u16, 32 * rank);
    defer alloc.free(pred_cb);
    const succ_cb = try alloc.alloc(u16, 32 * rank);
    defer alloc.free(succ_cb);
    @memset(sel_hidden, f32ToBf16(0.0));
    @memset(pred_cb, f32ToBf16(0.0));
    @memset(succ_cb, f32ToBf16(0.0));

    // 1. N=8 ambiguous root branches (5 spine + 2 branch = 8 nodes) vs confident root (7 spine = 8 nodes)
    var amb_slots: [spec.MAX_DRAFT_TOKENS]SlotCandidates = undefined;
    var conf_slots: [spec.MAX_DRAFT_TOKENS]SlotCandidates = undefined;
    for (0..spec.MAX_DRAFT_TOKENS) |s| {
        const b: u32 = @intCast(2 + s * 2);
        amb_slots[s] = makeSlotCands(&[_]u32{ b, b + 1 }, &[_]f32{ 5.0, 4.6 });
        conf_slots[s] = makeSlotCands(&[_]u32{ b, b + 1 }, &[_]f32{ 9.0, 1.0 });
    }
    var rng = SplitMix64.init(0x8_10_ADAF);

    const t8_amb = buildDFlash2TreeWithBudget(1, 7, &amb_slots, sel_hidden, pred_cb, succ_cb, 0.6, true, DEFAULT_BRANCH_PROB_THRESH, 8, 2, false, &rng);
    t8_amb.validate();
    try std.testing.expectEqual(@as(usize, 8), t8_amb.count);
    try std.testing.expectEqual(@as(u8, 2), t8_amb.child_count[0]);

    const t8_conf = buildDFlash2TreeWithBudget(1, 7, &conf_slots, sel_hidden, pred_cb, succ_cb, 0.6, true, DEFAULT_BRANCH_PROB_THRESH, 8, 2, false, &rng);
    t8_conf.validate();
    try std.testing.expectEqual(@as(usize, 8), t8_conf.count);
    try std.testing.expectEqual(@as(u8, 1), t8_conf.child_count[0]);

    const t10 = buildDFlash2TreeWithBudget(1, 7, &amb_slots, sel_hidden, pred_cb, succ_cb, 0.6, true, DEFAULT_BRANCH_PROB_THRESH, 10, 2, false, &rng);
    t10.validate();
    try std.testing.expectEqual(@as(usize, 10), t10.count);
    try std.testing.expectEqual(@as(u8, 2), t10.child_count[0]);

    // 2. Tree-aware adaptive_k halts spine past slot 2 when top-1 probability < 0.18 (flat 8-way logits -> 1/8 = 0.125 < 0.18)
    const flat_ids = [_]u32{ 2, 3, 4, 5, 6, 7, 8, 9 };
    const flat_logits = [_]f32{ 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 };
    var uncert_slots = conf_slots;
    uncert_slots[2] = makeSlotCands(&flat_ids, &flat_logits);

    const t_no_ak = buildDFlash2TreeWithBudget(1, 7, &uncert_slots, sel_hidden, pred_cb, succ_cb, 0.6, true, DEFAULT_BRANCH_PROB_THRESH, 12, 2, false, &rng);
    const t_ak = buildDFlash2TreeWithBudget(1, 7, &uncert_slots, sel_hidden, pred_cb, succ_cb, 0.6, true, DEFAULT_BRANCH_PROB_THRESH, 12, 2, true, &rng);
    t_ak.validate();
    try std.testing.expectEqual(@as(usize, 8), t_no_ak.count);
    // Confident slots 0 & 1 don't branch, slot 2 triggers adaptive_k early stop -> root + 3 spine nodes = 4 nodes!
    try std.testing.expectEqual(@as(usize, 4), t_ak.count);

    // Also verify greedy T=0.0 adaptive_k early stop triggers on flat slot 2
    const t_ak_g = buildDFlash2TreeWithBudget(1, 7, &uncert_slots, sel_hidden, pred_cb, succ_cb, 0.0, true, DEFAULT_BRANCH_PROB_THRESH, 12, 2, true, &rng);
    t_ak_g.validate();
    try std.testing.expectEqual(@as(usize, 4), t_ak_g.count);

    // 3. Lossless Monte Carlo verification (N=100,000) with adaptive_k=true and N=8 branching
    const N_TRIALS: usize = 100_000;
    const vocab = [_]u32{ 2, 3, 4, 5, 6, 7 };
    var mc_slots: [spec.MAX_DRAFT_TOKENS]SlotCandidates = undefined;
    mc_slots[0] = makeSlotCands(&vocab, &[_]f32{ 1.6, 1.3, 0.9, 0.5, 0.2, 0.0 });
    mc_slots[1] = makeSlotCands(&vocab, &[_]f32{ 1.5, 1.2, 0.8, 0.4, 0.1, -0.1 });
    for (2..spec.MAX_DRAFT_TOKENS) |s| {
        mc_slots[s] = makeSlotCands(&flat_ids, &flat_logits);
    }
    const target_s0 = makeLocalTopK(&vocab, &[_]f32{ 1.1, 1.8, 1.4, 0.7, 0.2, -0.3 });
    const peer_empty = emptyLocalTopK();
    const exact_p0 = spec.buildTargetDistribution(&target_s0, &peer_empty, 0.6, 1.0, 0);

    var counts: [vocab.len]u64 = @splat(0);
    const locals_mc: [MAX_TREE_NODES]kernels_mod.LocalTopKOutput = @splat(target_s0);
    const peers_mc: [MAX_TREE_NODES]kernels_mod.LocalTopKOutput = @splat(peer_empty);
    for (0..N_TRIALS) |_| {
        const tr = buildDFlash2TreeWithBudget(1, 7, &mc_slots, sel_hidden, pred_cb, succ_cb, 0.6, true, DEFAULT_BRANCH_PROB_THRESH, 8, 2, true, &rng);
        const r = verifyTree(&tr, locals_mc[0..tr.count], peers_mc[0..tr.count], 0.6, 1.0, 0, &rng);
        const tok0 = if (r.accepted_count > 0) r.accepted_tokens[0] else r.bonus_token;
        for (0..vocab.len) |vi| {
            if (tok0 == vocab[vi]) counts[vi] += 1;
        }
    }
    var l1: f64 = 0.0;
    for (0..vocab.len) |vi| {
        l1 += @abs(@as(f64, @floatFromInt(counts[vi])) / @as(f64, @floatFromInt(N_TRIALS)) - exact_p0.probOf(vocab[vi]));
    }
    try std.testing.expect(l1 < 0.006);
}

test "Move 2C spec_tree: Sequoia priority-queue tree adapts to entropy & passes 200k lossless MC with draft_temp_scale" {
    const rank = spec.DFLASH2_SELECTOR_RANK;
    const alloc = std.testing.allocator;

    const sel_hidden = try alloc.alloc(u16, spec.MAX_DRAFT_TOKENS * rank);
    defer alloc.free(sel_hidden);
    const pred_cb = try alloc.alloc(u16, 32 * rank);
    defer alloc.free(pred_cb);
    const succ_cb = try alloc.alloc(u16, 32 * rank);
    defer alloc.free(succ_cb);
    @memset(sel_hidden, f32ToBf16(0.0));
    @memset(pred_cb, f32ToBf16(0.0));
    @memset(succ_cb, f32ToBf16(0.0));

    var rng = SplitMix64.init(0x5EC0_1A20_26);

    // 1. Confident step -> builds full depth-7 spine (depth reaches 7!)
    var conf_slots: [spec.MAX_DRAFT_TOKENS]SlotCandidates = undefined;
    for (0..spec.MAX_DRAFT_TOKENS) |s| {
        const b: u32 = @intCast(2 + s * 2);
        conf_slots[s] = makeSlotCands(&[_]u32{ b, b + 1 }, &[_]f32{ 8.0, 1.0 });
    }
    const t_conf = buildDFlash2TreeSequoia(1, 7, &conf_slots, sel_hidden, pred_cb, succ_cb, 0.6, 1.0, 12, 3, 0.0, &rng);
    t_conf.validate();
    try std.testing.expectEqual(@as(usize, 12), t_conf.count);
    var max_d_conf: u8 = 0;
    for (0..t_conf.count) |i| max_d_conf = @max(max_d_conf, t_conf.depth[i]);
    try std.testing.expectEqual(@as(u8, 7), max_d_conf);

    // 2. High-entropy step -> allocates wide 3-way shallow bush (root gets 3 children, max_depth < 7!)
    const vocab = [_]u32{ 2, 3, 4, 5, 6, 7 };
    var ent_slots: [spec.MAX_DRAFT_TOKENS]SlotCandidates = undefined;
    for (0..spec.MAX_DRAFT_TOKENS) |s| {
        ent_slots[s] = makeSlotCands(&vocab, &[_]f32{ 1.5, 1.45, 1.4, 1.0, 0.5, 0.1 });
    }
    const t_ent = buildDFlash2TreeSequoia(1, 7, &ent_slots, sel_hidden, pred_cb, succ_cb, 0.6, 1.0, 12, 3, 0.0, &rng);
    t_ent.validate();
    try std.testing.expectEqual(@as(usize, 12), t_ent.count);
    try std.testing.expectEqual(@as(u8, 3), t_ent.child_count[0]);
    var max_d_ent: u8 = 0;
    for (0..t_ent.count) |i| max_d_ent = @max(max_d_ent, t_ent.depth[i]);
    try std.testing.expect(max_d_ent <= 4);

    // 3. 250,000-trial lossless SpecInfer Monte Carlo proof for BOTH gamma=0.75 (sharper draft) & gamma=1.25 (flatter draft)
    const N_TRIALS: usize = 250_000;
    const target_s0 = makeLocalTopK(&vocab, &[_]f32{ 1.1, 1.9, 1.4, 0.7, 0.2, -0.3 });
    const peer_empty = emptyLocalTopK();
    const exact_p0 = spec.buildTargetDistribution(&target_s0, &peer_empty, 0.6, 1.0, 0);
    const locals_mc: [MAX_TREE_NODES]kernels_mod.LocalTopKOutput = @splat(target_s0);
    const peers_mc: [MAX_TREE_NODES]kernels_mod.LocalTopKOutput = @splat(peer_empty);

    for ([_]f32{ 0.75, 1.25 }) |gamma| {
        var counts: [vocab.len]u64 = @splat(0);
        for (0..N_TRIALS) |_| {
            const tr = buildDFlash2TreeSequoia(1, 4, ent_slots[0..4], sel_hidden[0 .. 4 * rank], pred_cb, succ_cb, 0.6, gamma, 12, 3, 0.0, &rng);
            const r = verifyTree(&tr, locals_mc[0..tr.count], peers_mc[0..tr.count], 0.6, 1.0, 0, &rng);
            const tok0 = if (r.accepted_count > 0) r.accepted_tokens[0] else r.bonus_token;
            for (0..vocab.len) |vi| {
                if (tok0 == vocab[vi]) counts[vi] += 1;
            }
        }
        var l1: f64 = 0.0;
        var max_diff: f64 = 0.0;
        for (0..vocab.len) |vi| {
            const emp = @as(f64, @floatFromInt(counts[vi])) / @as(f64, @floatFromInt(N_TRIALS));
            const diff = @abs(emp - exact_p0.probOf(vocab[vi]));
            l1 += diff;
            if (diff > max_diff) max_diff = diff;
        }
        try std.testing.expect(max_diff < 0.004);
        try std.testing.expect(l1 < 0.006);
    }
}

test "Track 1.3 spec_tree: 250k-trial 12-node tree SpecInfer Monte Carlo 0 distribution error with pruned --draft-vocab-top remap (inside & outside top-K)" {
    const alloc = std.testing.allocator;
    const N_TRIALS: usize = 250_000;
    const FULL_V: usize = 202_048;
    const K_TOT: usize = 65536;
    const K_LOCAL: usize = K_TOT / 2; // 32768
    const rank = spec.DFLASH2_SELECTOR_RANK;
    const TEMP: f32 = 0.7;

    const all_ids = try alloc.alloc(u32, K_TOT);
    defer alloc.free(all_ids);
    spec.fillPrunedDraftVocabIds(K_TOT, all_ids);
    const lmap = all_ids[0..K_LOCAL];
    const pmap = all_ids[K_LOCAL .. 2 * K_LOCAL];

    const sel_hidden = try alloc.alloc(u16, spec.MAX_DRAFT_TOKENS * rank);
    defer alloc.free(sel_hidden);
    const pred_cb = try alloc.alloc(u16, FULL_V * rank);
    defer alloc.free(pred_cb);
    const succ_cb = try alloc.alloc(u16, FULL_V * rank);
    defer alloc.free(succ_cb);

    @memset(sel_hidden, f32ToBf16(0.25));
    @memset(pred_cb, f32ToBf16(0.0));
    @memset(succ_cb, f32ToBf16(0.0));

    // Active target support spans 6 tokens across full 202,048 vocab:
    //   Inside top-65536:
    //     - 101    (Rank 0 local idx 101)
    //     - 48000  (Rank 1 redistributed BPE, local idx 48000 - 32768 = 15232)
    //     - 200008 (<|eot|> special token, Rank 1 local idx 32768 - 20 + 3 = 32751)
    //     - 201472 (last active special token, Rank 1 local idx 32767)
    //   Outside top-65536 (q(v) == 0 on EVERY tree node & sibling branch!):
    //     - 85000  (Rank 0 rare BPE > 65516, high target probability!)
    //     - 160000 (Rank 1 rare BPE > 101024, non-trivial target probability!)
    const active_vocab = [6]u32{ 101, 48000, 200008, 201472, 85000, 160000 };
    try std.testing.expectEqual(@as(u32, 200008), pmap[32751]);
    try std.testing.expectEqual(@as(u32, 201472), pmap[32767]);

    // Give non-trivial CandidateSelector bilinear transitions for kept tokens + anchor=1
    pred_cb[1 * rank + 0] = f32ToBf16(0.8);
    succ_cb[101 * rank + 0] = f32ToBf16(0.6);
    succ_cb[48000 * rank + 0] = f32ToBf16(0.9);
    pred_cb[101 * rank + 1] = f32ToBf16(0.7);
    succ_cb[200008 * rank + 1] = f32ToBf16(0.8);
    pred_cb[48000 * rank + 2] = f32ToBf16(0.7);
    succ_cb[201472 * rank + 2] = f32ToBf16(0.8);

    const makeAccurateTk = struct {
        fn build(ids: []const u32, logits: []const f32) kernels_mod.LocalTopKOutput {
            var out = makeLocalTopK(ids, logits);
            var se: f64 = 0.0;
            for (logits) |lg| se += @exp(@as(f64, lg - out.max_logit));
            out.sum_exp = @floatCast(se);
            return out;
        }
    }.build;

    // Pruned draft shard-local top-K BEFORE remap (triggers 2-branch tree at root & depth 1!)
    var raw_d_r0: [3]kernels_mod.LocalTopKOutput = @splat(makeAccurateTk(&[_]u32{101}, &[_]f32{1.85}));
    var raw_d_r1: [3]kernels_mod.LocalTopKOutput = .{
        makeAccurateTk(&[_]u32{ 48000 - K_LOCAL, 32751, 32767 }, &[_]f32{ 1.75, 1.35, 0.7 }),
        makeAccurateTk(&[_]u32{ 32751, 48000 - K_LOCAL, 32767 }, &[_]f32{ 1.80, 1.50, 0.9 }),
        makeAccurateTk(&[_]u32{ 32767, 32751, 48000 - K_LOCAL }, &[_]f32{ 1.70, 1.40, 1.1 }),
    };
    spec.remapLocalTopKSlice(&raw_d_r0, lmap);
    spec.remapLocalTopKSlice(&raw_d_r1, pmap);

    var draft_slots: [3]SlotCandidates = undefined;
    for (0..3) |s| {
        draft_slots[s] = mergeSlotTopK(&raw_d_r0[s], &raw_d_r1[s]);
    }

    // Full-vocab TP=2 target top-K for root (step 0) and children (step 1+):
    const tgt0_r0 = makeAccurateTk(&[_]u32{ 85000, 101 }, &[_]f32{ 2.05, 1.55 });
    const tgt0_r1 = makeAccurateTk(&[_]u32{ 48000, 200008, 160000, 201472 }, &[_]f32{ 1.75, 1.25, 1.05, 0.45 });
    const tgt1_r0 = makeAccurateTk(&[_]u32{ 101, 85000 }, &[_]f32{ 1.65, 1.45 });
    const tgt1_r1 = makeAccurateTk(&[_]u32{ 200008, 160000, 48000, 201472 }, &[_]f32{ 1.95, 1.35, 0.95, 0.55 });

    const exact_p0 = spec.buildTargetDistribution(&tgt0_r0, &tgt0_r1, TEMP, 1.0, 0);
    const exact_p1 = spec.buildTargetDistribution(&tgt1_r0, &tgt1_r1, TEMP, 1.0, 0);

    var locals_mc: [MAX_TREE_NODES]kernels_mod.LocalTopKOutput = @splat(tgt1_r0);
    locals_mc[0] = tgt0_r0;
    var peers_mc: [MAX_TREE_NODES]kernels_mod.LocalTopKOutput = @splat(tgt1_r1);
    peers_mc[0] = tgt0_r1;

    var rng = SplitMix64.init(0x71AC_13_65536);

    // Greedy check (T=0.0): target root argmax is 85000 (OUTSIDE top-65536!) -> 0 accepted, bonus == 85000!
    {
        const g_tr = buildDFlash2TreeWithBudget(1, 3, &draft_slots, sel_hidden[0 .. 3 * rank], pred_cb, succ_cb, 0.0, true, DEFAULT_BRANCH_PROB_THRESH, DEFAULT_TREE_NODES, 2, false, &rng);
        g_tr.validate();
        const gr = verifyTree(&g_tr, locals_mc[0..g_tr.count], peers_mc[0..g_tr.count], 0.0, 1.0, 0, &rng);
        try std.testing.expectEqual(@as(usize, 0), gr.accepted_count);
        try std.testing.expectEqual(@as(u32, 85000), gr.bonus_token);
    }

    var counts_0: [active_vocab.len]u64 = @splat(0);
    var counts_1: [active_vocab.len]u64 = @splat(0);
    var total_1: u64 = 0;

    for (0..N_TRIALS) |_| {
        const tr = buildDFlash2TreeWithBudget(
            1,
            3,
            &draft_slots,
            sel_hidden[0 .. 3 * rank],
            pred_cb,
            succ_cb,
            TEMP,
            true,
            DEFAULT_BRANCH_PROB_THRESH,
            DEFAULT_TREE_NODES,
            2,
            false,
            &rng,
        );
        const r = verifyTree(&tr, locals_mc[0..tr.count], peers_mc[0..tr.count], TEMP, 1.0, 0, &rng);
        const tok0 = if (r.accepted_count > 0) r.accepted_tokens[0] else r.bonus_token;
        for (active_vocab, 0..) |vid, vi| {
            if (tok0 == vid) counts_0[vi] += 1;
        }
        if (r.accepted_count >= 1) {
            const tok1 = if (r.accepted_count >= 2) r.accepted_tokens[1] else r.bonus_token;
            for (active_vocab, 0..) |vid, vi| {
                if (tok1 == vid) counts_1[vi] += 1;
            }
            total_1 += 1;
        }
    }

    var l1_0: f64 = 0.0;
    var max_0: f64 = 0.0;
    for (active_vocab, 0..) |vid, vi| {
        const emp = @as(f64, @floatFromInt(counts_0[vi])) / @as(f64, @floatFromInt(N_TRIALS));
        const diff = @abs(emp - exact_p0.probOf(vid));
        l1_0 += diff;
        if (diff > max_0) max_0 = diff;
    }
    try std.testing.expect(max_0 < 0.004);
    try std.testing.expect(l1_0 < 0.006);

    try std.testing.expect(total_1 > 90_000);
    var l1_1: f64 = 0.0;
    var max_1: f64 = 0.0;
    for (active_vocab, 0..) |vid, vi| {
        const emp = @as(f64, @floatFromInt(counts_1[vi])) / @as(f64, @floatFromInt(total_1));
        const diff = @abs(emp - exact_p1.probOf(vid));
        l1_1 += diff;
        if (diff > max_1) max_1 = diff;
    }
    try std.testing.expect(max_1 < 0.005);
    try std.testing.expect(l1_1 < 0.007);
}

test "P14-L3: buildDFlash2TreeAdaptive stays lean on confident spine, expands ambiguous branches, and preserves exact SpecInfer" {
    const alloc = std.testing.allocator;
    const rank = spec.DFLASH2_SELECTOR_RANK;
    const V = 6;
    const N_TRIALS: usize = 200_000;

    const sel_hidden = try alloc.alloc(u16, spec.MAX_DRAFT_TOKENS * rank);
    defer alloc.free(sel_hidden);
    const pred_cb = try alloc.alloc(u16, 16 * rank);
    defer alloc.free(pred_cb);
    const succ_cb = try alloc.alloc(u16, 16 * rank);
    defer alloc.free(succ_cb);
    @memset(sel_hidden, f32ToBf16(0.0));
    @memset(pred_cb, f32ToBf16(0.0));
    @memset(succ_cb, f32ToBf16(0.0));

    const vocab = [V]u32{ 2, 3, 4, 5, 6, 7 };
    var rng = SplitMix64.init(0x14_AD_2026);

    var slots_conf: [spec.MAX_DRAFT_TOKENS]SlotCandidates = undefined;
    for (0..spec.MAX_DRAFT_TOKENS) |s| {
        slots_conf[s] = makeSlotCands(&vocab, &[_]f32{ 8.0, 0.0, -2.0, -3.0, -4.0, -5.0 });
    }
    const t_conf = buildDFlash2TreeAdaptive(1, 7, &slots_conf, sel_hidden, pred_cb, succ_cb, 0.6, true, MAX_TREE_NODES, MAX_CHILDREN, &rng);
    t_conf.validate();
    try std.testing.expect(t_conf.count <= 9);

    var slots_amb: [spec.MAX_DRAFT_TOKENS]SlotCandidates = undefined;
    slots_amb[0] = makeSlotCands(&vocab, &[_]f32{ 2.0, 1.9, -2.0, -3.0, -4.0, -5.0 });
    for (1..spec.MAX_DRAFT_TOKENS) |s| {
        slots_amb[s] = makeSlotCands(&vocab, &[_]f32{ 5.0, 0.5, -2.0, -3.0, -4.0, -5.0 });
    }
    const t_amb = buildDFlash2TreeAdaptive(1, 7, &slots_amb, sel_hidden, pred_cb, succ_cb, 0.6, true, MAX_TREE_NODES, MAX_CHILDREN, &rng);
    t_amb.validate();
    try std.testing.expect(t_amb.count >= 10 and t_amb.count <= MAX_TREE_NODES);

    var slots_flat: [spec.MAX_DRAFT_TOKENS]SlotCandidates = undefined;
    for (0..spec.MAX_DRAFT_TOKENS) |s| {
        slots_flat[s] = makeSlotCands(&vocab, &[_]f32{ 1.0, 0.9, 0.8, 0.7, 0.6, 0.5 });
    }
    const t_flat = buildDFlash2TreeAdaptive(1, 7, &slots_flat, sel_hidden, pred_cb, succ_cb, 1.0, true, MAX_TREE_NODES, MAX_CHILDREN, &rng);
    t_flat.validate();
    try std.testing.expect(t_flat.count >= 6 and t_flat.count <= 12);

    const target_s0 = makeLocalTopK(&vocab, &[_]f32{ 1.1, 2.2, 1.6, 0.7, 0.2, -0.3 });
    const peer_empty = emptyLocalTopK();
    const exact_p0 = spec.buildTargetDistribution(&target_s0, &peer_empty, 0.8, 1.0, 0);

    var counts: [V]u64 = @splat(0);
    const locals_mc: [MAX_TREE_NODES]kernels_mod.LocalTopKOutput = @splat(target_s0);
    const peers_mc: [MAX_TREE_NODES]kernels_mod.LocalTopKOutput = @splat(peer_empty);
    for (0..N_TRIALS) |_| {
        const tr = buildDFlash2TreeAdaptive(1, 4, slots_flat[0..4], sel_hidden[0 .. 4 * rank], pred_cb, succ_cb, 0.8, true, MAX_TREE_NODES, MAX_CHILDREN, &rng);
        const r = verifyTree(&tr, locals_mc[0..tr.count], peers_mc[0..tr.count], 0.8, 1.0, 0, &rng);
        const tok0 = if (r.accepted_count > 0) r.accepted_tokens[0] else r.bonus_token;
        for (0..V) |vi| {
            if (tok0 == vocab[vi]) counts[vi] += 1;
        }
    }
    var l1: f64 = 0.0;
    for (0..V) |vi| {
        l1 += @abs(@as(f64, @floatFromInt(counts[vi])) / @as(f64, @floatFromInt(N_TRIALS)) - exact_p0.probOf(vocab[vi]));
    }
    try std.testing.expect(l1 < 0.005);
}
