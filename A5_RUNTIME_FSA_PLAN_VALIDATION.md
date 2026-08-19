# A5 Runtime FSA Plan Validation

This branch contains source-level integration only. It still requires a real
Ascend A5/CANN/Bisheng build, correctness run, and profile.

## Stage A: MemFabric Plan-only correctness

Build and install the matching MemFabric branch first. Run its focused FSA
Plan test for logical-row counts 1, 2, and 4. Compare every output against the
existing CPU stable-row planner:

```text
logical_to_physical
last_req_ids
slot_to_token
lru_slots
current_slots
miss_count / miss_tokens / miss_slots
encoded_plan values and controls
current_linear_slots
```

Include request reorder/replacement, duplicate TopK, invalid and invisible
tokens, stable-prefix invalidation, current-token hit/miss/not-in-TopK, and
fewer evictable slots than misses.

Also configure TopK to 2048 and run at least one call with actual TopK 1024.
Verify that the NPU plan shape is `[logical_rows, 1040]`, `control[2]` is 1024,
and all plan/state outputs match the CPU planner. This checks that persistent
maximum-capacity storage is packed using the per-call actual TopK contract.

## Stage B: single-card vLLM smoke

Use the normal project build/install commands, then explicitly opt in:

```bash
export VLLM_ASCEND_SPARSE_KV_RUNTIME=1
```

Enable `use_fused_overlap` in the existing decode configuration and run one
short single-card generation before graph capture and stress cases. There
must be no CPU-plan status error and generated output must match the legacy
fused route under the same model, prompt, sampling parameters, TopK, and
capacity.

Before serving, confirm the initialization log reports registered shared Host
memory and verify that both CPU-planner and Runtime modes pass NPU-visible DVA
views for full K/V and membership storage. A `507015`/MTE DDR-address error is
an address-contract failure; do not treat a plain CPU virtual address as a
valid fused-kernel input.

## Stage C: mixed Prefill/Decode current-KV correctness

Exercise all three scheduler states in both CPU-planner and Runtime modes:

```text
pure prefill: num_decode_tokens == 0
pure decode:  num_prefills == 0, num_decode_tokens > 0
mixed:        num_prefills > 0, num_decode_tokens > 0
```

For mixed batches, verify that the decode prefix injects K/V produced by the
current model step while the prefill suffix retains the paged-cache path.
Then run `pure decode -> mixed` with distinct sentinel K/V values and confirm
the mixed step cannot reuse the previous step's current K/V. Repeat batch-4
decode with output lengths 2, 4, and 8 before declaring multi-step stability.

## Stage D: profile the actual fused decode path

The fused Runtime decode trace should contain:

```text
SparseKvMapFsaRowsRuntimeKernel
SparseKvPlanFsaRuntimeKernel
FusedSparseAttentionOverlap
```

It must not contain, for fused H2D decode:

```text
SparseKvTransferRuntimeKernelEntry
OffloadOpsComputeLruResidentAddrs
standalone H2D OffloadSparseCopyOps
CPU LRU planner host callback
```

`OffloadSparseCopyOps` may still appear for the independent D2H writeback;
classify it by direction and call site before treating it as a fallback.

## Stage E: controlled A/B

Compare with identical model, prompts, batch, output length, TopK, resident
capacity, and device settings:

```text
A. CPU planner + fused attention
B. Runtime Plan + TransferRuntime + normal SFA
C. Runtime FSA Plan + fused Copy+Attention
```

Collect end-to-end latency, prompt/generation throughput, MapRows duration,
PlanFsa duration, fused-attention duration, and total kernel launches. Begin
with 20 measured iterations; run long stress/1000 iterations only after
correctness and short profiling pass.

The eager CPU-planner baseline exposes two profiler ranges:

```text
SFA_CPU_LRU_PLANNER_SYNC
SFA_CPU_LRU_PREPARE_TOTAL
```

`PLANNER_SYNC` measures only the synchronous C++ LRU planner. `PREPARE_TOTAL`
also includes metadata copies, status setup/checking, current-slot publication,
and TP broadcast. Estimate CPU bridge overhead as `PREPARE_TOTAL -
PLANNER_SYNC`. These annotations do not add synchronization and are not emitted
by the graph-capture or NPU Runtime planner paths.

## Still unverified locally

```text
NEEDS_A5_BUILD
NEEDS_A5_RUNTIME_TEST
NEEDS_A5_CORRECTNESS_TEST
NEEDS_A5_PROFILE
NEEDS_A5_PERFORMANCE_TEST
```
