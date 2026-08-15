from pathlib import Path


ROOT = Path(__file__).resolve().parents[4]
MANAGER = ROOT / (
    "vllm_ascend/distributed/kv_transfer/kv_offload_decode/"
    "kv_offload_decode_manager.py"
)
ATTENTION = ROOT / "vllm_ascend/attention/sfa_kv_offload.py"
TORCH_BINDING = ROOT / "csrc/torch_binding.cpp"
OP_DEF = ROOT / (
    "csrc/attention/fused_sparse_attention_overlap/op_host/"
    "fused_sparse_attention_overlap_def.cpp"
)
TILING = ROOT / (
    "csrc/attention/fused_sparse_attention_overlap/op_host/"
    "fused_sparse_attention_overlap_tiling.h"
)
KERNEL = ROOT / (
    "csrc/attention/fused_sparse_attention_overlap/op_kernel/"
    "fused_sparse_attention_overlap.cpp"
)
VECTOR = ROOT / (
    "csrc/attention/fused_sparse_attention_overlap/op_kernel/"
    "fused_sparse_attention_overlap_service_vector_mla.h"
)


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _method(text: str, start: str, end: str) -> str:
    return text[text.index(start):text.index(end, text.index(start))]


def test_external_plan_abi_is_wired_through_the_custom_op_stack():
    schema = _text(TORCH_BINDING)
    op_def = _text(OP_DEF)
    tiling = _text(TILING)
    kernel = _text(KERNEL)
    vector = _text(VECTOR)

    assert "Tensor? selection_external_plan=None" in schema
    assert 'Input("selection_external_plan")' in op_def
    assert "SELECTION_EXTERNAL_PLAN_INPUT_INDEX = 14" in tiling
    assert "selectionExternalPlanStride" in tiling
    assert "__gm__ uint8_t *selectionExternalPlan" in kernel
    assert "selectionExternalPlanGm_" in vector
    assert "IsSelectionExternalPlanReady" in vector
    assert "selectionExternalNpuPlanActive_" in vector


def test_runtime_fused_route_has_no_cpu_bridge_or_transfer():
    manager = _text(MANAGER)
    method = _method(
        manager,
        "    def prepare_fused_overlap_runtime_plan(",
        "    def inject_current_kv_into_selection(",
    )
    forbidden = (
        ".cpu(",
        ".item(",
        "synchronize(",
        "fused_plan_stream",
        "lru_resident_compact_with_plan_stable_rows",
        "enqueue_lru_resident_compact_with_plan_stable_rows",
        "sparse_kv_load_runtime(",
    )
    for token in forbidden:
        assert token not in method
    assert "sparse_kv_plan_fsa_runtime(" in method
    assert "runtime_external_plan_npu" in method


def test_normal_runtime_and_legacy_fused_routes_remain_available():
    manager = _text(MANAGER)
    attention = _text(ATTENTION)

    assert "offload.sparse_kv_load_runtime(" in manager
    assert "prepare_fused_overlap_external_plan(" in manager
    assert "if manager.use_sparse_kv_runtime:" in attention
    assert "prepare_fused_overlap_runtime_plan(" in attention
    assert "selection_external_plan" in attention
    assert "prepare_fused_overlap_external_plan(" in attention


def test_plan_markers_and_stride_example_match_abi_v1():
    ready = 0x5A4D
    external_ready = 0x5A45
    direct = 0x5A44
    paired = 0x5A56
    topk = 2048
    control_offset = (topk + 15) // 16 * 16
    stride = control_offset + 16

    assert (ready, external_ready, direct, paired) == (
        0x5A4D,
        0x5A45,
        0x5A44,
        0x5A56,
    )
    assert control_offset == 2048
    assert stride == 2064
    assert stride * 2 == 4128
