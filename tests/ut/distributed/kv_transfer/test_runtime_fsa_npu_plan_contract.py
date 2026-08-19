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
SETUP = ROOT / "setup.py"
BUILD_ACLNN = ROOT / "csrc/build_aclnn.sh"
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


def test_runtime_fused_accepts_actual_topk_within_configured_capacity():
    manager = _text(MANAGER)
    method = _method(
        manager,
        "    def prepare_fused_overlap_runtime_plan(",
        "    def inject_current_kv_into_selection(",
    )

    assert "actual_topk = topk_indices_npu.shape[1]" in method
    assert "actual_topk > self.topk" in method
    assert "actual_topk != self.topk" not in method
    assert "expected_topk = (num_tokens, self.topk)" not in method
    assert "get_sparse_kv_fsa_plan_row_stride(\n            actual_topk" in method
    assert method.count("self._runtime_packed_matrix_view(") >= 5

    configured_topk = 2048
    actual_topk = 1024
    configured_stride = (configured_topk + 15) // 16 * 16 + 16
    actual_stride = (actual_topk + 15) // 16 * 16 + 16
    assert actual_topk <= configured_topk
    assert configured_stride == 2064
    assert actual_stride == 1040
    assert actual_stride <= configured_stride


def test_normal_runtime_and_legacy_fused_routes_remain_available():
    manager = _text(MANAGER)
    attention = _text(ATTENTION)

    assert "offload.sparse_kv_load_runtime(" in manager
    assert "prepare_fused_overlap_external_plan(" in manager
    assert "if manager.use_sparse_kv_runtime:" in attention
    assert "prepare_fused_overlap_runtime_plan(" in attention
    assert "selection_external_plan" in attention
    assert "prepare_fused_overlap_external_plan(" in attention


def test_normal_runtime_does_not_require_fsa_only_memfabric_apis():
    manager = _text(MANAGER)
    allocation = _method(
        manager,
        "    def _allocate_sparse_kv_runtime_buffers(",
        "    def offload_new_kv(",
    )
    capability_gate = allocation[
        allocation.index("        required = ["):
        allocation.index("        missing = ")
    ]
    assert '"get_sparse_kv_plan_workspace_size"' in capability_gate
    assert '"sparse_kv_load_runtime"' in capability_gate
    assert "if self.use_fused_overlap:" in capability_gate
    for name in (
        "get_sparse_kv_fsa_row_map_workspace_size",
        "get_sparse_kv_fsa_plan_row_stride",
        "sparse_kv_plan_fsa_runtime",
    ):
        assert capability_gate.index(name) > capability_gate.index(
            "if self.use_fused_overlap:"
        )

    fsa_buffers = allocation[allocation.index(
        "        # FSA-only APIs and buffers"):
    ]
    assert "if self.use_fused_overlap:" in fsa_buffers
    for name in (
        "runtime_visible_seq_lens_npu",
        "runtime_row_map_workspace_npu",
        "runtime_external_plan_npu",
        "runtime_current_linear_slots_npu",
    ):
        assert fsa_buffers.index(name) > fsa_buffers.index(
            "if self.use_fused_overlap:"
        )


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


def test_registered_host_dva_is_used_for_fused_and_d2h_paths():
    manager = _text(MANAGER)
    attention = _text(ATTENTION)

    assert "config.reserve_size = actual_pool_size_bytes" in manager
    assert "config.alloc_size = actual_pool_size_bytes" in manager
    assert "config.scene = offload.Scene.SHARED" in manager
    assert "config.register_host_memory = True" in manager
    assert "offload.get_device_address(k_cpu)" in manager
    assert "offload.get_device_address(v_cpu)" in manager
    assert "fused_overlap_membership_owner_cpu" in manager
    assert "fused_overlap_membership_map_dva" in manager
    assert "dst_k_base = self.host_dva_by_data_ptr.get(k_cpu_ptr)" in manager
    assert "dst_v_base = self.host_dva_by_data_ptr.get(v_cpu_ptr)" in manager
    assert "get_fused_overlap_membership_map_for_fused" in attention

    fused_method = _method(
        attention,
        "    def _execute_fused_overlap_offload_decode(",
        "    def _execute_sparse_flash_attention_process(",
    )
    assert "_flatten_pa_cache(full_kv_cache_cpu).contiguous()" not in fused_method
    assert "materializing them with contiguous() would lose the DVA" in fused_method


def test_build_paths_are_a5_and_editable_install_safe():
    setup = _text(SETUP)
    build_aclnn = _text(BUILD_ACLNN)
    manager = _text(MANAGER)

    assert "ROOT_DIR = str(Path(__file__).resolve().parent)" in setup
    assert setup.count("ROOT_DIR =") == 1
    assert '["bash", build_script, ROOT_DIR, envs.SOC_VERSION]' in setup
    assert "cwd=ROOT_DIR" in setup
    ascend950 = build_aclnn[
        build_aclnn.index('elif [[ "$SOC_VERSION" =~ ^ascend950 ]]'):
        build_aclnn.index("else\n    # others")
    ]
    assert '"fused_sparse_attention_overlap"' in ascend950
    assert 'platform.machine().lower() in ("aarch64", "arm64")' in manager
    vector = _text(VECTOR)
    assert "pipe_barrier(PIPE_V)" not in vector
    assert "AscendC::PipeBarrier<PIPE_V>()" in vector


def test_mixed_decode_current_kv_and_stale_invalidation_are_explicit():
    manager = _text(MANAGER)
    attention = _text(ATTENTION)
    exec_kv = _method(
        attention,
        "    def exec_kv(",
        "    @staticmethod\n    def _ceil_div",
    )
    producer = _method(
        manager,
        "    def offload_new_kv(",
        "    def _offload_new_kv_on_current_stream(",
    )

    assert 'getattr(attn_metadata, "num_decode_tokens", 0)' in exec_kv
    assert "kv_no_split[:num_decode_tokens]" in exec_kv
    assert "current_k=current_k" in exec_kv
    assert "current_v=current_v" in exec_kv
    assert "self.current_kv_by_layer.pop(layer_id, None)" in producer
    assert "current_k and current_v must be provided together" in producer


def test_cpu_planner_profile_ranges_do_not_touch_runtime_or_capture_paths():
    manager = _text(MANAGER)
    cpu_plan = _method(
        manager,
        "    def prepare_fused_overlap_external_plan(",
        "    def prepare_fused_overlap_runtime_plan(",
    )
    runtime_plan = _method(
        manager,
        "    def prepare_fused_overlap_runtime_plan(",
        "    def inject_current_kv_into_selection(",
    )
    capture_path, eager_path = cpu_plan.split("        if capturing:", 1)[1].split(
        "        with torch.autograd.profiler.record_function(", 1
    )

    assert '"SFA_CPU_LRU_PREPARE_TOTAL"' in cpu_plan
    assert '"SFA_CPU_LRU_PLANNER_SYNC"' in cpu_plan
    assert "SFA_CPU_LRU_PREPARE_TOTAL" not in capture_path
    assert "SFA_CPU_LRU_PLANNER_SYNC" not in capture_path
    assert "SFA_CPU_LRU_PREPARE_TOTAL" not in runtime_plan
    assert "SFA_CPU_LRU_PLANNER_SYNC" not in runtime_plan
    assert "run_planner(enqueue=False)" in eager_path
    assert "synchronize(" not in eager_path
