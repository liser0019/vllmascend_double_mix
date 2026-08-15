# FSA NPU External Plan ABI V1

This document defines the device-resident contract between MemFabric
`SparseKvPlanFsaRuntime` and `FusedSparseAttentionOverlap`.

The plan is a contiguous NPU `int16` tensor with shape
`[logical_rows, row_stride]`. No part of this ABI is copied to the CPU on the
Runtime-fused hot path.

The manager allocates persistent storage for the configured maximum TopK, but
each invocation packs and passes a contiguous view sized for the actual TopK.
Therefore `0 < actual_topk <= configured_topk` is supported without allocating
temporary device storage in the hot path. Both `control_offset` and
`row_stride` below are computed from `actual_topk`, and `control[2]` records
that same value.

```text
alignment_int16 = 16
control_offset  = align_up(topk, 16)
row_stride      = control_offset + 16
```

The first `topk` values encode one selection result per TopK position:

```text
 0           invalid or no assigned slot
 +(slot + 1) resident hit, or a current-token miss injected before attention
 -(slot + 1) ordinary miss copied by fused attention
```

The eight control values start at `control_offset`:

| Index | Value | Meaning |
|---:|---:|---|
| 0 | `0x5A4D` | row plan ready |
| 1 | `0x5A45` | external NPU plan ready |
| 2 | `topk` | encoded value count |
| 3 | `0` | value offset within the row |
| 4 | `physical_row` | stable resident-state row |
| 5 | `0x5A44` | direct selection layout |
| 6 | `capacity` | physical selection-row stride |
| 7 | `0x5A56` | paired K/V copy mode |

The remaining eight `int16` values are reserved so each row ends on a
32-byte boundary. For `topk=2048`, `control_offset=2048`,
`row_stride=2064`, and one row occupies 4128 bytes.

## Ordering and lifetime

Metadata staging, MemFabric MapRows, MemFabric PlanFsa, current-token
injection, and fused attention are submitted on the same current NPU stream.
The manager owns persistent plan and staging tensors; a temporary tensor's
raw pointer must never be queued to MemFabric.

Concurrent submissions from different NPU streams are not supported by ABI
V1. A future multi-stream implementation must use per-stream or
double-buffered storage plus explicit event ordering; it must not add a host
synchronization to this hot path.

## Limits

The fused operator currently requires `0 < topk <= 2048`. Slot and physical
row values are encoded as `int16`, so `capacity` and physical row capacity
must not exceed `INT16_MAX`. These are fused-attention limits; the normal
MemFabric Runtime route keeps its broader dynamic-shape contract.
