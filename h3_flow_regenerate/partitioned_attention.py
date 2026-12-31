"""Attention dispatch for physical partitioned Q/K/V domains.

Sol requests retain their request-owned sparse backend. Other models use the
selected ComfyUI attention backend with the partition's additive key measure.
VDN supplies already-preprocessed, already-gathered tensors to the same call.
"""

from __future__ import annotations

import math
import types
from pathlib import PurePath

CORE_SPARSE_MODULE = "comfy_extras.nodes_sparse_attention"
PARTITIONED_ATTENTION_PROVIDER_KEY = "vdn_partitioned_attention_provider_v1"
SOL_RUNTIME_KEY = "sol_h3_runtime_v1"
# Spectrum's generic numerical-attention history contract.
ATTENTION_BACKEND_HISTORY_KEY = "attention_backend_history_v1"
ATTENTION_BACKEND_RECEIPTS_KEY = "attention_backend_receipts_v1"
PARTITIONED_NATIVE_HISTORY_NAME = "h3_flow_partitioned_native_attention"
PARTITIONED_NATIVE_HISTORY_POLICY = "h3_flow_partitioned_native_attention_history_v1"
EQUAL_GRID_PRODUCER_RECEIPT = "h3_flow_equal_grid_sparse_producer_v1"
CONTINUATION_FORECASTING_KEY = "h3_flow_continuation_forecasting_v1"
# sampler stages of a continuation chunk that may be forecast while the sparse producer runs in them
CONTINUATION_FORECASTING_STAGES = {
    "off": (),
    "low_and_probe": ("low", "probe"),
    "all_stages": ("low", "probe", "high"),
}


def sol_attention_selected(options) -> bool:
    metadata = options.get(SOL_RUNTIME_KEY)
    return isinstance(metadata, dict) and metadata.get("backend") == "sol"


def native_partitioned_attention(
    q,
    k,
    v,
    *,
    options,
    terminal,
    scale,
    prefix_k_range,
    prefix_log_key_measure,
    force_dense=False,
    query_position_map=None,
):
    """Apply the selected backend to one exact, possibly rectangular K/V union."""
    if (
        any(t.ndim != 3 for t in (q, k, v))
        or k.shape != v.shape
        or q.shape[1:] != k.shape[1:]
        or q.shape[0] <= 0
        or k.shape[0] <= 0
        or q.shape[1] <= 0
        or q.shape[2] <= 0
        or any(t.dtype != q.dtype or t.device != q.device for t in (k, v))
        or not q.is_floating_point()
    ):
        raise RuntimeError("partitioned attention requires matching floating Q [Tq,H,D] and KV [Tkv,H,D]")
    if not math.isfinite(float(scale)) or float(scale) != q.shape[-1] ** -0.5:
        raise RuntimeError("partitioned attention requires the native H3 attention scale")
    measure = float(prefix_log_key_measure)
    if not math.isfinite(measure):
        raise RuntimeError("partitioned attention key measure must be finite")
    if prefix_k_range is not None:
        if (
            not isinstance(prefix_k_range, tuple)
            or len(prefix_k_range) != 2
            or any(type(i) is not int for i in prefix_k_range)
            or not 0 <= prefix_k_range[0] < prefix_k_range[1] <= k.shape[0]
        ):
            raise RuntimeError("partitioned attention key-measure range is outside its gathered K/V union")
    elif measure != 0.0:
        raise RuntimeError("partitioned attention non-unit key measure requires a K/V range")

    # A broadcast key mask uses O(Tkv) storage. Rectangular/mapped local queries
    # cannot use a square sparse kernel's implicit diagonal. A zero mask also
    # requests Core BSA's existing dense route for these calls and exact queries.
    masked = force_dense or query_position_map is not None or q.shape[0] != k.shape[0]
    masked = masked or (prefix_k_range is not None and measure != 0.0)
    mask = None
    if masked:
        mask = q.new_zeros((1, 1, 1, k.shape[0]))
        if prefix_k_range is not None:
            mask[..., prefix_k_range[0] : prefix_k_range[1]] = measure

    from comfy.ldm.modules.attention import optimized_attention

    # QKV preprocessing has already run on the full physical sequence. Bypass
    # the outer attention hook to avoid applying it again or recursing into Flow.
    local = dict(options)
    local.pop("optimized_attention_override", None)
    kwargs = dict(
        mask=mask, skip_reshape=True, transformer_options=local, scale=float(scale), _inside_attn_wrapper=True
    )
    tensors = tuple(t.transpose(0, 1).unsqueeze(0) for t in (q, k, v))
    if terminal is None:
        out = optimized_attention(*tensors, int(q.shape[1]), **kwargs)
    else:
        out = terminal(optimized_attention, *tensors, int(q.shape[1]), **kwargs)
    expected = (1, q.shape[0], q.shape[1] * q.shape[2])
    if out.shape != expected or out.dtype != q.dtype or out.device != q.device:
        raise RuntimeError("partitioned attention backend returned incompatible shape/dtype/device")
    return out.reshape_as(q)


class PartitionedNativeHistoryPolicy:
    """Spectrum history identity for one non-Sol partitioned sampler stage.

    Attention subcalls go through Flow's partitioned provider: the outer attention
    override is bypassed, so the selected backend only sees stateless dense or
    sparse calls and the route is fixed by the stage geometry and diagnostics.
    An equal-grid stage keeps Core BSA's block producer. That producer carries
    calibration statistics between calls, so its route is part of the identity.
    """

    __slots__ = ("_runtime",)

    def __init__(self, runtime) -> None:
        self._runtime = runtime

    def identity(self) -> tuple:
        runtime = self._runtime
        plan = runtime.plan
        band = runtime.target_band
        domain = runtime.target_band_domain
        return (
            PARTITIONED_NATIVE_HISTORY_POLICY,
            int(plan.prefix_t),
            int(plan.temporal),
            (int(plan.source_h), int(plan.source_w)),
            tuple(int(value) for value in plan.target_hw),
            None if band is None else (int(band.protected_t), int(band.band_t), bool(band.same_grid_control)),
            None if domain is None else str(domain.policy),
            runtime.attention_head_t,
            str(runtime.vdn_linear_diagnostic),
            str(runtime.softmax_diagnostic),
            str(runtime.vdn_temporal_carrier_policy),
            str(runtime.prefix_transformer_context),
            str(runtime.audio_position_domain),
        )

    def __call__(self, *, layout, options, model):
        from .partitioned_stage import PARTITIONED_STAGE_KEY

        if options.get(PARTITIONED_STAGE_KEY) is not self._runtime or sol_attention_selected(options):
            return None
        producer = self._runtime.sparse_producer
        if producer is not None and producer.active:
            mode = options.get(CONTINUATION_FORECASTING_KEY, "off")
            if options.get("h3_flow_stage") not in CONTINUATION_FORECASTING_STAGES[mode]:
                return None  # every step stays an actual model call
        route = () if producer is None else producer.route(layout=layout, options=options, model=model)
        if route is None:
            return None
        return (
            *self.identity(),
            *route,
            repr(getattr(layout, "signature", None)),
            getattr(layout, "seq_len", None),
            tuple(getattr(layout, "segments", ())),
            str(getattr(model, "dtype", None)),
        )

    def receipt(self) -> tuple:
        return (PARTITIONED_NATIVE_HISTORY_POLICY, self.identity())

    def accept_receipts(self, receipts) -> bool:
        producer = self._runtime.sparse_producer
        if producer is not None and producer.expected is not None:
            return tuple(receipts) == producer.expected
        expected = self.receipt()
        return bool(receipts) and all(item == expected for item in receipts)


class EqualGridSparseProducer:
    """Core BSA's block producer as seen by one equal-grid sampler stage.

    ``record`` observes each block call. ``route`` predicts the next model call
    from the producer state and publishes the receipts which that call must
    produce. A call that mixes producer and ordinary blocks is not predicted.
    """

    __slots__ = ("_blocks", "expected")

    def __init__(self) -> None:
        self._blocks = {}
        self.expected = None

    def record(self, attention, block, rows, options) -> None:
        cells = dict(zip(attention.__code__.co_freevars, attention.__closure__ or (), strict=True))
        patch = cells["patch"].cell_contents if "patch" in cells else None
        sink = options.get(ATTENTION_BACKEND_RECEIPTS_KEY)
        if not isinstance(getattr(patch, "pooled", None), dict) or not callable(getattr(patch, "dense_reason", None)):
            self._blocks.pop(block, None)
            if isinstance(sink, list):
                sink.append((EQUAL_GRID_PRODUCER_RECEIPT, block, "unrecognized"))
            return
        self._blocks[block] = patch
        if isinstance(sink, list):
            sink.append(self._receipt(patch, block, rows, options))

    @property
    def active(self) -> bool:
        return bool(self._blocks)

    def forget(self, block) -> None:
        self._blocks.pop(block, None)

    @staticmethod
    def _receipt(patch, block, rows, options) -> tuple:
        key = (block, rows, tuple(options.get("uuids", ())))
        return (EQUAL_GRID_PRODUCER_RECEIPT, id(patch), block, rows, "primed" if key in patch.pooled else "cold")

    def route(self, *, layout, options, model) -> tuple | None:
        self.expected = None
        if not self._blocks:
            return ()
        count = len(getattr(model, "blocks", ()))
        rows = getattr(layout, "seq_len", None)
        if set(self._blocks) != set(range(count)) or type(rows) is not int:
            return None
        if any(patch.dense_reason(options, rows, block) is not None for block, patch in self._blocks.items()):
            return None
        self.expected = tuple(self._receipt(self._blocks[block], block, rows, options) for block in range(count))
        return self.expected


def _record_history_receipt(options) -> None:
    from .partitioned_stage import PARTITIONED_STAGE_KEY, PartitionedStageStreamView

    sink = options.get(ATTENTION_BACKEND_RECEIPTS_KEY)
    policy = (options.get(ATTENTION_BACKEND_HISTORY_KEY) or {}).get(PARTITIONED_NATIVE_HISTORY_NAME)
    if not isinstance(sink, list) or not isinstance(policy, PartitionedNativeHistoryPolicy):
        return
    stage = options.get(PARTITIONED_STAGE_KEY)
    # Domain-uniform streams publish a read-only per-stream view of the stage.
    if isinstance(stage, PartitionedStageStreamView):
        stage = object.__getattribute__(stage, "_owner")
    if stage is not policy._runtime:
        sink.append(("h3_flow_partitioned_native_attention_foreign_stage",))
        return
    receipt = policy.receipt()
    if not sink or sink[-1] != receipt:
        sink.append(receipt)


def call_partitioned_attention(q, k, v, *, terminal, metrics, **kwargs):
    options = kwargs["transformer_options"]
    if sol_attention_selected(options):
        from sol_h3.partitioned_request import partitioned_request_attention

        result = partitioned_request_attention(q, k, v, **kwargs)
        metrics.increment("partitioned_sol_kernel_calls")
        return result
    result = native_partitioned_attention(
        q,
        k,
        v,
        options=options,
        terminal=terminal,
        scale=kwargs["scale"],
        prefix_k_range=kwargs["prefix_k_range"],
        prefix_log_key_measure=kwargs["prefix_log_key_measure"],
        force_dense=kwargs.get("force_dense", False),
        query_position_map=kwargs.get("query_position_map"),
    )
    metrics.increment("partitioned_native_attention_calls")
    _record_history_receipt(options)
    return result


def is_core_sparse_callable(function, qualname) -> bool:
    """Recognize a closure of ComfyUI's sparse attention node by its source file.

    ComfyUI imports ``comfy_extras/nodes_*.py`` under a module name derived from
    the installation path, so ``__module__`` is the dotted name only when another
    module imports the file directly.
    """
    if getattr(function, "__qualname__", None) != qualname:
        return False
    if getattr(function, "__module__", None) == CORE_SPARSE_MODULE:
        return True
    code = getattr(function, "__code__", None)
    if not isinstance(code, types.CodeType):
        return False
    source = PurePath(code.co_filename.replace("\\", "/"))
    return source.parts[-2:] == ("comfy_extras", "nodes_sparse_attention.py")


def partitioned_block_extra(extra, *, producer=None, block=None, model_options=None):
    """Keep Core BSA's block producer from bypassing partitioned attention.

    Its producer projects and attends internally without the additive mask or
    VDN's learned branch. The normal block attention reaches the selected BSA
    override, which retains its native masked/rectangular fallback behavior.
    Other block and attention replacements keep their existing execution.

    With ``producer`` the stage has one grid and unit key measure, so no mask is
    needed. The producer stays, as in a first chunk, and its route is recorded.
    """
    original = extra["original_block"]

    def call(args):
        if model_options is not None:
            # Keep the host sigma local to the sparse eligibility check.
            args = {**args, "transformer_options": model_options}
        attention = args.get("attention")
        selected = is_core_sparse_callable(attention, "make_h3_block_patch.<locals>.attention")
        if producer is not None:
            if selected:
                producer.record(attention, block, int(args["img"].shape[0]), args["transformer_options"])
            else:
                producer.forget(block)
        elif selected:
            args = dict(args)
            args.pop("attention")
        return original(args)

    return {**extra, "original_block": call}
