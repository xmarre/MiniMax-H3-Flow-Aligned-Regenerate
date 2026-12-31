"""Core BSA's block producer and its history identity in equal-grid stages."""

from types import SimpleNamespace

import pytest
import torch

from h3_flow_regenerate.partitioned_attention import (
    ATTENTION_BACKEND_HISTORY_KEY,
    ATTENTION_BACKEND_RECEIPTS_KEY,
    CONTINUATION_FORECASTING_KEY,
    CONTINUATION_FORECASTING_STAGES,
    EQUAL_GRID_PRODUCER_RECEIPT,
    PARTITIONED_NATIVE_HISTORY_NAME,
    SOL_RUNTIME_KEY,
    EqualGridSparseProducer,
    partitioned_block_extra,
)

ROWS = 128


class _Patch:
    vsa = False

    def __init__(self):
        self.pooled = {}
        self.reason = None

    def dense_reason(self, _options, _rows, _block):
        return self.reason

    def log_once(self, *_args):
        pass


def _bsa(monkeypatch):
    cli = pytest.importorskip("comfy.cli_args")
    cli.args.cpu = True
    bsa = pytest.importorskip("comfy_extras.nodes_sparse_attention")
    monkeypatch.setattr(bsa, "h3_eligible", lambda _a, _x, _r, options, patch, i: not patch.dense_reason(options, 0, i))

    def sparse(_attn, x, _rope, options, patch, block):
        patch.pooled[(block, int(x.shape[0]), tuple(options.get("uuids", ())))] = object()
        return x * 0.5

    monkeypatch.setattr(bsa, "h3_sparse_attention", sparse)
    return bsa


def _call(bsa, patch, producer, *, count=2, uuids=("a",), dense=()):
    receipts = []
    options = {"uuids": uuids, ATTENTION_BACKEND_RECEIPTS_KEY: receipts}
    for block in range(count):
        args = {"img": torch.ones(ROWS, 4), "rope_freqs": None, "transformer_options": options}

        def original(value):
            attention = value.get("attention")
            return {"img": value["img"] if attention is None else attention(value["img"], None, options)}

        extra = partitioned_block_extra({"original_block": original}, producer=producer, block=block)
        run = extra["original_block"] if block in dense else None
        run(args) if run else bsa.make_h3_block_patch(SimpleNamespace(attn=None), block, patch)(args, extra)
    return tuple(receipts)


def _route(producer, *, count=2, rows=ROWS, uuids=("a",)):
    model = SimpleNamespace(blocks=[None] * count)
    return producer.route(layout=SimpleNamespace(seq_len=rows), options={"uuids": uuids}, model=model)


def test_route_predicts_the_receipts_of_the_next_call(monkeypatch):
    bsa, patch, producer = _bsa(monkeypatch), _Patch(), EqualGridSparseProducer()
    assert _route(producer) == ()
    cold = _call(bsa, patch, producer)
    assert [item[-1] for item in cold] == ["cold", "cold"]
    primed = _route(producer)
    assert primed != cold and _call(bsa, patch, producer) == primed == producer.expected
    assert _route(producer) == primed


@pytest.mark.parametrize("change", ["reset", "rows", "uuids", "patch"])
def test_producer_state_changes_reach_the_identity(monkeypatch, change):
    bsa, patch, producer = _bsa(monkeypatch), _Patch(), EqualGridSparseProducer()
    _call(bsa, patch, producer)
    primed = _route(producer)
    kwargs = {}
    if change == "reset":
        patch.pooled.clear()
    elif change == "patch":
        _call(bsa, _Patch(), producer)
    else:
        kwargs = {"rows": ROWS + 64} if change == "rows" else {"uuids": ("b",)}
    assert _route(producer, **kwargs) != primed


def test_mixed_and_sigma_dependent_routes_are_not_predicted(monkeypatch):
    bsa, patch, producer = _bsa(monkeypatch), _Patch(), EqualGridSparseProducer()
    _call(bsa, patch, producer, dense=(1,))
    assert _route(producer) is None and producer.expected is None
    _call(bsa, patch, producer)
    assert _route(producer)
    patch.reason = "outside the start/end window"
    assert _route(producer) is None
    _call(bsa, patch, producer)
    assert _route(producer) == ()


def test_unrecognized_producer_state_is_never_accepted(monkeypatch):
    bsa, producer = _bsa(monkeypatch), EqualGridSparseProducer()
    patch = SimpleNamespace(dense_reason=lambda *_a: None, vsa=False)
    monkeypatch.setattr(bsa, "h3_sparse_attention", lambda _a, x, *_rest: x)
    receipts = _call(bsa, patch, producer)
    assert receipts == tuple((EQUAL_GRID_PRODUCER_RECEIPT, block, "unrecognized") for block in range(2))
    assert _route(producer) == ()


@pytest.mark.parametrize(
    "spatial,forecasting",
    [("uniform_source", mode) for mode in (None, *CONTINUATION_FORECASTING_STAGES)] + [("mixed_grid", None)],
)
def test_continuation_keeps_the_producer_only_on_equal_grids(monkeypatch, spatial, forecasting):
    cli = pytest.importorskip("comfy.cli_args")
    cli.args.cpu = True
    import test_partitioned_target_band_e2e as fixture
    from comfy.ldm.minimax.model import PackedLayout

    from h3_flow_regenerate import partitioned_transformer as transform
    from h3_flow_regenerate.partitioned_diagnostics import (
        PARTITIONED_TARGET_BAND_CONTEXT_KEY,
        PARTITIONED_TARGET_BAND_TOKENS_KEY,
    )

    bsa, patch = _bsa(monkeypatch), _Patch()
    owner = fixture._vdn_owner

    def native_owner():
        patched = owner()
        patched._vdn_partitioned_attention_provider_api = 1
        return patched

    monkeypatch.setattr(fixture, "_vdn_owner", native_owner)
    wrapper = transform.partitioned_diffusion_wrapper
    accepted = {}

    def spectrum_like(executor, x, timestep, context, transformer_options=None, **kwargs):
        options = transformer_options
        layout = PackedLayout(context.shape[1], x[0].shape[2], *x[0].shape[-2:], x[1].shape[-1])
        model = executor.class_obj
        policy = options[ATTENTION_BACKEND_HISTORY_KEY][PARTITIONED_NATIVE_HISTORY_NAME]
        identity = policy(layout=layout, options=options, model=model)
        receipts = []
        blocks = {("double_block", i): bsa.make_h3_block_patch(block, i, patch) for i, block in enumerate(model.blocks)}
        local = {**options, "patches_replace": {"dit": blocks}, ATTENTION_BACKEND_RECEIPTS_KEY: receipts}
        out = wrapper(executor, x, timestep, context, local, **kwargs)
        safe = identity is not None and policy.accept_receipts(tuple(receipts))
        accepted.setdefault(options["h3_flow_stage"], []).append(
            (safe, bool(receipts and "producer" in receipts[0][0]))
        )
        return out

    monkeypatch.setattr(transform, "partitioned_diffusion_wrapper", spectrum_like)
    uniform = spatial == "uniform_source"
    run = fixture._harness(
        monkeypatch,
        spatial_stage_control=(
            fixture.PARTITIONED_SPATIAL_STAGE_UNIFORM_SOURCE
            if uniform
            else fixture.PARTITIONED_SPATIAL_STAGE_TARGET_BAND
        ),
        extra_transformer_options={
            SOL_RUNTIME_KEY: None,
            **({} if forecasting is None else {CONTINUATION_FORECASTING_KEY: forecasting}),
            **(
                {} if uniform else {PARTITIONED_TARGET_BAND_CONTEXT_KEY: spatial, PARTITIONED_TARGET_BAND_TOKENS_KEY: 4}
            ),
        },
    )
    assert torch.isfinite(run.result).all()
    assert set(accepted) == {"low", "probe", "high"}
    if uniform:
        # The first call of a stage observes the producer. Later calls are predicted where that is allowed.
        for stage, calls in accepted.items():
            allowed = stage in CONTINUATION_FORECASTING_STAGES[forecasting or "off"]
            assert [producer for _safe, producer in calls] == [True] * len(calls)
            assert [safe for safe, _producer in calls] == [False] + [allowed] * (len(calls) - 1)
        assert max(map(len, accepted.values())) > 2
    else:
        for stage in ("low", "probe"):
            assert accepted[stage] == [(True, False)] * len(accepted[stage])


def test_direct_sparse_blocks_reuse_only_scalar_modulation(monkeypatch):
    from h3_flow_regenerate.partitioned_transformer import _block_modulation

    bsa = _bsa(monkeypatch)
    direct = bsa.make_h3_block_patch(SimpleNamespace(attn=None), 0, _Patch())
    producer = EqualGridSparseProducer()
    audio = torch.tensor([2, 5])
    video = torch.tensor([0, 0, 3, 3])
    cache = {"mod_segments": [(0, 2, audio), (2, 6, video)]}
    scans = []

    def split(segments):
        scans.append(1)
        return [(i, i + 1, int(row[i - a])) for a, b, row in segments for i in range(a, b)]

    def core(split_replaced):
        def block_wrap(args):
            return _uniform_segments(args["mod_segments"]) if split_replaced else args["mod_segments"]  # noqa: F821

        block_wrap.__module__ = "comfy.ldm.minimax.model"
        block_wrap.__qualname__ = "MiniMaxH3Model._run_blocks.<locals>.block_wrap"
        return block_wrap

    monkeypatch.setitem(globals(), "_uniform_segments", split)
    original = core(True)
    for _ in range(50):
        runs = _block_modulation(cache, 2, direct, original, producer)
        assert [r for _, _, r in runs] == [2, 5, 0, 0, 3, 3]
        runs.clear()
    assert len(scans) == 1
    assert cache["scalar_blocks"] == 50

    for patch, callback, owner in (
        (None, original, producer),
        (direct, core(False), producer),
        (direct, original, None),
    ):
        rows = _block_modulation(cache, 2, patch, callback, owner)
        assert "scalar_runs" not in cache
        rows[-1][2].fill_(9)
        assert video.tolist() == [0, 0, 3, 3]
    audio[0] = 8
    assert _block_modulation(cache, 2, direct, original, producer)[0][2] == 8
    assert len(scans) == 2


def test_core_split_runs_match_original_continuation(monkeypatch):
    bsa = _bsa(monkeypatch)
    from comfy.ldm.minimax import model as native

    if not hasattr(native, "_uniform_segments"):
        pytest.skip("Core does not split modulation runs")
    import test_partitioned_target_band_e2e as fixture

    from h3_flow_regenerate import partitioned_transformer as transform

    monkeypatch.setattr(fixture, "TARGET_HW", (16, 16))
    monkeypatch.setattr(fixture, "SOURCE_HW", (8, 8))
    owner = fixture._vdn_owner

    def native_owner():
        patched = owner()
        patched._vdn_partitioned_attention_provider_api = 1
        return patched

    monkeypatch.setattr(fixture, "_vdn_owner", native_owner)
    wrapper = transform.partitioned_diffusion_wrapper
    split = native._uniform_segments
    scans = []

    def counted(segments):
        scans.extend(row.numel() for _, _, row in segments if torch.is_tensor(row) and row.ndim == 1)
        return split(segments)

    monkeypatch.setattr(native, "_uniform_segments", counted)

    def sparse_wrapper(executor, x, timestep, context, transformer_options=None, **kwargs):
        patch = _Patch()
        blocks = {
            ("double_block", i): bsa.make_h3_block_patch(block, i, patch)
            for i, block in enumerate(executor.class_obj.blocks)
        }
        local = {**transformer_options, "patches_replace": {"dit": blocks}}
        return wrapper(executor, x, timestep, context, local, **kwargs)

    monkeypatch.setattr(transform, "partitioned_diffusion_wrapper", sparse_wrapper)
    options = dict(
        spatial_stage_control=fixture.PARTITIONED_SPATIAL_STAGE_UNIFORM_SOURCE,
        extra_transformer_options={SOL_RUNTIME_KEY: None},
        protected_audio_ticks=5,
    )
    optimized = fixture._harness(monkeypatch, **options)
    assert optimized.metrics.counters["partitioned_scalar_modulation_blocks"] > 0
    fast_scans = len(scans)
    scans.clear()
    modulation = transform._block_modulation

    def uncached(cache, start, previous, original, producer):
        return modulation(cache, start, previous, original, None)

    monkeypatch.setattr(transform, "_block_modulation", uncached)
    baseline = fixture._harness(monkeypatch, **options)
    assert fast_scans < len(scans)
    assert torch.equal(optimized.result, baseline.result)
    for a, b in zip(optimized.calls, baseline.calls, strict=True):
        assert torch.equal(a["sigmas"], b["sigmas"])
        assert torch.equal(a["mask"], b["mask"])


def test_sparse_eligibility_snapshot_is_forward_local_and_never_reaches_model():
    from h3_flow_regenerate.partitioned_transformer import _sparse_eligibility_options

    class DeviceSigma(torch.Tensor):
        @property
        def is_cuda(self):
            return True

        def cpu(self):
            return self.as_subclass(torch.Tensor).clone()

    source = DeviceSigma([0.75])
    options = {"sigmas": source}
    cache = {"scalar_runs": ((0, 3, 0),)}
    for _ in range(50):
        selection = _sparse_eligibility_options(cache, options)
        assert selection["sigmas"] is not source
        assert float(selection["sigmas"][0]) == 0.75
        wrapped = partitioned_block_extra({"original_block": lambda args: args}, model_options=options)
        assert wrapped["original_block"]({"transformer_options": selection})["transformer_options"] is options
    assert cache["sigma_reads"] == 1
    changed = {"sigmas": DeviceSigma([0.5])}
    assert float(_sparse_eligibility_options(cache, changed)["sigmas"][0]) == 0.5
    assert cache["sigma_reads"] == 2
    cache.clear()
    assert _sparse_eligibility_options(cache, options) is options
    assert options["sigmas"] is source
