from __future__ import annotations

import asyncio
import gc
import json
import types

import pytest

from h3_flow_regenerate import lifecycle_trace as lt
from h3_flow_regenerate.lifecycle_report import analyze_trace, format_report
from h3_flow_regenerate.metrics import H3FlowMetrics

GIB = 1 << 30


class FakeClock:
    def __init__(self) -> None:
        self.ns = 1_000_000_000

    def __call__(self) -> int:
        return self.ns

    def advance(self, seconds: float) -> None:
        self.ns += int(seconds * 1e9)


class Patcher:
    def __init__(self, name: str, size: int, loaded: int = 0) -> None:
        self.model = type(name, (), {})()
        self.size = size
        self.loaded = loaded

    def loaded_size(self) -> int:
        return self.loaded

    def model_size(self) -> int:
        return self.size


def _fake_comfy(clock: FakeClock):
    mm = types.ModuleType("comfy.model_management")
    mm.current_loaded_models = []

    class LoadedModel:
        def __init__(self, patcher):
            self.model = patcher

        def model_load(self, lowvram_model_memory=0, force_patch_weights=False):
            clock.advance(2.0)
            self.model.loaded = self.model.size
            return self.model.model

        def model_unload(self, memory_to_free=None, unpatch_weights=True):
            clock.advance(1.5)
            self.model.loaded = max(0, self.model.loaded - int(memory_to_free))
            return self.model.loaded == 0

        def model_use_more_vram(self, extra_memory, force_patch_weights=False):
            return 0

    def free_memory(memory_required, device, keep_loaded=(), for_dynamic=False, pins_required=0, ram_required=0):
        unloaded = []
        for loaded in list(mm.current_loaded_models) if memory_required > 0 else ():
            if loaded.model_unload(memory_to_free=memory_required):
                mm.current_loaded_models.remove(loaded)
                unloaded.append(loaded)
        mm.soft_empty_cache()
        return unloaded

    def load_models_gpu(
        models, memory_required=0, force_patch_weights=False, minimum_memory_required=None, force_full_load=False
    ):
        mm.free_memory(memory_required, "cuda:0")
        for patcher in models:
            loaded = LoadedModel(patcher)
            loaded.model_load()
            mm.current_loaded_models.append(loaded)

    def soft_empty_cache(force=False):
        clock.advance(0.25)

    mm.LoadedModel = LoadedModel
    mm.free_memory = free_memory
    mm.load_models_gpu = load_models_gpu
    mm.soft_empty_cache = soft_empty_cache

    sd = types.ModuleType("comfy.sd")

    class CLIP:
        def __init__(self, patcher):
            self.patcher = patcher

        def encode_from_tokens(self, tokens, return_pooled=False, return_dict=False):
            mm.load_models_gpu([self.patcher])
            clock.advance(3.0)
            return ("cond", tokens)

    class VAE:
        def decode(self, samples_in, vae_options=None):
            clock.advance(4.0)
            return samples_in

    sd.CLIP = CLIP
    sd.VAE = VAE

    samplers = types.ModuleType("comfy.samplers")

    class CFGGuider:
        def __init__(self, patcher):
            self.patcher = patcher

        def sample(
            self, noise, latent_image, sampler, sigmas, denoise_mask=None, callback=None, disable_pbar=False, seed=None
        ):
            mm.free_memory(GIB, "cuda:0")
            mm.load_models_gpu([self.patcher])
            clock.advance(10.0)
            return latent_image

    samplers.CFGGuider = CFGGuider

    execution = types.ModuleType("execution")
    behaviour = {}

    async def execute(
        server,
        dynprompt,
        caches,
        current_item,
        extra_data,
        executed,
        prompt_id,
        execution_list,
        pending_subgraph_results,
        pending_async_nodes,
        ui_outputs,
    ):
        behaviour[current_item]()
        return (types.SimpleNamespace(name="SUCCESS"), None, None)

    class DynPrompt:
        def __init__(self, classes):
            self.classes = classes

        def get_node(self, node_id):
            return {"class_type": self.classes[node_id]}

    class PromptExecutor:
        async def execute_async(self, prompt, prompt_id, extra_data=None, execute_outputs=()):
            dynprompt = DynPrompt({node: spec[0] for node, spec in prompt.items()})
            for node in prompt:
                clock.advance(0.5)
                await execution.execute(None, dynprompt, None, node, {}, set(), prompt_id, None, {}, {}, {})

    execution.execute = execute
    execution.PromptExecutor = PromptExecutor
    execution.behaviour = behaviour
    return {"comfy.model_management": mm, "comfy.sd": sd, "comfy.samplers": samplers, "execution": execution}


def _probe_factory(clock):
    def probe():
        return {
            "allocated": 10 * GIB,
            "reserved": 12 * GIB,
            "peak_allocated": 20 * GIB,
            "peak_reserved": 24 * GIB,
            "driver_free": 30 * GIB,
            "stream_idle": True,
        }

    return probe


def _run_prompt(tmp_path):
    clock = FakeClock()
    modules = _fake_comfy(clock)
    trace = lt.LifecycleTrace(clock=clock, memory_probe=_probe_factory(clock), reset_peaks=lambda: True)
    hooks = lt.ComfyLifecycleHooks(trace, lambda: tmp_path)
    originals = {
        "load": modules["comfy.model_management"].load_models_gpu,
        "unload": modules["comfy.model_management"].LoadedModel.model_unload,
        "execute": modules["execution"].execute,
    }
    hooks.install(modules)
    sd, samplers, execution = modules["comfy.sd"], modules["comfy.samplers"], modules["execution"]
    text_encoder = Patcher("QwenTE", 26 * GIB)
    diffusion = Patcher("H3Model", 20 * GIB)
    clip = sd.CLIP(text_encoder)
    execution.behaviour.update(
        {
            "1": lambda: clip.encode_from_tokens(["chunk-1"]),
            "2": lambda: samplers.CFGGuider(diffusion).sample(None, "latent", None, None),
            "3": lambda: sd.VAE().decode("latent"),
        }
    )
    prompt = {"1": ("TextEncode",), "2": ("Sampler",), "3": ("VAEDecode",)}
    asyncio.run(execution.PromptExecutor().execute_async(prompt, "p-1"))
    return hooks, modules, originals, clock


def test_trace_accounts_prompt_wall_without_double_counting(tmp_path):
    hooks, modules, originals, _clock = _run_prompt(tmp_path)
    try:
        assert len(hooks.written) == 1
        trace = json.loads(hooks.written[0].read_text(encoding="utf-8"))
        summary = analyze_trace(trace)
        assert trace["schema"] == lt.TRACE_SCHEMA
        assert summary["wall_s"] == pytest.approx(24.75)
        assert sum(summary["exclusive_by_subsystem_s"].values()) == pytest.approx(summary["wall_s"])
        exclusive = summary["exclusive_by_subsystem_s"]
        assert exclusive["between_nodes"] == pytest.approx(1.5)
        assert exclusive["text_encoder"] == pytest.approx(3.0)
        assert exclusive["vae"] == pytest.approx(4.0)
        assert exclusive["sampler"] == pytest.approx(10.0)
        assert exclusive["model_residency"] == pytest.approx(2.0 + 1.5 + 2.0)
        assert exclusive["allocator"] == pytest.approx(0.75)

        offloads = [item for item in summary["residency"] if item["event"] == "model.unload"]
        assert offloads == [
            {
                "start_s": pytest.approx(6.25),
                "event": "model.unload",
                "model_class": "QwenTE",
                "moved_mib": 1024.0,
                "seconds": 1.5,
                "gib_per_s": pytest.approx(0.67),
                "fully_unloaded": False,
                "node": "Sampler#2",
                "inside_sampler": True,
            }
        ]
        sampler = summary["samplers"][0]
        assert sampler["seconds"] == pytest.approx(14.0)
        assert sampler["peak_allocated_mib"] == 20480.0
        assert sampler["residency_seconds"] == pytest.approx(4.0)
        report = format_report(summary)
        assert "Sampler#2" in report and "QwenTE" in report
    finally:
        hooks.uninstall()
    mm = modules["comfy.model_management"]
    assert mm.load_models_gpu is originals["load"]
    assert mm.LoadedModel.model_unload is originals["unload"]
    assert modules["execution"].execute is originals["execute"]
    assert hooks.trace.gc_callback not in gc.callbacks


def test_model_load_reports_host_paging_without_changing_execution(monkeypatch, tmp_path):
    clock = FakeClock()
    modules = _fake_comfy(clock)
    snapshots = iter(
        (
            {
                "process_minor_faults": 13,
                "process_major_faults": 5,
                "system_pswpin": 100,
                "system_pswpout": 200,
                "system_pgmajfault": 80,
                "memavailable_kib": 200_000,
            },
            {
                "process_minor_faults": 15,
                "process_major_faults": 8,
                "system_pswpin": 124,
                "system_pswpout": 208,
                "system_pgmajfault": 83,
                "memavailable_kib": 180_000,
            },
        )
    )
    monkeypatch.setattr(lt, "host_pressure_probe", lambda: next(snapshots))
    trace = lt.LifecycleTrace(clock=clock, memory_probe=lambda: None)
    hooks = lt.ComfyLifecycleHooks(trace, lambda: tmp_path)
    hooks.install(modules)
    try:
        patcher = Patcher("QwenTE", 26 * GIB)
        loaded = modules["comfy.model_management"].LoadedModel(patcher)
        assert loaded.model_load() is patcher.model
        receipt = next(span for span in trace.spans if span["name"] == "model.load")
        assert receipt["fields"]["moved_bytes"] == 26 * GIB
        assert receipt["fields"]["host_pressure_delta"] == {
            "process_minor_faults": 2,
            "process_major_faults": 3,
            "system_pswpin": 24,
            "system_pswpout": 8,
            "system_pgmajfault": 3,
        }
        assert receipt["fields"]["host_pressure_before"]["memavailable_kib"] == 200_000
        assert receipt["fields"]["host_pressure_after"]["memavailable_kib"] == 180_000
        summary = analyze_trace(trace.snapshot())
        assert summary["residency"][0]["host_pressure_delta"]["system_pswpin"] == 24
        report = format_report(summary)
        assert "Host paging during model loads" in report
        assert "QwenTE | 2.000 | 3 | 24 | 8 | 200000→180000" in report
    finally:
        hooks.uninstall()


def test_host_paging_probe_failure_does_not_break_model_load(monkeypatch, tmp_path):
    clock = FakeClock()
    modules = _fake_comfy(clock)
    monkeypatch.setattr(lt, "host_pressure_probe", lambda: None)
    trace = lt.LifecycleTrace(clock=clock, memory_probe=lambda: None)
    hooks = lt.ComfyLifecycleHooks(trace, lambda: tmp_path)
    hooks.install(modules)
    try:
        patcher = Patcher("QwenTE", 26 * GIB)
        modules["comfy.model_management"].LoadedModel(patcher).model_load()
        receipt = next(span for span in trace.spans if span["name"] == "model.load")
        assert "host_pressure_delta" not in receipt["fields"]
        assert receipt["fields"]["moved_bytes"] == 26 * GIB
    finally:
        hooks.uninstall()


def test_wrappers_are_transparent_for_results_and_errors(tmp_path):
    clock = FakeClock()
    modules = _fake_comfy(clock)

    def failing_decode(self, samples_in, vae_options=None):
        raise RuntimeError("decode failed")

    modules["comfy.sd"].VAE.decode_tiled = failing_decode
    trace = lt.LifecycleTrace(clock=clock, memory_probe=lambda: None)
    hooks = lt.ComfyLifecycleHooks(trace, lambda: tmp_path)
    hooks.install(modules)
    try:
        vae = modules["comfy.sd"].VAE()
        assert vae.decode("x") == "x"
        with pytest.raises(RuntimeError, match="decode failed"):
            vae.decode_tiled("x")
        errored = [span for span in trace.spans if span["name"] == "vae.decode_tiled"]
        assert errored and errored[0]["error"] == "RuntimeError"
    finally:
        hooks.uninstall()
    assert modules["comfy.sd"].VAE.decode_tiled is failing_decode


def test_install_is_idempotent_and_never_double_wraps(tmp_path):
    clock = FakeClock()
    modules = _fake_comfy(clock)
    hooks = lt.ComfyLifecycleHooks(lt.LifecycleTrace(clock=clock, memory_probe=lambda: None), lambda: tmp_path)
    hooks.install(modules)
    wrapped = modules["comfy.model_management"].free_memory
    second = lt.ComfyLifecycleHooks(lt.LifecycleTrace(clock=clock, memory_probe=lambda: None), lambda: tmp_path)
    second.install(modules)
    try:
        assert modules["comfy.model_management"].free_memory is wrapped
        assert "model_management.free_memory" not in second.installed
    finally:
        second.uninstall()
        hooks.uninstall()


def test_gc_and_flow_events_attach_to_the_enclosing_span(tmp_path):
    clock = FakeClock()
    trace = lt.LifecycleTrace(clock=clock, memory_probe=lambda: None)
    hooks = lt.ComfyLifecycleHooks(trace, lambda: tmp_path)
    gc_was_enabled = gc.isenabled()
    gc.disable()
    hooks.install({})
    try:
        with trace.span("comfy.node", "node", fields={"class_type": "Flow", "node_id": "9"}):
            trace.gc_callback("start", {"generation": 2})
            clock.advance(0.2)
            trace.gc_callback("stop", {"generation": 2, "collected": 7})
            H3FlowMetrics().event("sampler_wall", stage="high", elapsed_s=12.5, payload={"large": [1, 2]})
        node = next(span for span in trace.spans if span["name"] == "comfy.node")
        collected = next(span for span in trace.spans if span["name"] == "python.gc")
        flow = next(span for span in trace.spans if span["name"] == "flow.sampler_wall")
        assert collected["parent"] == node["id"] and collected["fields"]["collected"] == 7
        assert flow["parent"] == node["id"]
        assert flow["fields"] == {"stage": "high", "elapsed_s": 12.5}
        summary = analyze_trace(trace.snapshot())
        assert summary["python_gc"] == {"count": 1, "total_s": 0.2, "max_s": 0.2}
        assert summary["exclusive_by_subsystem_s"]["python_gc"] == pytest.approx(0.2)
    finally:
        hooks.uninstall()
        if gc_was_enabled:
            gc.enable()


def test_nvml_idle_intervals_are_attributed_to_traced_spans():
    clock = FakeClock()
    trace = lt.LifecycleTrace(clock=clock, memory_probe=lambda: None)
    readings = iter([95] * 10 + [0] * 30 + [97] * 10)
    trace.nvml = lt.NvmlSampler(lambda: (next(readings), 0, 300_000, 0, 1800), 0.1, clock)
    with trace.span("comfy.prompt", "prompt"):
        with trace.span("comfy.node", "node", fields={"class_type": "Sampler", "node_id": "1"}):
            for _ in range(10):
                trace.nvml.sample_once()
                clock.advance(0.1)
        with (
            trace.span("comfy.node", "node", fields={"class_type": "TextEncode", "node_id": "2"}),
            trace.span("model.load", "model_residency", fields={"model_class": "QwenTE"}),
        ):
            for _ in range(30):
                trace.nvml.sample_once()
                clock.advance(0.1)
        with trace.span("comfy.node", "node", fields={"class_type": "Sampler", "node_id": "3"}):
            for _ in range(10):
                trace.nvml.sample_once()
                clock.advance(0.1)
    summary = analyze_trace(trace.snapshot(reset=True))
    (idle,) = summary["gpu_idle_intervals"]
    assert idle["seconds"] == pytest.approx(3.0)
    names = {item["name"] for item in idle["covered_by"]}
    assert {"comfy.node", "model.load"} <= names
    assert summary["nvml_prompt"]["idle_fraction"] == pytest.approx(0.6)
    assert not trace.nvml.samples


def test_nvml_sampler_retains_fresh_samples_at_capacity():
    clock = FakeClock()
    readings = iter([10, 20, 30, 40])
    sampler = lt.NvmlSampler(lambda: (next(readings), 0, 300_000, 0, 1800), 0.1, clock, max_samples=2)
    for _ in range(4):
        sampler.sample_once()
        clock.advance(0.1)
    assert sampler.dropped == 2
    assert [s[1] for s in sampler.peek()] == [30, 40]
    assert [s[1] for s in sampler.drain()] == [30, 40]
    assert sampler.peek() == []


def test_span_buffer_is_bounded():
    clock = FakeClock()
    trace = lt.LifecycleTrace(clock=clock, memory_probe=lambda: None, max_spans=3)
    for _ in range(5):
        with trace.span("x", "node"):
            clock.advance(0.01)
    snapshot = trace.snapshot(reset=True)
    assert len(snapshot["spans"]) == 3
    assert snapshot["dropped_spans"] == 2
    assert trace.snapshot()["dropped_spans"] == 0


def test_environment_controls_installation(tmp_path, monkeypatch):
    monkeypatch.setattr(lt, "_ACTIVE", None)
    assert lt.install_from_environment({}) is None
    assert lt.install_from_environment({lt.ENV_TRACE: "0"}) is None
    hooks = lt.install_from_environment({lt.ENV_TRACE: str(tmp_path), lt.ENV_NVML_MS: "0"})
    try:
        assert hooks is not None
        assert lt.install_from_environment({lt.ENV_TRACE: str(tmp_path)}) is hooks
        assert hooks.trace.nvml_status == "disabled"
        with hooks.trace.span("comfy.prompt", "prompt"):
            pass
        path = hooks.flush("abc")
        assert path is not None and path.parent == tmp_path
        assert json.loads(path.read_text(encoding="utf-8"))["prompt_id"] == "abc"
    finally:
        hooks.uninstall()
        monkeypatch.setattr(lt, "_ACTIVE", None)


def test_flow_stage_walls_report_per_stage_peaks_and_residency():
    clock = FakeClock()
    peaks = {"allocated": 50 * GIB}
    resets = []

    def probe():
        return {
            "allocated": 40 * GIB,
            "reserved": 60 * GIB,
            "peak_allocated": peaks["allocated"],
            "peak_reserved": 70 * GIB,
            "driver_free": 9 * GIB,
        }

    def reset():
        resets.append(clock())
        peaks["allocated"] = 0
        return True

    trace = lt.LifecycleTrace(clock=clock, memory_probe=probe, reset_peaks=reset)
    hooks = lt.ComfyLifecycleHooks(trace, lambda: None)
    hooks.install({})
    metrics = H3FlowMetrics()
    try:
        with trace.span("comfy.prompt", "prompt"), trace.span("sampler.cfg_guider_sample", "sampler", reset_peaks=True):
            peaks["allocated"] = 61 * GIB
            clock.advance(10.0)
            metrics.event("low_stage_wall", elapsed_ms=10_000.0)
            with trace.span("model.unload", "model_residency", fields={"model_class": "QwenTE"}):
                clock.advance(2.0)
            peaks["allocated"] = 75 * GIB
            clock.advance(18.0)
            metrics.event("high_stage_wall", elapsed_ms=20_000.0)
        summary = analyze_trace(trace.snapshot())
    finally:
        hooks.uninstall()
    low, high = summary["flow_stages"]
    assert (low["stage"], low["seconds"], low["peak_allocated_mib"]) == ("low_stage_wall", 10.0, 61 * 1024.0)
    assert (high["stage"], high["seconds"], high["peak_allocated_mib"]) == ("high_stage_wall", 20.0, 75 * 1024.0)
    assert high["residency_gc_seconds"] == pytest.approx(2.0)
    assert low["residency_gc_seconds"] == 0.0
    assert len(resets) == 3
    assert "## Flow stages" in format_report(summary)


def test_report_explains_peak_headroom_incommensurability():
    from h3_flow_regenerate.lifecycle_report import format_report

    minimal = {
        "prompt_id": "test",
        "wall_s": 0.0,
        "exclusive_by_subsystem_s": {},
        "nodes": [],
        "samplers": [],
        "flow_stages": [],
        "residency": [],
        "gpu_idle_intervals": [],
        "inter_node_gaps": [],
        "python_gc": {"count": 0, "total_s": 0.0, "max_s": 0.0},
    }
    text = format_report(minimal)
    assert "NOT the free/reclaimable-memory" in text
    assert "do not subtract or compare them directly" in text
    assert "process-wide telemetry" in text


def test_nested_component_wall_does_not_reset_transfer_peak():
    """A learned-upscale component wall cannot split its enclosing transfer."""
    clock = FakeClock()
    peak = {"allocated": 0}
    resets = []

    def probe():
        return {
            "allocated": 50 * GIB,
            "reserved": 60 * GIB,
            "peak_allocated": peak["allocated"],
            "peak_reserved": 60 * GIB,
        }

    def reset():
        resets.append(clock())
        peak["allocated"] = 0
        return True

    trace = lt.LifecycleTrace(clock=clock, memory_probe=probe, reset_peaks=reset)
    hooks = lt.ComfyLifecycleHooks(trace, lambda: None)
    hooks.install({})
    metrics = H3FlowMetrics()
    try:
        with (
            trace.span("comfy.prompt", "prompt"),
            trace.span(
                "sampler.cfg_guider_sample",
                "sampler",
                reset_peaks=True,
            ),
        ):
            peak["allocated"] = 61 * GIB
            clock.advance(10)
            metrics.event("low_stage_wall", elapsed_ms=10_000.0)
            peak["allocated"] = 72 * GIB
            clock.advance(1)
            metrics.event("handoff_learned_upscale_wall", elapsed_ms=1_000.0)
            clock.advance(1)
            metrics.event("handoff_transfer_wall", elapsed_ms=2_000.0)
        snapshot = trace.snapshot()
        summary = analyze_trace(snapshot)
    finally:
        hooks.uninstall()

    assert [stage["stage"] for stage in summary["flow_stages"]] == [
        "low_stage_wall",
        "handoff_transfer_wall",
    ]
    assert summary["flow_stages"][1]["peak_allocated_mib"] == 72 * 1024.0
    assert len(resets) == 3
    assert any(span["name"] == "flow.handoff_learned_upscale_wall" for span in snapshot["spans"])


def test_prediction_scope_and_counter_cleanup(tmp_path, monkeypatch):
    kitchen = types.SimpleNamespace(sol_attn_chunked=lambda *a, **kw: 7)

    class Guider:
        def outer_predict_noise(self, fail=False):
            value = kitchen.sol_attn_chunked(None, 1, 1, None, None, kmean=None)
            if fail:
                raise RuntimeError("cancel")
            return value

    modules = {"comfy.samplers": types.SimpleNamespace(CFGGuider=Guider), "comfy_kitchen": kitchen}
    hooks = lt.ComfyLifecycleHooks(lt.LifecycleTrace(), lambda: tmp_path)
    monkeypatch.setattr(lt, "_torch_cuda", lambda: None)
    original = kitchen.sol_attn_chunked
    hooks.install(modules)
    try:
        with pytest.raises(RuntimeError, match="cancel"):
            Guider().outer_predict_noise(True)
        assert lt._prediction.get() is None
        assert Guider().outer_predict_noise() == 7
        assert kitchen.sol_attn_chunked() == 7
        spans = [s for s in hooks.trace.snapshot()["spans"] if s["name"] == "sampling.prediction"]
        assert len(spans) == 2
        for span in spans:
            assert span["fields"] == {"sparse_calls": 1, "sparse_cold": 1}
            assert "host_start" in span and "host_end" in span
    finally:
        hooks.uninstall()
    assert kitchen.sol_attn_chunked is original


def test_timing_only_counts_completed_pairs():
    class Event:
        def __init__(self, ready):
            self.ready = ready

        def query(self):
            return self.ready

        def elapsed_time(self, other):
            assert self.ready and other.ready
            return 3.25

    fields = {}
    lt._collect_completed(fields, [("mlp", Event(True), Event(False)), ("mlp", Event(True), Event(True))])
    assert fields == {"mlp_ms": 3.25, "mlp_timed": 1, "mlp_pending": 1}


def test_failed_event_queries_are_counted_and_not_retried():
    def fail():
        raise RuntimeError

    fields = {}
    bad = types.SimpleNamespace(query=fail)
    assert lt._collect_completed(fields, [("mlp", bad, bad)]) == []
    assert fields == {"mlp_event_errors": 1}


def test_late_events_are_collected_and_remaining_ones_reported(tmp_path):
    ready = set()

    def event(name):
        return types.SimpleNamespace(query=lambda: name in ready, elapsed_time=lambda end: 2.0)

    hooks = lt.ComfyLifecycleHooks(lt.LifecycleTrace(), lambda: tmp_path)
    with hooks.trace.span("sampling.prediction", "sampling_detail", memory=False) as first:
        hooks._collect(first, [("sparse", event("a"), event("a"), 1), ("sparse", event("b"), event("b"), 2)])
    recorded = hooks.trace.spans[0]["fields"]
    assert recorded == {"sparse_pending": 2}
    ready.add("b")
    second = {}
    hooks._collect(second, [("mlp", event("b"), event("b"), 1)])
    assert second == {"mlp_ms": 2.0, "mlp_timed": 1}
    assert recorded["sparse_pending"] == 1 and recorded["sparse_longest_gpu_call"] == 2
    written = json.loads(hooks.flush("p").read_text())
    assert written["spans"][0]["fields"]["sparse_pending"] == 1
    assert hooks._pending == []
    ready.add("a")
    hooks._collect()
    assert recorded["sparse_pending"] == 1


def _mlp_modules():
    def linear_input_act(layer, x, activation, **kwargs):
        return x

    ops = types.SimpleNamespace(linear_input_act=linear_input_act)

    class MLP:
        def forward(self, x, residual=None):
            return ops.linear_input_act(None, x, "swiglu", residual=residual)

        forward._fuses_residual = forward

    class DiTBlock:
        mlp = MLP()

        def _fused_mlp_residual(self, x):
            self.mlp.forward(x, residual=x)
            return self.mlp.forward(x, residual=x)

    modules = {
        "comfy.samplers": types.SimpleNamespace(CFGGuider=object),
        "comfy.ops": ops,
        "comfy.ldm.minimax.model": types.SimpleNamespace(DiTBlock=DiTBlock, MLP=MLP),
    }
    return modules, DiTBlock, MLP


def test_mlp_counters_cover_fused_and_separate_calls(tmp_path, monkeypatch):
    monkeypatch.setattr(lt, "_torch_cuda", lambda: None)
    modules, DiTBlock, MLP = _mlp_modules()
    original = MLP.forward
    hooks = lt.ComfyLifecycleHooks(lt.LifecycleTrace(), lambda: tmp_path)
    hooks.install(modules)
    try:
        # Core only fuses while the marker names the method that is installed.
        assert MLP.forward is not original and MLP.forward._fuses_residual is MLP.forward
        fields = {}
        token = lt._prediction.set((lt.threading.get_ident(), fields, []))
        try:
            assert DiTBlock()._fused_mlp_residual(3) == 3
            assert fields == {"mlp_calls": 1, "fc2_calls": 2}
            assert MLP().forward(4) == 4
            assert fields == {"mlp_calls": 1, "mlp_forward_calls": 1, "fc2_calls": 3}
            for _ in range(24):
                DiTBlock()._fused_mlp_residual(3)
            # Calls 1 and 25 are sampled. The nested forwards of the others stay covered.
            assert fields == {"mlp_calls": 25, "mlp_forward_calls": 1, "fc2_calls": 5}
        finally:
            lt._prediction.reset(token)
    finally:
        hooks.uninstall()
    assert MLP.forward is original and original._fuses_residual is original


@pytest.mark.parametrize("scope", ["none", "sampled", "unsampled"])
def test_component_wrapper_does_not_extend_input_lifetime(monkeypatch, scope):
    import sys
    import weakref

    if sys.version_info < (3, 12):
        pytest.skip("argument tuples outlive the call")

    class Tensor:
        is_cuda = True
        device = types.SimpleNamespace(index=0)

    event = types.SimpleNamespace(record=lambda stream: None)
    cuda = types.SimpleNamespace(
        current_device=lambda: 0,
        current_stream=lambda: 1,
        is_current_stream_capturing=lambda: False,
        Event=lambda **kwargs: event,
    )
    monkeypatch.setattr(lt, "_torch_cuda", lambda: cuda)
    released = []

    def consume(layer, x, activation, **kwargs):
        ref = weakref.ref(x)
        del x
        released.append(ref() is None)

    consume(None, Tensor(), "swiglu", residual=None)
    events = []
    current = None if scope == "none" else (lt.threading.get_ident(), {}, events)
    prediction = lt._prediction.set(current)
    parent = lt._parent_component.set(("mlp", scope == "sampled"))
    try:
        lt._component("fc2", 1)(consume)(None, Tensor(), "swiglu", residual=None)
    finally:
        lt._parent_component.reset(parent)
        lt._prediction.reset(prediction)
    assert released == [True, True]
    assert len(events) == (scope == "sampled")


def test_reader_receipt_does_not_consume_inputs(tmp_path):
    reader = types.SimpleNamespace(_items=[(55, 128), (74, 512)], _direct_files={"a": None, "b": 3})
    weights = types.SimpleNamespace(weight_reader=lambda tensors: reader)
    hooks = lt.ComfyLifecycleHooks(lt.LifecycleTrace(), lambda: tmp_path)
    hooks.install({"comfy.samplers": types.SimpleNamespace(CFGGuider=object), "comfy.file_weights": weights})
    try:
        tensors = iter([1])
        assert weights.weight_reader(tensors) is reader
        assert next(tensors) == 1
        event = next(s for s in hooks.trace.snapshot()["spans"] if s["name"] == "weights.reader")
        assert event["fields"]["eligible_bytes"] == 640
        assert event["fields"]["direct_handles"] == 1
    finally:
        hooks.uninstall()


def test_late_preview_registration_and_worker_thread(tmp_path):
    import threading

    modules = _fake_comfy(FakeClock())
    hooks = lt.ComfyLifecycleHooks(lt.LifecycleTrace(), lambda: tmp_path)
    hooks.install(modules)
    frames = types.SimpleNamespace(nbytes=77)
    owner = types.SimpleNamespace(
        _frames_to_arrays=lambda data, size: data, _tiny_vae_decode_frames=lambda **kw: frames
    )
    original = owner._frames_to_arrays
    modules["nodes"] = types.SimpleNamespace(
        NODE_CLASS_MAPPINGS={"ModelPreviewOverrideKJ": type("Node", (), {"__module__": "preview_module"})}
    )
    modules["preview_module"] = owner
    try:
        # Sampling can be interrupted before any model calls.
        guider = modules["comfy.samplers"].CFGGuider
        with pytest.raises(TypeError):
            guider.sample()
        assert owner._tiny_vae_decode_frames(max_frames=24) is frames
        worker = threading.Thread(target=owner._frames_to_arrays, args=(frames, 1024))
        worker.start()
        worker.join()
        spans = [s for s in hooks.trace.snapshot()["spans"] if s["subsystem"] == "preview"]
        assert [s["fields"] for s in spans] == [{"requested_frames": 24}, {"input_bytes": 77}]
        assert spans[0]["thread"] != spans[1]["thread"]
    finally:
        hooks.uninstall()
    assert owner._frames_to_arrays is original


def test_sampled_chunks_keep_factory_lazy_and_count_only_yields(monkeypatch):
    monkeypatch.setattr(lt, "_torch_cuda", lambda: None)
    fields = {}
    calls = []

    def chunks():
        calls.append(1)
        yield 2
        yield 3

    def consume(factory, *args, **kwargs):
        assert not calls
        assert lt._component("order", 0)(sum)([4]) == 4
        return list(factory())

    token = lt._prediction.set((lt.threading.get_ident(), fields, []))
    try:
        assert lt._component("sparse")(consume)(chunks, 2, 1, None, None, key_order_from=0) == [2, 3]
        assert fields == {"sparse_calls": 1, "qkv_calls": 2, "order_calls": 1}
        assert lt._component("order", 0)(sum)([4]) == 4
        fields["sparse_calls"] = 2
        assert lt._component("order", 0)(sum)([5]) == 5
        assert fields["order_calls"] == 1
    finally:
        lt._prediction.reset(token)


def test_detail_budget_preserves_outer_timings(monkeypatch):
    event = types.SimpleNamespace(record=lambda stream: None)
    cuda = types.SimpleNamespace(
        current_device=lambda: 0,
        current_stream=lambda: 1,
        is_current_stream_capturing=lambda: False,
        Event=lambda **kwargs: event,
    )
    monkeypatch.setattr(lt, "_torch_cuda", lambda: cuda)
    tensor = types.SimpleNamespace(is_cuda=True, device=types.SimpleNamespace(index=0))
    fields, events = {}, []
    token = lt._prediction.set((lt.threading.get_ident(), fields, events))
    try:

        def consume(factory, *args, **kwargs):
            return sum(factory())

        sparse = lt._component("sparse")(consume)
        mlp = lt._component("mlp_forward")(lambda *args: None)
        for _ in range(50):
            assert sparse(lambda: iter(range(60)), 60, 1, tensor, None, key_order_from=0) == 1770
            mlp(None, tensor)
            mlp(None, tensor)
        assert fields["qkv_calls"] == 180
        assert fields["detail_pairs"] == 150
        labels = [item[0] for item in events]
        assert labels.count("sparse") == 50 and labels.count("mlp_forward") == 100
        assert len(events) == 300
        assert lt._parent_component.get() is None
    finally:
        lt._prediction.reset(token)


def test_call_snapshot_preserves_stage_peaks_and_partial_allocator_stats(monkeypatch):
    cuda = types.SimpleNamespace(
        memory_stats=lambda: {"num_alloc_retries": 3, "inactive_split_bytes.all.current": 123},
        mem_get_info=lambda: (100, 200),
    )
    monkeypatch.setattr(lt, "_torch_cuda", lambda: cuda)
    assert "num_alloc_retries" not in lt.cuda_memory_probe()
    resets = []
    trace = lt.LifecycleTrace(clock=FakeClock(), reset_peaks=lambda: resets.append(True))
    hooks = lt.ComfyLifecycleHooks(trace, lambda: None)
    hooks.install({})
    try:
        H3FlowMetrics().event("model_call", stage="low", actual=True)
    finally:
        hooks.uninstall()
    point = next(s for s in trace.spans if s["name"] == "flow.model_call")
    assert point["memory_end"]["num_alloc_retries"] == 3
    assert point["memory_end"]["inactive_split_bytes.all.current"] == 123
    assert point["memory_end"]["driver_free"] == 100
    assert "num_ooms" not in point["memory_end"]
    assert not resets


def test_prediction_history_and_sampled_allocations(tmp_path, monkeypatch):
    kitchen = types.SimpleNamespace(sol_attn_chunked=lambda *a, **kw: 7)
    cuda = types.SimpleNamespace(
        is_current_stream_capturing=lambda: False,
        memory_allocated=lambda: 456,
        memory_reserved=lambda: 789,
        mem_get_info=lambda: (321, 1000),
        memory_stats=lambda: {"inactive_split_bytes.all.current": 17},
    )
    monkeypatch.setattr(lt, "_torch_cuda", lambda: cuda)

    class Guider:
        runtime = types.SimpleNamespace(
            prediction_history_tensor_bytes=456,
            prediction_history_length=3,
            prediction_history_device="cuda:1",
            _backend_history=types.SimpleNamespace(opaque_points=2),
            stats=types.SimpleNamespace(
                backend_opaque_actual_calls=4, terminal_history_releases=1, terminal_history_released_bytes=456
            ),
            config=types.SimpleNamespace(model_aware_mode="full", tail_actual_steps=1),
            _run=types.SimpleNamespace(min_tail_actual_steps=2, separate_stage_histories=False),
            offline_archive=types.SimpleNamespace(tensor_bytes=50, history_storage="system_ram"),
        )

        def __init__(self):
            self.model_options = {
                "spectrum_h3_binding": types.SimpleNamespace(runtime=self.runtime),
                "transformer_options": {"h3_flow_continuation_forecasting_v1": "off"},
            }

        def outer_predict_noise(self):
            self.runtime.prediction_history_tensor_bytes = 123
            self.runtime.prediction_history_length = 2
            self.runtime.prediction_history_device = "cpu"
            self.runtime.offline_archive = None
            for _ in range(50):
                kitchen.sol_attn_chunked(None, 1, 1, None, None)

    modules = {"comfy.samplers": types.SimpleNamespace(CFGGuider=Guider), "comfy_kitchen": kitchen}
    hooks = lt.ComfyLifecycleHooks(lt.LifecycleTrace(), lambda: tmp_path)
    hooks.install(modules)
    try:
        Guider().outer_predict_noise()
        fields = next(s["fields"] for s in hooks.trace.spans if s["name"] == "sampling.prediction")
        assert fields["continuation_forecasting_entry"] == "off"
        assert fields["spectrum_model_aware_mode"] == "full"
        assert fields["spectrum_effective_tail"] == 2
        assert fields["spectrum_separate_stage_histories"] is False
        assert fields["spectrum_terminal_releases"] == 1
        assert fields["spectrum_terminal_released_bytes"] == 456
        assert "spectrum_residual_experiment" not in fields
        assert fields["spectrum_history_bytes_entry"] == 456
        assert fields["spectrum_history_device_entry"] == "cuda:1"
        assert fields["spectrum_history_device"] == "cpu"
        assert fields["spectrum_opaque_points"] == 2
        assert fields["spectrum_backend_opaque_actual_calls"] == 4
        assert fields["spectrum_offline_archive_bytes_entry"] == 50
        assert fields["spectrum_offline_archive_bytes"] == 0
        assert fields["sparse_25_reserved"] == 789
        assert fields["sparse_50_inactive_split_bytes"] == 17
        assert fields["sparse_1_driver_free"] == 321
        assert fields["spectrum_history_bytes"] == 123
        assert fields["spectrum_history_points"] == 2
        assert [fields[f"sparse_{n}_allocated"] for n in (1, 25, 50)] == [456] * 3
        assert "sparse_2_allocated" not in fields
    finally:
        hooks.uninstall()


@pytest.mark.parametrize("offset", [-3, 0, 3])
def test_clock_comparison_excludes_idle_time_and_keeps_elapsed(offset):
    clock, wall = FakeClock(), FakeClock()
    trace = lt.LifecycleTrace(clock=clock, wall_clock=wall, memory_probe=lambda: {})
    wall.advance(90)
    with trace.span("comfy.prompt", "prompt"):
        clock.advance(10)
        wall.advance(10 + offset)
    summary = analyze_trace(trace.snapshot())
    assert summary["wall_s"] == 10
    assert ("Timing unreliable" in format_report(summary)) == bool(offset)


def test_legacy_sampler_detects_thread_time_excess_only():
    clock = FakeClock()
    trace = lt.LifecycleTrace(clock=clock, memory_probe=lambda: {})
    with trace.span("sampler.cfg_guider_sample", "sampler"):
        clock.advance(100)
    span = trace.spans[0]
    del span["wall_start_ns"], span["wall_end_ns"]
    span["host_start"] = {"thread_cpu_s": 3, "cpu_s": 3}
    span["host_end"] = {"thread_cpu_s": 103, "cpu_s": 500}
    assert not analyze_trace(trace.snapshot())["timing_warnings"]
    span["host_end"]["thread_cpu_s"] += 5
    assert "thread CPU exceeds elapsed time by 5.000 s" in format_report(analyze_trace(trace.snapshot()))


def test_frame_worker_spans_and_restoration(tmp_path):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    class FrameWriter:
        def _prepare_pages(self):
            return 17

        def _copy_on_stream(self):
            return self._prepare_pages()

    original = FrameWriter._copy_on_stream
    hooks = lt.ComfyLifecycleHooks(lt.LifecycleTrace(), lambda: tmp_path)
    hooks.install(
        {
            "comfy.samplers": types.SimpleNamespace(CFGGuider=object),
            "comfy.ldm.minimax.vae": types.SimpleNamespace(FrameWriter=FrameWriter),
        }
    )
    try:
        with ThreadPoolExecutor(1) as pool:
            assert pool.submit(FrameWriter()._copy_on_stream).result() == 17
        spans = {s["name"]: s for s in hooks.trace.spans}
        worker = spans["vae.frame_copy"]
        pages = spans["vae.prepare_pages"]
        assert worker["thread"] == pages["thread"] != threading.get_ident()
        assert pages["parent"] == worker["id"]
        assert "host_start" in worker and "host_end" in pages
    finally:
        hooks.uninstall()
    assert FrameWriter._copy_on_stream is original


def test_adapter_counts_are_scoped_and_do_not_hold_outputs(tmp_path):
    import weakref

    import torch

    class Term:
        scale = -0.5

        def add_(self, output):
            return output

    class Vdn:
        def _apply(self, module, x, output):
            return output.clone()

    class Guider:
        def sample(self):
            return self.outer_predict_noise()

        def outer_predict_noise(self):
            module = types.SimpleNamespace(forward=True)
            out = torch.ones(3, 5)
            assert Term().add_(out) is out
            Vdn()._apply(module, out, output=out)
            return weakref.ref(Vdn()._apply(module, out, out))

    modules = {
        "comfy.samplers": types.SimpleNamespace(CFGGuider=Guider),
        "comfy.weight_adapter.bypass": types.SimpleNamespace(LowRank=Term),
    }
    hooks = lt.ComfyLifecycleHooks(lt.LifecycleTrace(), lambda: tmp_path)
    original = Term.add_, Vdn._apply
    hooks.install(modules)
    modules["vdn_h3.apply"] = types.SimpleNamespace(_PostForwardLoRA=Vdn)
    try:
        for _ in range(2):
            assert Guider().sample()() is None
        predictions = [s for s in hooks.trace.spans if s["name"] == "sampling.prediction"]
        assert len(predictions) == 2
        for span in predictions:
            groups = span["fields"]["adapter_calls"]
            assert groups["low_rank/5/torch.float32"]["min_scale"] == -0.5
            assert groups["vdn_functional_wrapped/5/torch.float32"] == {"calls": 2, "max_bytes": 60, "shape": [3, 5]}
    finally:
        hooks.uninstall()
    assert (Term.add_, Vdn._apply) == original


def test_slowest_completed_sparse_event_keeps_original_ordinal():
    event = types.SimpleNamespace(query=lambda: True, elapsed_time=lambda end: end.elapsed)
    first = types.SimpleNamespace(query=lambda: False, elapsed=88)
    second = types.SimpleNamespace(query=lambda: True, elapsed=23)
    fields = {}
    lt._collect_completed(fields, [("sparse", event, first, 1), ("sparse", event, second, 2)])
    assert fields["sparse_longest_gpu_call"] == 2 and fields["sparse_longest_gpu_ms"] == 23


def test_nvml_identity_check_respects_remapped_cuda_ordinal(monkeypatch):
    identifier = "12345678-1234-1234-1234-123456789abc"
    reader = lt.NvmlReader.__new__(lt.NvmlReader)
    reader._handle = None

    def read_uuid(handle, name, size):
        name.value = ("GPU-" + identifier).encode()
        return 0

    reader._lib = types.SimpleNamespace(nvmlDeviceGetUUID=read_uuid)
    cuda = types.SimpleNamespace(
        get_device_properties=lambda i: types.SimpleNamespace(uuid=identifier if i == 1 else "other")
    )
    monkeypatch.setattr(lt, "_torch_cuda", lambda: cuda)
    assert reader.matches_cuda(1)
    assert not reader.matches_cuda(0)
    for form in ("gpu-" + identifier, "GPU-" + identifier.upper()):
        monkeypatch.setattr(cuda, "get_device_properties", lambda i, form=form: types.SimpleNamespace(uuid=form))
        assert reader.matches_cuda(1)


@pytest.mark.parametrize("available", [False, True])
def test_nvml_reader_balances_its_reference(monkeypatch, available):
    references = []
    library = types.SimpleNamespace(
        nvmlInit_v2=lambda: references.append(1) or 0,
        nvmlShutdown=lambda: references.pop() and 0,
        nvmlDeviceGetHandleByIndex_v2=lambda index, handle: 0 if available else 6,
    )
    monkeypatch.setattr(lt, "_load_nvml", lambda: library)
    if available:
        reader = lt.NvmlReader()
        assert references == [1]
        reader.close()
        reader.close()
    else:
        with pytest.raises(OSError, match="unavailable"):
            lt.NvmlReader()
    assert references == []


def test_vdn_observer_is_installed_once_by_concurrent_samplers(tmp_path):
    import threading

    class Vdn:
        def _apply(self, module, x, output):
            return output

    class Guider:
        def sample(self):
            return None

    original = Vdn._apply
    modules = {"comfy.samplers": types.SimpleNamespace(CFGGuider=Guider)}
    hooks = lt.ComfyLifecycleHooks(lt.LifecycleTrace(), lambda: tmp_path)
    hooks.install(modules)
    modules["vdn_h3.apply"] = types.SimpleNamespace(_PostForwardLoRA=Vdn)
    replace, inside, overlaps = hooks._replace, [], []

    def slow(*args):
        overlaps.append(len(inside))
        inside.append(1)
        threading.Event().wait(0.02)
        replace(*args)
        inside.pop()

    hooks._replace = slow
    workers = [threading.Thread(target=Guider().sample) for _ in range(4)]
    try:
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join()
        assert overlaps == [0] * 4
        assert Vdn._apply.__wrapped__ is original
    finally:
        hooks.uninstall()
    assert Vdn._apply is original
