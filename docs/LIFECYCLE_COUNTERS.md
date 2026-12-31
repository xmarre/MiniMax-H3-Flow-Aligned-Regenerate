# Reading prediction costs

With H3_LIFECYCLE_TRACE enabled, Linux node, sampler, decode and prediction spans include cumulative host_start and host_end counters. Subtract endpoints within one process. Compare thread counters only on the same thread. Minor faults count events, including first touches. Input blocks and process CPU time include unrelated threads. Nested spans overlap.

Compare sampling.masked_step with its sampling.prediction and sampling.model children. The intervals between steps include solver work and callbacks. sampling.progress covers progress delivery only. vae.frame_write measures submission and any wait for a previous copy. vae.frame_copy measures the asynchronous worker including stream waits and transfers. Its optional vae.prepare_pages child measures CPU destination preparation. Compare thread_minor and thread_cpu_s deltas inside and outside that child. Worker spans overlap decode and must not be added to decode time.

Prediction fields count calls to the chunked sparse producer and the fused H3 MLP method. sparse_cold counts calls with explicitly missing keyword kmean on the Core producer path. Sparse timing includes QKV projection and calibration. MLP timing includes normalization, projections, adapters and residual work. These are inclusive current-stream intervals, including stalls. Only compare milliseconds when the corresponding _timed and _calls counts agree. Events are bounded to 256 pairs per prediction, skipped during stream capture and queried without waiting. Missing timings are unknown. Missing hooks or compiled execution can prevent observation.

The weights.reader event reports the selected implementation, eligible byte count and open direct descriptors. These are capabilities, not physical disk traffic. The prediction field aimdo_enabled records the Core memory manager setting independent of the VDN compiler guard.

When ModelPreviewOverrideKJ is registered, supported versions expose preview.decode, preview.resize, preview.mp4 and preview.webp. Decode runs in the sampler callback. Resizing and encoding may run on another thread during the following prediction. Check thread IDs and overlapping intervals before attributing process faults. Input bytes describe the tensor entering resize. No frame data is recorded.

For Spark call ordinals 1, 25 and 50 within each prediction, qkv measures the lazy projection iterator (including adapter hooks and any row gather) and order measures key grouping from staged carriers when the CUDA backend is available. Both intervals are nested in sparse. At the same MLP ordinals fc2 measures SwiGLU linear dispatch including activation preparation and any fused residual. These samples are inclusive and do not isolate GEMM. Compare each *_timed with *_calls before interpreting *_ms. Missing methods produce no counters. The 256 completed or pending pairs per prediction share one budget. No event wait is added.

## Memory at model calls

Each flow.model_call point includes memory_end when CUDA statistics are available. The peak values cover the interval since the last reset. Model calls do not reset them. Compare successive num_alloc_retries, num_ooms and num_sync_all_streams counters on the same device. active_bytes.all.current includes pending frees. inactive_split_bytes.all.current describes split allocator blocks and can be unavailable or uninformative with some allocator backends. Driver free bytes do not measure Windows shared GPU memory.

On sampling.prediction, sparse_N_allocated and mlp_N_allocated sample current-device allocated bytes at entry to component calls 1, 25 and 50. The call ordinal identifies a block only when every block uses that component exactly once. spectrum_history_bytes and spectrum_history_points describe the active Spectrum prediction history at prediction return, when accessible. This excludes other lanes, temporary workspaces and any separate replay archive. Missing values are unknown. History on the CPU also counts toward these bytes.

At the same component ordinals, _reserved, _inactive_split_bytes and _driver_free sample allocator and current-device driver state. Samples are sequential and can include unrelated work. Detailed allocator counters are limited to these ordinals and Flow model-call and stage boundaries.

Spectrum fields ending in _entry are captured before prediction. Unsuffixed values are captured on return or exception, potentially before solver finalization. Compare the next entry to see committed changes. spectrum_history_device identifies the active history device, while spectrum_history_storage and spectrum_offline_smoothing_replay describe configuration. spectrum_offline_phase reports the active phase. spectrum_opaque_points counts logical anchors and spectrum_backend_opaque_actual_calls counts forced actual calls. spectrum_offline_archive_bytes and spectrum_offline_archive_storage describe the live replay archive separately. These values can overlap other counters. A missing field indicates unavailable instrumentation.

continuation_forecasting records an explicitly supplied Flow policy from the guider transformer options. An absent value does not establish a policy.

For Spectrum, spectrum_model_aware_mode and spectrum_model_aware_active distinguish a selected mode from an active profile. spectrum_effective_tail is the configured or sampler-required minimum actual tail before stage filtering. spectrum_separate_stage_histories and spectrum_residual_experiment identify alternate history consumers. spectrum_terminal_releases and spectrum_terminal_released_bytes count terminal history retirements and their logical payload bytes within the run. Snapshots and allocator caching can keep storage alive after retirement. Compare changes between samples instead of adding these cumulative counters.

### Timing consistency

Prompt, guider and prediction spans record system time at both boundaries alongside the performance counter. The report flags differences larger than both 100 ms and 1% of the span. It also checks whether a single thread accumulated more CPU time than elapsed by that margin, including on earlier traces with Linux thread counters. Process CPU time can exceed elapsed time during parallel work and is excluded.

System time can jump. A warning identifies inconsistent measurements and cannot identify the correct clock. Durations remain unadjusted. Compare matching span boundaries because file timestamps include idle time before execution.

## Sparse call and adapter attribution

Each prediction can compare the configured NVML index against the current CUDA device by UUID. Use device samples for attribution only when the devices agree. A missing match is unknown. Model spans include allocator and CUDA counters at both endpoints. Sparse calls 1, 25 and 50 include host timestamps in performance-counter nanoseconds. The longest host call and the longest completed CUDA event each have their own ordinal. They may differ because submission is asynchronous. CUDA intervals can include a queue running dry.

The bounded `adapter_calls` map records completed operations by path, output width and dtype. It includes call count, largest observed result shape and bytes, and available scalar scale ranges. LowRank reports the combined alpha/rank and multiplier. LoRA and LoKr report the multiplier. VDN distinguishes output reuse from a separate functional result. The wrapped suffix indicates an instance forward override. It does not identify its owner. Counts include projection slices and repeated calls. They do not measure unique adapters or allocation peaks. Additional calls beyond 48 distinct groups increment `adapter_overflow_calls`.
