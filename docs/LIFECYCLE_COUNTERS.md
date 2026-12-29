# Reading prediction costs

With H3_LIFECYCLE_TRACE enabled, Linux node, sampler, decode and prediction spans include cumulative host_start and host_end counters. Subtract endpoints within one process. Compare thread counters only on the same thread. Minor faults count events, including first touches. Input blocks and process CPU time include unrelated threads. Nested spans overlap.

Compare sampling.masked_step with its sampling.prediction and sampling.model children. The intervals between steps include solver work and callbacks. sampling.progress covers progress delivery only. vae.frame_write measures submission and any wait for a previous copy.

Prediction fields count calls to the chunked sparse producer and the fused H3 MLP method. sparse_cold counts calls with explicitly missing keyword kmean on the Core producer path. Sparse timing includes QKV projection and calibration. MLP timing includes normalization, projections, adapters and residual work. These are inclusive current-stream intervals, including stalls. Only compare milliseconds when the corresponding _timed and _calls counts agree. Events are bounded to 256 pairs per prediction, skipped during stream capture and queried without waiting. Missing timings are unknown. Missing hooks or compiled execution can prevent observation.

The weights.reader event reports the selected implementation, eligible byte count and open direct descriptors. These are capabilities, not physical disk traffic. The prediction field aimdo_enabled records the Core memory manager setting independent of the VDN compiler guard.

When ModelPreviewOverrideKJ is registered, supported versions expose preview.decode, preview.resize, preview.mp4 and preview.webp. Decode runs in the sampler callback. Resizing and encoding may run on another thread during the following prediction. Check thread IDs and overlapping intervals before attributing process faults. Input bytes describe the tensor entering resize. No frame data is recorded.
