# Trainer settings

Use [the single-GPU classifier](classification.md) as a starting point. Establish the forward, gradient and optimizer behavior in one process before changing precision or device count.

## Multiple GPUs

A Lightning adapter takes a zero-argument `engine_factory`. Define it at module scope or use a picklable `functools.partial`. Lightning calls it during `setup()` after the strategy initializes. Select the local CUDA device before building networks on each worker. Keep model options, tile size, cache source and strictness consistent.

The primary process coordinates plan generation and publication. A worker installation error triggers coordinated rollback. A successful setup proves that all processes can prepare the graph. The task must also synchronize the head and replay gradients exactly once. Validate the update against one device with the same effective batch and loss scaling before relying on multi-device training. The template checks the local device count, which can differ from global world size on several hosts.

## Gradient accumulation

`StreamingClassifier` uses manual optimization. Set `accumulate_grad_batches` on the classifier and leave the Trainer setting at one. With two batches per step, each loss is divided by two and the step follows the second replay. Each image still completes replay before the next forward. Use complete groups because the template schedules steps by batch index and has no final partial-group flush.

## Precision

Start with `precision="32-true"` for the one-step tutorial. The adapter updates the engine device, normalization tensors and execution dtype at the start of training, validation, testing and prediction. A custom subclass should call the corresponding parent hooks. Preparation freezes BatchNorm statistics and affine parameters before tracing. Training the parent preserves that policy. Other normalization layers retain their own trainability.

Treat `"16-mixed"` and `"bf16-mixed"` as independent hardware checks. Confirm the GPU, operator implementation and gradient scaling policy support the chosen dtype. Compare against a CUDA FP64 reference on a small image before diagnosing a seam or changing tolerances.

See the [classification adapter](../modules/classification.md) and [cache ownership](interfaces.md#preparation-and-cache-ownership) for setup details.
