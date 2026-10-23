# DPO execution architecture

The SFT pipeline is an external producer. It supplies a complete Hugging Face
causal LM or LoRA adapter, its base model, and the matching tokenizer/chat template.
RecepBench does not train SFT or interpret an arbitrary training checkpoint format.

## Configuration and process ownership

An experiment owns model/data identities, preference objective, seed, maximum
length, learning rate, and effective batch size. Runtime profiles own device,
precision, strategy, and per-device batch size. `dpo launch` owns only process
creation and delegates to Accelerate; `DPOTrainer` owns DDP and distributed sampling.
There is no second Accelerator or manual DDP wrapper around Trainer.

Accelerate is pinned to 1.10.1. Later releases pass GPU device IDs to CPU/Gloo
barriers; with the locked PyTorch build on an MPS-capable Mac this dispatches the
barrier to unsupported MPS distributed operators. The pinned release uses the
process group's CPU backend, allowing the same stack to run the CPU/DDP tests.

The initial production profiles are `mps`, `cuda-single`, and `cuda-ddp`. `cpu` and
`cpu-ddp` support offline verification. The launcher supports one node. A future
scheduler adapter can invoke this entry point after resource allocation; multi-node
support must add rendezvous and node rank handling rather than starting independent
single-node jobs on each node.

## Data flow

1. Parse conversational JSONL, validate fields, deduplicate, and reject contradictory pairs.
2. Split by canonical prompt identity, or reject overlap in explicit splits.
3. Apply the supplied chat template to check total lengths; exclude overlength pairs.
4. Let TRL tokenize and build completion masks for the DPO objective.
5. Train the policy and evaluate all held-out pairs exactly once.

Repeated prompts with different answer pairs stay in the same split. Similar but
non-identical prompts are not semantically deduplicated. This is an offline,
in-memory dataset pipeline; streaming and large-scale preprocessing are out of scope.

## Policy and original reference

For a full checkpoint, a new LoRA adapter becomes the policy. For an existing
adapter, training continues that adapter without layering a second policy adapter.
Before updates, the initial policy adapter is persisted in `reference/`. TRL creates
a frozen `ref` adapter sharing the immutable base model. On restart or reload,
RecepBench restores `ref` from the persisted original, not from the updated policy.

Checkpoint export saves only the `default` policy adapter. The reference is stored
separately to avoid ambiguity between the root policy and adapter subdirectories
when Transformers reloads a checkpoint. The two small integration hooks are pinned
to TRL 1.16.0: policy-only `_save` and reference restoration after `_load_from_checkpoint`.
Upgrading TRL/Transformers requires rerunning restart and reference invariance tests.

The final artifact is an adapter, tokenizer, and run manifest; it is not a merged
standalone model. The manifest records the required base checkpoint identity.
Full resume requires the original experiment and runtime topology. Warm start
creates a new optimizer/run while retaining the parent policy and original reference.

## Distributed validation and writes

Final validation bypasses a padded distributed sampler: worker `rank` evaluates
indices `rank, rank + world_size, ...` using its unwrapped model. It computes
completion log-probabilities through TRL's patched LM head. Workers reduce loss and
reward sums with the exact pair count, so no padded tail sample is counted twice.
All workers participate in the final reduction; only the main worker writes reports.

Checkpointing uses Trainer's state saving. Run JSON files are replaced atomically.
Base-model identities, tokenizer, original reference, retained data, precision,
effective batch, and world size are recorded to make a run auditable.

## Extending beyond single-node DDP

FSDP2 or another sharding backend must be a separately tested strategy. It needs
appropriate model loading/wrapping, reference handling, sharded resume, and adapter
export. Merely adding a profile name is insufficient. The uneven-rank validation
loop currently assumes a full model replica per worker and must be adapted for
backends whose forward pass requires every rank to participate.

GPU throughput and memory profiling, object-storage staging, scheduler-specific
submission, mixed-precision MPS, generated-answer judging, and SFT training are not
implemented in this version.
