# Train a LoRA adapter from traces

The `experiential-recipes` Helm chart runs one Miles trainer and one SGLang inference engine on a node with two NVIDIA GPUs. The chart pins the CUDA image for Miles v0.2.0 and installs the recipe code from a small matching image. The gateway installation does not need CUDA, Ray, or Megatron. Allocate a persistent single-writer block volume for the model and run state. The trainer binds the run directory to its Kubernetes node and takes an exclusive coordination lock. A recreated pod on that node can resume. Moving a run to another node requires fencing the old writer, restoring a verified checkpoint and following the host-binding recovery instructions reported by the lock.

Maintainers publish the chart and its matching recipe image by tagging a merged commit with `v<chart-version>-rl-recipes`. The release workflow verifies that the protected tag matches both versions in `Chart.yaml`, then records the published image digest in the packaged chart.

## Choose a dataset

For **SDPO**, save one JSON object per line. The student sees the original messages and samples a fresh answer. An exponential-moving-average teacher sees the same messages plus the historical answer and its feedback. Both score the student's exact sampled token IDs. The student minimizes token-mean Jensen-Shannon divergence on its top 100 tokens plus a tail bucket.

```json
{"example_id":"addition-1","student_messages":[{"role":"user","content":"What is 8 plus 7?"}],"previous_response":"14","feedback":"Count both terms. The sum is 15."}
```

For **DAPO**, each row represents independent attempts at one task. Record the shared prompt token IDs, continuation IDs, behavior log probabilities, tool/observation masks, model snapshot and verifier rewards. A text transcript alone cannot supply these values. The following abbreviated example uses two attempts, so set `group_size: 2` for this layout.

```json
{"example_id":"task-1","model_revision":"c202236235762e1c871ad0ccb60c8ee5ba337b9a","prompt_ids":[101,102],"attempts":[{"tokens":[12,10],"logprobs":[-0.6,-0.1],"loss_mask":[1,1],"reward":1.0},{"tokens":[14,11],"logprobs":[-0.7,0.0],"loss_mask":[1,0],"reward":0.0}]}
```

DAPO removes groups with constant shaped rewards before batching, standardizes each group's rewards, and scores the stored actions under the current trainer. It uses asymmetric PPO clipping (0.8 to 1.28), a behavior importance ratio capped at 2 and a token-mean loss. Mask tool observations with zero and keep a zero placeholder in their probability positions. Each attempt must retain at least one sampled token. Set an output budget appropriate to the traces because DAPO uses it to shape overlong attempts.

## Run the job

Place the JSONL on the claim at `/data/train.jsonl`. Save the following values as `train.yaml`. Substitute the SHA-256 of the exact file bytes. The example downloads the public Qwen3.5-9B snapshot on first use. Choose an unused output directory for each run.

```yaml
dataClaim: training-data
config:
  recipe: sdpo
  model_revision: c202236235762e1c871ad0ccb60c8ee5ba337b9a
  model_path: /data/hf/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a
  dataset_path: /data/train.jsonl
  dataset_sha256: "REPLACE_WITH_FILE_SHA256"
  output_dir: /data/runs/first
  optimizer_steps: 4
  warmup_steps: 1
  batch_size: 4
  max_student_input_tokens: 1024
  max_teacher_input_tokens: 2048
  max_output_tokens: 128
  checkpoint_interval: 1
```

```sh
helm install first oci://ghcr.io/experientiallabs/experiential/charts/experiential-recipes \
  --version 0.1.0 -f train.yaml
kubectl logs -f job/first-recipes -c trainer
```

For DAPO, supply the grouped trace file and set `config.recipe: dapo`. The batch size counts attempts and must be divisible by the group size. The dataset must supply at least a batch of informative groups. For SDPO, a seeded permutation selects rows each epoch. Both recipes save the adapter and optimizer on the claim. SDPO also saves the teacher. After an interruption, install with a new Helm release name, the same values and `--set resume=true`. The worker finds the most recent complete checkpoint and verifies the data and run identity before continuing.

To inspect the native command and configuration digest locally, pass the configuration object as JSON to `python -m exp.optimize.model.rl.run --config run.json`. The chart invokes the worker with `--launch`. The reference configuration targets text training on a single model with BF16 and LoRA, using one GPU for each role. Longer contexts and larger batches require measuring memory fit for the chosen hardware.
