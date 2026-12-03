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
  --version 0.2.0 -f train.yaml
kubectl logs -f job/first-recipes -c trainer
```

For DAPO, supply the grouped trace file and set `config.recipe: dapo`. The batch size counts attempts and must be divisible by the group size. The dataset must supply at least a batch of informative groups. For SDPO, a seeded permutation selects rows each epoch. Both recipes save the adapter and optimizer on the claim. SDPO also saves the teacher. After an interruption, install with a new Helm release name, the same values and `--set resume=true`. The worker finds the most recent complete checkpoint and verifies the data and run identity before continuing.

To inspect the native command and configuration digest locally, pass the configuration object as JSON to `python -m exp.optimize.model.rl.run --config run.json`. Set `expectedConfigSha256` to the displayed digest to enforce the exact configuration at launch. Set `suspend: true` to render a suspended Job or a zero-replica Deployment. The reference configuration targets text training on a single model with BF16 and LoRA, using one GPU for each role. Longer contexts and larger batches require measuring memory fit for the chosen hardware.

## Continual SDPO with Oh My Pi

CLaaS runs the same optimizer and EMA teacher as batch SDPO. One GPU serves Qwen3.5-9B and one trains its adapter. A completed chat request contributes its actual prompt IDs, response IDs, mask, sampling log probabilities and engine weight version. Feedback makes that request eligible for training. The learner samples a complete batch across distinct requests, saves the adapter, optimizer, teacher and replay selection, and then updates the serving engine. New requests use the acknowledged adapter automatically. Training waits when there is insufficient eligible feedback. After the configured number of updates the service continues answering requests.

Use a persistent, POSIX-locking, single-writer volume. Supply an existing Kubernetes Secret whose `token` entry contains one bearer key per line. The following values use the same pinned model snapshot as the batch example.

```yaml
dataClaim: my-run-data
authSecret: my-claas-key
config:
  recipe: claas
  model_revision: c202236235762e1c871ad0ccb60c8ee5ba337b9a
  model_path: /data/hf/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a
  output_dir: /data/runs/claas
  batch_size: 4
  checkpoint_interval: 1
  optimizer_steps: 1000
  warmup_steps: 5
  max_output_tokens: 2048
  live:
    model_alias: claas
    port: 8100
    capacity: 512
    max_reuse: 4
    max_age_steps: 5
    retention_seconds: 86400
```

```sh
helm install learner oci://ghcr.io/experientiallabs/experiential/charts/experiential-recipes \
  --version 0.2.0 -f live.yaml
kubectl port-forward deployment/learner-recipes 8100:8100
```

Configure Oh My Pi in `~/.omp/agent/models.yml`. Set `CLAAS_API_KEY` in the client environment to one of the mounted keys. The standard OpenAI completions interface also works with other text and function-tool harnesses. Use the configured temperature and output limit.

```yaml
providers:
  continual:
    baseUrl: http://127.0.0.1:8100/v1
    api: openai-completions
    apiKey: CLAAS_API_KEY
    models:
      - id: claas
        name: Continual SDPO
        reasoning: false
        input: [text]
        contextWindow: 8192
        maxTokens: 2048
```

The authenticated `GET /v1/models` response reports the current `x-policy-step` and `x-engine-version`. Eligible chat responses report the version that actually generated their tokens. The Miles v0.2.0 session server returns a completed chat as one SSE chunk when the client requests streaming. Time to first visible text therefore includes the full decode. Text messages and function calls are supported. Mixed-policy or incomplete token evidence is ineligible for training.

### Implementing feedback in your application

Save the `x-request-id` response header from `POST /v1/chat/completions`. Your application can implement `POST /v1/feedback` itself and forward the same contract to this learner. Associate the original request with its authenticated caller, and forward using that caller's inference credential. A user interface can send a free-form comment, a complete correction, or both.

```sh
curl --fail-with-body http://127.0.0.1:8100/v1/feedback \
  -H "Authorization: Bearer $CLAAS_API_KEY" \
  -H "request-id: $REQUEST_ID" -H 'Idempotency-Key: edit-1' \
  -H 'Content-Type: application/json' \
  -d '{"feedback":"Look up the line items before computing the total."}'
```

| Response | Meaning |
| --- | --- |
| 201 | A new observation was committed. The JSON receipt contains `id`, `object: "feedback"`, `request_id` and `created_at`. |
| 200 | An exact retry with the same caller and idempotency key returns the original receipt. |
| 400 | The payload or headers are invalid. Supply a nonblank comment up to 64 KiB or a correction up to 1 MiB. An empty correction is valid. |
| 401 / 404 | The bearer key is invalid, or the request is unknown, expired, evicted or belongs to another caller. |
| 409 | The inference capture is unavailable or the caller reused a key with different feedback. |
| 429 | The bounded feedback ledger is full. |

Idempotency lasts for the retained observation. The replay buffer retains up to `capacity` completed requests in the order their responses are recorded. Replay selections survive eviction and process restarts. Restarting the Deployment with the same configuration and claim recovers the most recent complete native checkpoint and any in-flight selection. Each release trains one shared adapter. Use separate releases and volumes for adapters that need independent training data.
