# Artifact evaluation

Run these commands from the repository root with the environment activated as in
[Setup](../README.md#setup).

## Configuration

`--config` selects the model configuration; `--method` selects the method.
`--draft` overrides the draft checkpoint and is required for `ocyroe` and
`draft_training`. Training uses the same model configuration;
`--recipe` selects the shared training recipe
(default: `ae/configs/training/domino.toml`). The target path comes from the model
configuration; capture layers come from the initial draft configuration, and
optimization settings come from the recipe.

| Target | Configuration | Comparison methods |
|---|---|---|
| Qwen3-4B | [qwen3-4b.toml](configs/models/qwen3-4b.toml) | `ar`, `eagle3`, `dflash`, `domino`, `dominotree`, `ddtree`, `dspark`, `ocyroe` |
| Qwen3-8B | [qwen3-8b.toml](configs/models/qwen3-8b.toml) | `ar`, `eagle3`, `dflash`, `domino`, `dominotree`, `ddtree`, `dspark`, `ocyroe` |
| Qwen3-14B | [qwen3-14b.toml](configs/models/qwen3-14b.toml) | `ar`, `eagle3`, `dflash`, `ddtree`, `dspark`, `ocyroe` |

Training and evaluation use the SGLang revision pinned in
[upstream.toml](../configs/upstream.toml), which also records dependency revisions
and the compatibility patches `patches/dominotree-sglang.patch` and
`patches/sglang-deepspec-dflash.patch`.

Component ablations, cross-method verification, context-length and concurrency
analyses, and thinking/non-thinking comparisons use Qwen3-4B on one H100.

## Checkpoint downloads

Download checkpoints to `$OCYROE_MODELS/<repository>` to match the model
configurations. The commands pin each checkpoint to a specific revision.

### Qwen3-4B

Target: [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B).

| Method | Draft checkpoint |
|---|---|
| `ar` | Target model only |
| `eagle3` | [AngelSlim/Qwen3-4B_eagle3](https://huggingface.co/AngelSlim/Qwen3-4B_eagle3) |
| `dspark` | [deepseek-ai/dspark_qwen3_4b_block7](https://huggingface.co/deepseek-ai/dspark_qwen3_4b_block7) |
| `dflash`, `ddtree` | [z-lab/Qwen3-4B-DFlash-b16](https://huggingface.co/z-lab/Qwen3-4B-DFlash-b16) |
| `domino`, `dominotree` | [Huang2020/Qwen3-4B-Domino-b16](https://huggingface.co/Huang2020/Qwen3-4B-Domino-b16) |
| `ocyroe` | [naughtyrabbit/Qwen3-4B-Ocyroe-b16](https://huggingface.co/naughtyrabbit/Qwen3-4B-Ocyroe-b16) / [naughtyrabbit/Qwen3-4B-Ocyroe-NonThinking-b16](https://huggingface.co/naughtyrabbit/Qwen3-4B-Ocyroe-NonThinking-b16) (or locally trained via `--draft`) |

```bash
hf download Qwen/Qwen3-4B \
  --revision 1cfa9a7208912126459214e8b04321603b3df60c \
  --local-dir "$OCYROE_MODELS/Qwen/Qwen3-4B"

hf download AngelSlim/Qwen3-4B_eagle3 \
  --revision fd331e59626c8e95c392381a16ee59d518727fbb \
  --local-dir "$OCYROE_MODELS/AngelSlim/Qwen3-4B_eagle3"
sed -i 's/"Eagle3LlamaForCausalLM"/"LlamaForCausalLMEagle3"/' \
  "$OCYROE_MODELS/AngelSlim/Qwen3-4B_eagle3/config.json"

hf download deepseek-ai/dspark_qwen3_4b_block7 \
  --revision 3457dff1417cb84927f6098a5fcb7cee85c934b7 \
  --local-dir "$OCYROE_MODELS/deepseek-ai/dspark_qwen3_4b_block7"

hf download z-lab/Qwen3-4B-DFlash-b16 \
  --revision b74e3a329c4d963783143b1e970d95b002be72bd \
  --local-dir "$OCYROE_MODELS/z-lab/Qwen3-4B-DFlash-b16"

hf download Huang2020/Qwen3-4B-Domino-b16 \
  --revision 1a3f54218e6c42e943f13b1a19232682ea9810de \
  --local-dir "$OCYROE_MODELS/Huang2020/Qwen3-4B-Domino-b16"
```

### Qwen3-8B

Target: [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B).

| Method | Draft checkpoint |
|---|---|
| `ar` | Target model only |
| `eagle3` | [AngelSlim/Qwen3-8B_eagle3](https://huggingface.co/AngelSlim/Qwen3-8B_eagle3) |
| `dflash`, `ddtree` | [z-lab/Qwen3-8B-DFlash-b16](https://huggingface.co/z-lab/Qwen3-8B-DFlash-b16) |
| `domino`, `dominotree` | [Huang2020/Qwen3-8B-Domino-b16](https://huggingface.co/Huang2020/Qwen3-8B-Domino-b16) |
| `dspark` | [deepseek-ai/dspark_qwen3_8b_block7](https://huggingface.co/deepseek-ai/dspark_qwen3_8b_block7) |
| `ocyroe` | [naughtyrabbit/Qwen3-8B-Ocyroe-b16](https://huggingface.co/naughtyrabbit/Qwen3-8B-Ocyroe-b16) (or locally trained via `--draft`) |

```bash
hf download Qwen/Qwen3-8B \
  --revision b968826d9c46dd6066d109eabc6255188de91218 \
  --local-dir "$OCYROE_MODELS/Qwen/Qwen3-8B"

hf download AngelSlim/Qwen3-8B_eagle3 \
  --revision 9629dfce7a4a10564dd48d3e5485c3976095653c \
  --local-dir "$OCYROE_MODELS/AngelSlim/Qwen3-8B_eagle3"

hf download z-lab/Qwen3-8B-DFlash-b16 \
  --revision 9b41424b7109f9c5413454f481b09a82b85333f4 \
  --local-dir "$OCYROE_MODELS/z-lab/Qwen3-8B-DFlash-b16"

hf download Huang2020/Qwen3-8B-Domino-b16 \
  --revision 9a2c3213cbe7b0718805aa92ab1e1404ee028a90 \
  --local-dir "$OCYROE_MODELS/Huang2020/Qwen3-8B-Domino-b16"

hf download deepseek-ai/dspark_qwen3_8b_block7 \
  --revision 03326e5043815da1f81b109078b2889737c26017 \
  --local-dir "$OCYROE_MODELS/deepseek-ai/dspark_qwen3_8b_block7"
```

### Qwen3-14B

Target: [Qwen/Qwen3-14B](https://huggingface.co/Qwen/Qwen3-14B).

| Method | Draft checkpoint |
|---|---|
| `ar` | Target model only |
| `eagle3` | [AngelSlim/Qwen3-14B_eagle3](https://huggingface.co/AngelSlim/Qwen3-14B_eagle3) |
| `dflash`, `ddtree` | [deepseek-ai/dflash_qwen3_14b_block7](https://huggingface.co/deepseek-ai/dflash_qwen3_14b_block7) |
| `dspark` | [deepseek-ai/dspark_qwen3_14b_block7](https://huggingface.co/deepseek-ai/dspark_qwen3_14b_block7) |
| `ocyroe` | [naughtyrabbit/Qwen3-14B-Ocyroe-b16](https://huggingface.co/naughtyrabbit/Qwen3-14B-Ocyroe-b16) (or locally trained via `--draft`) |

```bash
hf download Qwen/Qwen3-14B \
  --revision 40c069824f4251a91eefaf281ebe4c544efd3e18 \
  --local-dir "$OCYROE_MODELS/Qwen/Qwen3-14B"

hf download AngelSlim/Qwen3-14B_eagle3 \
  --revision 3d13517724e81cb409ddf1d4650772ec52f1e18e \
  --local-dir "$OCYROE_MODELS/AngelSlim/Qwen3-14B_eagle3"

hf download deepseek-ai/dspark_qwen3_14b_block7 \
  --revision 83207b416acf99f41c2184648923632fccea6dd0 \
  --local-dir "$OCYROE_MODELS/deepseek-ai/dspark_qwen3_14b_block7"

hf download deepseek-ai/dflash_qwen3_14b_block7 \
  --revision ab0a8b28236654620bb41d64b336d00a14cb467f \
  --local-dir "$OCYROE_MODELS/deepseek-ai/dflash_qwen3_14b_block7"

python scripts/convert_dflash.py \
  --draft "$OCYROE_MODELS/deepseek-ai/dflash_qwen3_14b_block7" \
  --output "$OCYROE_MODELS/deepseek-ai/dflash_qwen3_14b_block7/sglang"

python scripts/initialize_draft.py \
  --draft "$OCYROE_MODELS/deepseek-ai/dflash_qwen3_14b_block7" \
  --output "$OCYROE_MODELS/Ocyroe/Qwen3-14B-initial" \
  --block-size 16
```

DeepSpec DFlash uses the engine's DeepSpec block execution without a Markov
head. The conversion exposes the same backbone for DDTree and records that
prediction starts at the anchor query. Both methods use seven draft positions;
DDTree selects a 32-node tree.

The 14B initialization retains the released DFlash backbone and adds the same
GRU conditional head used by the other targets. Its residual output projection
starts at zero. Train this checkpoint with the shared recipe below.

## Cross-method verification

`ddtree` implements the [DDTree path selection](https://github.com/liranringel/ddtree/blob/c96427a185677bf4133ed865dd1626a5041aef9b/ddtree.py)
with the released DFlash backbone and SGLang tree verification.

For `eagle3` and `ddtree`, repeat evaluation with `--prefix-verification` to
measure Ocyroe's execution contribution while keeping the draft and tree settings
fixed. Use separate output directories for the two runs.

## Qwen3-4B component ablations

| Method key | Draft checkpoint | Target tree verification |
|---|---|---|
| `dominotree` | DominoTree checkpoint | DominoTree default |
| `draft_training` | Ocyroe-trained head | DominoTree default |
| `prefix_verification` | DominoTree checkpoint | Shared-prefix / tree-suffix decomposition |
| `ocyroe` | Ocyroe-trained head | Shared-prefix / tree-suffix decomposition |

Use the same inputs, thinking mode, sampling settings and speculative budget
within each comparison.

## Experiments

Prepare each dataset as shown in the [data instructions](../README.md#data).

| Benchmark | Evaluation file | Workload |
|---|---|---|
| MATH-500 | `math-500.jsonl` | Math reasoning |
| AIME 2024 | `aime-2024.jsonl` | Math reasoning |
| AIME 2025 | `aime-2025.jsonl` | Math reasoning |
| GPQA-Diamond | `gpqa-diamond.jsonl` | Science reasoning |
| LiveCodeBench v6 | `livecodebench-v6.jsonl` | Code generation |
| Spec-Bench | `spec-bench.jsonl` | Six task categories |
| SWE-bench | `swe_requests.jsonl` | Agent history replay |

### Qwen3-4B baselines

```bash
for method in ar eagle3 dflash domino dominotree ddtree dspark; do
  for dataset in math-500 aime-2024 aime-2025 gpqa-diamond livecodebench-v6 spec-bench swe_requests; do
    python scripts/evaluate.py \
      --config ae/configs/models/qwen3-4b.toml \
      --method "$method" \
      --data "$OCYROE_DATA/evaluation/$dataset.jsonl" \
      --output "results/benchmarks/qwen3-4b/$dataset/thinking-t1/$method" \
      --gpus 0 \
      --thinking \
      --temperature 1
  done
done
```

### Qwen3-8B baselines

```bash
for method in ar eagle3 dflash domino dominotree ddtree dspark; do
  for dataset in math-500 aime-2024 aime-2025 gpqa-diamond livecodebench-v6 spec-bench swe_requests; do
    python scripts/evaluate.py \
      --config ae/configs/models/qwen3-8b.toml \
      --method "$method" \
      --data "$OCYROE_DATA/evaluation/$dataset.jsonl" \
      --output "results/benchmarks/qwen3-8b/$dataset/thinking-t1/$method" \
      --gpus 0 \
      --thinking \
      --temperature 1
  done
done
```

### Qwen3-14B baselines

```bash
for method in ar eagle3 dflash ddtree dspark; do
  for dataset in math-500 aime-2024 aime-2025 gpqa-diamond livecodebench-v6 spec-bench swe_requests; do
    python scripts/evaluate.py \
      --config ae/configs/models/qwen3-14b.toml \
      --method "$method" \
      --data "$OCYROE_DATA/evaluation/$dataset.jsonl" \
      --output "results/benchmarks/qwen3-14b/$dataset/thinking-t1/$method" \
      --gpus 0 \
      --thinking \
      --temperature 1
  done
done
```

### Ocyroe

Select the target configuration and its trained checkpoint.

```bash
model=qwen3-8b
for dataset in math-500 aime-2024 aime-2025 gpqa-diamond livecodebench-v6 spec-bench swe_requests; do
  python scripts/evaluate.py \
    --config "ae/configs/models/$model.toml" \
    --method ocyroe \
    --draft /path/to/trained-draft \
    --data "$OCYROE_DATA/evaluation/$dataset.jsonl" \
    --output "results/benchmarks/$model/$dataset/thinking-t1/ocyroe" \
    --gpus 0 \
    --thinking \
    --temperature 1
done
```

Repeat with `model=qwen3-4b` and `model=qwen3-14b`, using each target's own trained
draft. Keep the main benchmark runs under `results/benchmarks/`; supporting
experiments below use separate directories. Temperature-0 experiments also need
separate directories: `collect_benchmarks.py` collects only `temperature == 1.0`.

Generation runs to EOS within context capacity; repetition and truncation are
retained in the results.

SWE-bench responses are regenerated from their recorded histories. Replay retains
prefix cache within an episode and clears it between episodes. Resuming an
interrupted episode restores its prior input cache before measurement. Context
eligibility uses each target model's tokenizer and configured capacity.

## Training reproduction

Training uses the shared [draft recipe](configs/training/domino.toml)
and [prompt mixture](configs/training/sources.toml). Select the target's model
configuration for collection, teacher serving and training, and initialize the
draft from its matching checkpoint:

| Target | Model configuration (`--config`) | Initial draft (`--initial-draft`) |
|---|---|---|
| Qwen3-4B | `ae/configs/models/qwen3-4b.toml` | `$OCYROE_MODELS/Huang2020/Qwen3-4B-Domino-b16` |
| Qwen3-8B | `ae/configs/models/qwen3-8b.toml` | `$OCYROE_MODELS/Huang2020/Qwen3-8B-Domino-b16` |
| Qwen3-14B | `ae/configs/models/qwen3-14b.toml` | `$OCYROE_MODELS/Ocyroe/Qwen3-14B-initial` |

Follow the [data preparation](../README.md#data) and
[draft training](../README.md#draft-training) commands with the selected model.
The shared prompt mixture fixes 50,000 training and 2,000 validation prompts
before target-specific eligibility filtering. Each target generates its own
trajectories and teacher features. The recipe specifies distillation and
checkpoint selection. Pass the selected trained checkpoint to
`evaluate.py --draft`.

Trajectory collection applies the target tokenizer and thinking
template, then checks `[collection]` prompt-length bounds and the model's context
capacity. Collection saves eligible responses in `trajectories/`. Repetitive
responses and responses shorter than two tokens are saved in
`excluded_trajectories/`. All exclusion reasons, including prompt-length limits,
are recorded in `excluded.jsonl`.

Training reads the collected trajectories' existing splits and indexes them at startup.
The same training command resumes from its saved checkpoint.

The teacher runs complete trajectories through SGLang. SpecForge captures the
selected layers and final hidden states, then transfers them through Mooncake.
The trainer computes top-128 target distributions at sampled response positions
using the frozen output projection. Training updates the backbone, GRU and logit correction;
target embeddings and output projection remain frozen. Native-tree advancement
on the full validation set selects checkpoints, including the initial head,
and determines early stopping.
Checkpoints retain optimizer state, schedule, data cursor and RNG state for
resuming training.

`prefetch_trajectories` bounds the host-memory queue. The teacher service's
`--feature-memory-gib` sets the Mooncake store capacity; its default is 8 GiB.
Consumed store objects are released immediately. Validation features are cached
on disk for repeated checkpoint selection.

### Qwen3-4B non-thinking and cross-mode transfer (Figure 1, Tables 4 and 6)

Collect a separate non-thinking corpus from the same fixed prompt splits. Set
the two output paths below outside the checkout; the thinking draft is the best
checkpoint from the standard training procedure above.

```bash
export NONTHINKING_TRAJECTORIES=/path/to/qwen3-4b-nonthinking-trajectories
export NONTHINKING_TRAINING=/path/to/qwen3-4b-nonthinking-training
export THINKING_DRAFT=/path/to/qwen3-4b-thinking-training/draft/best

python scripts/collect_trajectories.py \
  --config ae/configs/models/qwen3-4b.toml --method ar \
  --prompts "$OCYROE_DATA/training/prompts.jsonl" \
  --output "$NONTHINKING_TRAJECTORIES" \
  --gpus 0 --concurrency 16 --no-thinking --temperature 1

# After collection finishes, keep this teacher running in its own terminal.
python scripts/serve_teacher.py \
  --config ae/configs/models/qwen3-4b.toml \
  --initial-draft "$OCYROE_MODELS/Huang2020/Qwen3-4B-Domino-b16" \
  --gpus 0 --output "$NONTHINKING_TRAINING/teacher"
```

In another terminal, set the same variables and train on GPU 1. After training
releases GPU 1, evaluate all non-thinking benchmarks on that GPU:

```bash
python scripts/train_draft.py \
  --config ae/configs/models/qwen3-4b.toml \
  --initial-draft "$OCYROE_MODELS/Huang2020/Qwen3-4B-Domino-b16" \
  --trajectories "$NONTHINKING_TRAJECTORIES/trajectories" \
  --output "$NONTHINKING_TRAINING" \
  --gpu 1 --teacher-url http://127.0.0.1:30000

for method in ar eagle3 dflash domino dominotree ddtree dspark ocyroe; do
  draft_args=()
  if [ "$method" = ocyroe ]; then
    draft_args=(--draft "$NONTHINKING_TRAINING/draft/best")
  fi
  for dataset in math-500 aime-2024 aime-2025 gpqa-diamond livecodebench-v6 spec-bench swe_requests; do
    python scripts/evaluate.py \
      --config ae/configs/models/qwen3-4b.toml --method "$method" "${draft_args[@]}" \
      --data "$OCYROE_DATA/evaluation/$dataset.jsonl" \
      --output "results/benchmarks/qwen3-4b/$dataset/nonthinking-t1/$method" \
      --gpus 1 --no-thinking --temperature 1
  done
done

python scripts/evaluate.py \
  --config ae/configs/models/qwen3-4b.toml --method ocyroe \
  --draft "$NONTHINKING_TRAINING/draft/best" \
  --data "$OCYROE_DATA/evaluation/math-500.jsonl" \
  --output results/mode-transfer/thinking \
  --gpus 1 --thinking --temperature 1

python scripts/evaluate.py \
  --config ae/configs/models/qwen3-4b.toml --method ocyroe \
  --draft "$THINKING_DRAFT" \
  --data "$OCYROE_DATA/evaluation/math-500.jsonl" \
  --output results/mode-transfer/nonthinking \
  --gpus 1 --no-thinking --temperature 1
```

The transfer directories describe the **inference** mode. Pass them to collection
with `--mode-transfer-thinking` and `--mode-transfer-nonthinking`, respectively,
as shown below. Without these flags, scanned Ocyroe runs named `nonthinking-draft`
(thinking inference) and `thinking-draft` (non-thinking inference) retain the
same meaning.

## Results

Each run saves a manifest, launch settings, server metadata, request-level
outputs and a Markdown summary. Reusing an output directory resumes completed
requests when inputs and settings match. Add `--dry-run` to inspect the launch
command and input manifest before starting a model.

Combine completed runs:

```bash
python scripts/report.py \
  --runs results/benchmarks/qwen3-8b/math-500/thinking-t1/ar results/benchmarks/qwen3-8b/math-500/thinking-t1/dominotree results/benchmarks/qwen3-8b/math-500/thinking-t1/ocyroe \
  --output results/benchmarks/qwen3-8b/math-500/thinking-t1/comparison
```

Reports show each run's processed/expected request counts, failures and completion
status, then group results by target, thinking mode, temperature and dataset. They
include decode throughput, request end-to-end throughput, TTFT, accepted length
and repetition/truncation statistics. Agent replay also reports first and
subsequent calls separately.

### Quality scoring

Score completed requests before collecting the tables. Join each request's
`episode` to the prepared evaluation JSONL's `id` (using `reference` for math
and GPQA-Diamond, and `sample_id` with the official test suite for
LiveCodeBench v6).
Remove the reasoning prefix through the last `</think>` before extracting the
final answer. Keep truncated or repetitive completions in the scored set; an
unparseable answer is incorrect. Failed or excluded requests are not completed.

- **MATH-500 / AIME 2024 / AIME 2025:** install
  `uv pip install 'math-verify[antlr4_13_2]'`. Use
  [Math-Verify](https://github.com/huggingface/Math-Verify)'s `parse` and
  `verify` with the reference first, e.g.
  `verify(parse(f"${reference}$"), parse(final_answer))`. Extract the last
  `Answer:` value (or final boxed answer) from the completion; do not compare
  entire reasoning strings. AIME references are integers in `[0, 999]`.
- **GPQA-Diamond:** extract the final `Answer: A`, `B`, `C` or `D` choice and
  compare it to the prepared row's reference letter. The preparation script
  shuffles choices, so use this reference rather than the upstream choice order.
- **LiveCodeBench v6:** extract the final Python code block and use the
  [official test evaluator](https://github.com/LiveCodeBench/LiveCodeBench/blob/main/lcb_runner/runner/custom_evaluator.py).
  In an installed LiveCodeBench checkout, provide one entry per `release_v6`
  question in `custom.json`, with the prepared row's `sample_id` as
  `question_id` and one extracted completion in `code_list`:

  ```json
  [{"question_id": "question-id", "code_list": ["print(input())"]}]
  ```

  ```bash
  python -m lcb_runner.runner.custom_evaluator \
    --scenario codegeneration --release_version release_v6 \
    --custom_output_file /path/to/custom.json --num_process_evaluate 8
  ```

  This executes the official tests, not a text-match check. Use the evaluator's
  `custom_codegeneration_output_eval.json` metrics to obtain per-question
  pass/fail and pass@1. Record the evaluator revision with the scores.

For each run and dataset, write `quality*.json` inside the run directory, or
under a separate quality directory. The canonical schema is:

```json
{
  "run": "results/benchmarks/qwen3-4b/math-500/thinking-t1/ocyroe",
  "dataset": "MATH-500",
  "method": "ocyroe",
  "thinking": true,
  "correct": 480,
  "scored": 500,
  "accuracy": 0.96
}
```

`correct` and `scored` are integer counts; score every completed request so
`scored` matches the summary's `completed`. `accuracy = correct / scored` is a
fraction, not a percentage. For LiveCodeBench, use `dataset: "LiveCodeBench-v6"`
and additionally `pass_at_1` with the same fractional scale. Other dataset names
are `AIME-2024`, `AIME-2025` and `GPQA-Diamond`. `method` and `thinking` are
optional matching filters; `run` is required for external score files and may
be omitted only for files stored inside the run directory.

Alternatively, LiveCodeBench scores accept this wrapper around the evaluator's
summary **object** (the first element of its metrics JSON list):

```json
{
  "run": "results/benchmarks/qwen3-4b/livecodebench-v6/thinking-t1/ocyroe",
  "metrics": {
    "pass@1": 0.5,
    "detail": {"pass@1": {"question-1": 1.0, "question-2": 0.0}}
  }
}
```

The collector counts `1.0` entries as correct and uses the detail count as
`scored`. Store one unambiguous score file per run/dataset, including both
mode-transfer runs. Pass an external directory with `--quality-dir results/quality`
when collecting below; otherwise only each run's local `quality*.json` is read.
Tables 3, 4 and 8 require these scores.

## Supporting experiments

All supporting evaluations below use `ae/configs/models/qwen3-4b.toml` in
thinking mode at temperature 1 on one H100 (the training-objective ablation
runs the teacher service and trainer on separate GPUs, as in main training).
Reusable execution and analysis entry points live in `scripts/`; paper-specific
summarizers, figure scripts and table scripts live in `ae/`.

### Component ablations (Table 2a)

The main MATH-500 runs supply `dominotree` (baseline) and `ocyroe` (full method).
Add training-only and verification-only runs with the same settings:

```bash
python scripts/evaluate.py \
  --config ae/configs/models/qwen3-4b.toml --method draft_training \
  --draft /path/to/qwen3-4b-draft \
  --data "$OCYROE_DATA/evaluation/math-500.jsonl" \
  --output results/benchmarks/qwen3-4b/math-500/thinking-t1/draft_training \
  --gpus 0 --thinking --temperature 1

python scripts/evaluate.py \
  --config ae/configs/models/qwen3-4b.toml --method prefix_verification \
  --data "$OCYROE_DATA/evaluation/math-500.jsonl" \
  --output results/benchmarks/qwen3-4b/math-500/thinking-t1/prefix_verification \
  --gpus 0 --thinking --temperature 1
```

`draft_training` uses the trained draft with unified verification;
`prefix_verification` uses the original Domino checkpoint with decomposed
verification. Stop any teacher service occupying GPU 0 before these evaluations.

### Concurrent serving (Figure 2c, Figure 4b, Table 11)

Run closed-loop steady-state benchmarks (20 s warmup, 300 s measurement window)
across $C \in \{1, 2, 4, 8\}$ for all baselines, the default 32-node `ocyroe`,
and `ocyroe` with `--tree-budget 16` using the same trained draft:

```bash
for method in ar eagle3 dflash domino dspark dominotree ddtree; do
  python scripts/benchmark_concurrency.py \
    --config ae/configs/models/qwen3-4b.toml \
    --method "$method" \
    --data "$OCYROE_DATA/evaluation/math-500.jsonl" \
    --output "results/concurrency/qwen3-4b/thinking-t1/$method" \
    --gpus 0 --thinking --temperature 1 \
    --concurrency 1 2 4 8 --warmup-s 20 --window-s 300
done

python scripts/benchmark_concurrency.py \
  --config ae/configs/models/qwen3-4b.toml \
  --method ocyroe --draft /path/to/qwen3-4b-draft \
  --data "$OCYROE_DATA/evaluation/math-500.jsonl" \
  --output results/concurrency/qwen3-4b/thinking-t1/ocyroe \
  --gpus 0 --thinking --temperature 1 \
  --concurrency 1 2 4 8 --warmup-s 20 --window-s 300 --tree-budget 32

python scripts/benchmark_concurrency.py \
  --config ae/configs/models/qwen3-4b.toml \
  --method ocyroe --draft /path/to/qwen3-4b-draft \
  --data "$OCYROE_DATA/evaluation/math-500.jsonl" \
  --output results/concurrency/qwen3-4b/thinking-t1/ocyroe-b16 \
  --gpus 0 --thinking --temperature 1 \
  --concurrency 1 2 4 8 --warmup-s 20 --window-s 300 --tree-budget 16

python ae/scripts/summarize_concurrency.py \
  --runs results/concurrency/qwen3-4b/thinking-t1 \
  --output results/paper-data/concurrency.json
```

Each `c<C>.json` records `#running-req` and `#queue-req` histograms parsed from
`server.log` during the measurement window to verify zero queueing.

### Long-context scaling and verification ablation (Figure 2c, Figure 4a, Table 10, Section 4.4)

Bucket completed Qwen3-4B SWE-bench replay calls by input length (`<16K`,
`16K–32K`, `32K–40K`):

```bash
python ae/scripts/summarize_swe_context.py \
  --run ar=results/benchmarks/qwen3-4b/swe_requests/thinking-t1/ar \
  --run eagle3=results/benchmarks/qwen3-4b/swe_requests/thinking-t1/eagle3 \
  --run dflash=results/benchmarks/qwen3-4b/swe_requests/thinking-t1/dflash \
  --run domino=results/benchmarks/qwen3-4b/swe_requests/thinking-t1/domino \
  --run dominotree=results/benchmarks/qwen3-4b/swe_requests/thinking-t1/dominotree \
  --run ddtree=results/benchmarks/qwen3-4b/swe_requests/thinking-t1/ddtree \
  --run dspark=results/benchmarks/qwen3-4b/swe_requests/thinking-t1/dspark \
  --run ocyroe=results/benchmarks/qwen3-4b/swe_requests/thinking-t1/ocyroe \
  --output results/paper-data/swe-context.json
```

To isolate decomposed verification with the draft fixed, select whole SWE-bench
episodes reaching 32K–40K tokens, replay that subset under unified
(`draft_training`) and decomposed (`ocyroe`) verification, and summarize with
`--paired`:

```bash
python ae/scripts/select_swe_long_subset.py \
  --requests "$OCYROE_DATA/evaluation/swe_requests.jsonl" \
  --reference-run results/benchmarks/qwen3-4b/swe_requests/thinking-t1/ocyroe \
  --output results/swe-long-subset/swe_long_subset.jsonl

for method in draft_training ocyroe; do
  python scripts/evaluate.py \
    --config ae/configs/models/qwen3-4b.toml \
    --method "$method" --draft /path/to/qwen3-4b-draft \
    --data results/swe-long-subset/swe_long_subset.jsonl \
    --output "results/swe-long-ablation/$method" \
    --gpus 0 --thinking --temperature 1
done

python ae/scripts/summarize_swe_context.py \
  --paired \
  --run unified=results/swe-long-ablation/draft_training \
  --run decomposed=results/swe-long-ablation/ocyroe \
  --output results/paper-data/swe-ablation.json
```

### Decomposed verification on tree baselines (Figure 4c, Section 4.3)

Reuse the main baseline runs and the `prefix_verification` component run for
DominoTree. Launch the decomposed DDTree and EAGLE-3 variants separately:

```bash
for method in ddtree eagle3; do
  python scripts/evaluate.py \
    --config ae/configs/models/qwen3-4b.toml --method "$method" \
    --prefix-verification \
    --data "$OCYROE_DATA/evaluation/math-500.jsonl" \
    --output "results/verifier-transfer/$method/prefix" \
    --gpus 0 --thinking --temperature 1
done
```

Compare each tree baseline (`dominotree`, `ddtree`, `eagle3`) on full MATH-500
(500 prompts) with and without decomposed verification:

```bash
python ae/scripts/summarize_verifier_transfer.py \
  --pair dominotree=results/benchmarks/qwen3-4b/math-500/thinking-t1/dominotree:results/benchmarks/qwen3-4b/math-500/thinking-t1/prefix_verification \
  --pair ddtree=results/benchmarks/qwen3-4b/math-500/thinking-t1/ddtree:results/verifier-transfer/ddtree/prefix \
  --pair eagle3=results/benchmarks/qwen3-4b/math-500/thinking-t1/eagle3:results/verifier-transfer/eagle3/prefix \
  --expected-count 500 \
  --output results/paper-data/verifier-transfer.json
```

### Two-stage pruning analysis (Figure 2b, Sections 2.2 and 4.3)

Evaluate token pruning and tree pruning on 1,024 anchors from 128 validation
trajectories before (default Domino initialization) and after training:

```bash
python scripts/analyze_tree_coverage.py \
  --training /path/to/qwen3-4b-training-run \
  --output results/tree-pruning/before

python scripts/analyze_tree_coverage.py \
  --training /path/to/qwen3-4b-training-run \
  --draft /path/to/qwen3-4b-draft \
  --output results/tree-pruning/after

python ae/scripts/summarize_pruning.py \
  --before results/tree-pruning/before \
  --after results/tree-pruning/after \
  --output results/paper-data/pruning.json
```

### Training-objective ablation (Table 2b) and training summary (Table 5)

With the teacher service running (`scripts/serve_teacher.py`), train 1-epoch
checkpoints on the collected Qwen3-4B thinking trajectories using the two
ablation recipes, evaluate each best checkpoint on MATH-500, and summarize:

```bash
for recipe in ablation-onehot-decay ablation-soft-fixed; do
  python scripts/train_draft.py \
    --config ae/configs/models/qwen3-4b.toml \
    --recipe "ae/configs/training/$recipe.toml" \
    --initial-draft "$OCYROE_MODELS/Huang2020/Qwen3-4B-Domino-b16" \
    --trajectories /path/to/qwen3-4b-trajectories/trajectories \
    --output "results/train-ablation/$recipe" \
    --gpu 1 --teacher-url http://127.0.0.1:30000

  python scripts/evaluate.py \
    --config ae/configs/models/qwen3-4b.toml \
    --method ocyroe --draft "results/train-ablation/$recipe/draft/best" \
    --data "$OCYROE_DATA/evaluation/math-500.jsonl" \
    --output "results/train-ablation/$recipe-math500" \
    --gpus 1 --thinking --temperature 1
done

python ae/scripts/summarize_training_ablation.py \
  --base-run /path/to/qwen3-4b-training-run \
  --onehot-run results/train-ablation/ablation-onehot-decay \
  --onehot-eval results/train-ablation/ablation-onehot-decay-math500 \
  --soft-run results/train-ablation/ablation-soft-fixed \
  --soft-eval results/train-ablation/ablation-soft-fixed-math500 \
  --output results/paper-data/training-ablation.json
```

Summarize training corpus sizes and selected checkpoints for Table 5 directly
from each model's training directory:

```bash
python ae/scripts/summarize_training.py \
  --run Qwen3-4B:Thinking:/path/to/qwen3-4b-thinking-run \
  --run Qwen3-4B:Non-thinking:/path/to/qwen3-4b-nonthinking-run \
  --run Qwen3-8B:Thinking:/path/to/qwen3-8b-thinking-run \
  --run Qwen3-14B:Thinking:/path/to/qwen3-14b-thinking-run \
  --output results/paper-data/training.json
```

## Paper tables and figures

Collect standard benchmark summaries at `temperature == 1.0` from
`results/benchmarks/`. Include separately scored quality files and the two
cross-mode runs:

```bash
python ae/scripts/collect_benchmarks.py \
  --results results/benchmarks \
  --quality-dir results/quality \
  --mode-transfer-thinking results/mode-transfer/thinking \
  --mode-transfer-nonthinking results/mode-transfer/nonthinking \
  --output results/paper-data/benchmarks.json
```

Omit transfer flags if those runs have not been generated (note that Figure 1
and Table 4 require both mode-transfer runs). `--results` accepts
multiple directories (and can be repeated), but each target/mode/method/dataset
must have only one run. Comparison directories from `report.py` are skipped.
Keep `results/swe-long-ablation`, `results/train-ablation` and
`results/verifier-transfer` outside the scanned roots; their summaries enter
through the dedicated commands above.

Every data figure and every table has its own standalone script under
`ae/figures/` and `ae/tables/`, reading only the summary JSON(s) it depends on.
Each table script emits a standalone LaTeX table (`\begin{table}...\end{table}`)
ready for direct `\input`; each figure script writes PDF and PNG files (requiring
`matplotlib` and `numpy`, e.g. via `uv run --no-project --with matplotlib --with numpy python ...`).
Figure 3 is a schematic method illustration independent of experiment data.

Use this minimal preamble with the generated tables:

```latex
\usepackage{booktabs,tabularx,multirow,float}
\usepackage[table]{xcolor}
\usepackage[capitalize,noabbrev]{cleveref}
\newcommand{\method}{Ocyroe}
\definecolor{ocyroerow}{HTML}{EEF5FC}
\newcolumntype{L}{>{\raggedright\arraybackslash}X}
\newcolumntype{S}{>{\hsize=1.24\hsize\raggedleft\arraybackslash}X}
\newcolumntype{T}{>{\hsize=0.76\hsize\raggedleft\arraybackslash}X}
```

Then add, for example, `\input{results/paper-tables/tab01_main.tex}` inside the
document body.

Table 7 combines absolute decode throughput for the six primary benchmarks and
the six Spec-Bench categories.

| Paper item | Script | Inputs |
|---|---|---|
| Figure 1 | `ae/figures/fig1_thinking_gap.py` | `--benchmarks` |
| Figure 2 | `ae/figures/fig2_bottlenecks.py` | `--pruning`, `--swe-context`, `--concurrency` |
| Figure 4 | `ae/figures/fig4_scaling.py` | `--swe-context`, `--concurrency`, `--verifier-transfer` |
| Table 1 | `ae/tables/tab01_main.py` | `--benchmarks` |
| Table 2 | `ae/tables/tab02_ablations.py` | `--benchmarks`, `--training-ablation` |
| Table 3 | `ae/tables/tab03_latency_summary.py` | `--benchmarks` |
| Table 4 | `ae/tables/tab04_modes.py` | `--benchmarks` |
| Table 5 | `ae/tables/tab05_training.py` | `--training` |
| Table 6 | `ae/tables/tab06_nonthinking.py` | `--benchmarks` |
| Table 7 | `ae/tables/tab07_absolute_speed.py` | `--benchmarks` |
| Table 8 | `ae/tables/tab08_quality.py` | `--benchmarks` |
| Table 9 | `ae/tables/tab09_latency.py` | `--benchmarks` |
| Table 10 | `ae/tables/tab10_swe.py` | `--swe-context` |
| Table 11 | `ae/tables/tab11_concurrency.py` | `--concurrency` |

Example commands:

```bash
python ae/tables/tab01_main.py \
  --benchmarks results/paper-data/benchmarks.json \
  --output results/paper-tables/tab01_main.tex

python ae/tables/tab11_concurrency.py \
  --concurrency results/paper-data/concurrency.json \
  --output results/paper-tables/tab11_concurrency.tex

uv run --no-project --with matplotlib --with numpy \
  python ae/figures/fig4_scaling.py \
  --swe-context results/paper-data/swe-context.json \
  --concurrency results/paper-data/concurrency.json \
  --verifier-transfer results/paper-data/verifier-transfer.json \
  --output results/paper-figures
```
