# Ocyroe

[![arXiv:2612.26162](https://img.shields.io/badge/arXiv-2612.26162-b31b1b.svg)](https://arxiv.org/abs/2612.26162)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Hugging Face collection](https://img.shields.io/badge/Hugging%20Face-Checkpoints-yellow.svg)](https://huggingface.co/collections/naughtyrabbit/ocyroe-6b222710b5da0b60e4f001a9)
[![ModelScope collection](https://img.shields.io/badge/ModelScope-Checkpoints-624AFF.svg)](https://modelscope.cn/collections/NaughtyRabbit/Ocyroe)

**Ocyroe: Learning and Verifying Draft Trees for Long-Horizon Speculative Decoding**

Ocyroe accelerates speculative decoding for long-horizon LLM serving by combining
full-trajectory dual-head soft distillation with prefix--suffix decomposed tree
verification.

Experiments and released draft checkpoints cover Qwen3-4B, Qwen3-8B, and Qwen3-14B.

## Pretrained draft checkpoints

| Target model | Mode | Draft params | MATH-500 (H100, T=1) | Download |
|---|---|---:|---|---|
| `Qwen/Qwen3-4B` | Thinking (recommended for mixed traffic) | 588M | 644.3 tok/s (2.89× AR, τ=6.41) | [Hugging Face](https://huggingface.co/naughtyrabbit/Qwen3-4B-Ocyroe-b16) · [ModelScope](https://modelscope.cn/models/NaughtyRabbit/Qwen3-4B-Ocyroe-b16) |
| `Qwen/Qwen3-4B` | Non-thinking | 588M | 909.2 tok/s (3.92× AR, τ=8.67) | [Hugging Face](https://huggingface.co/naughtyrabbit/Qwen3-4B-Ocyroe-NonThinking-b16) · [ModelScope](https://modelscope.cn/models/NaughtyRabbit/Qwen3-4B-Ocyroe-NonThinking-b16) |
| `Qwen/Qwen3-8B` | Thinking | 1.10B | 524.0 tok/s (3.58× AR, τ=6.46) | [Hugging Face](https://huggingface.co/naughtyrabbit/Qwen3-8B-Ocyroe-b16) · [ModelScope](https://modelscope.cn/models/NaughtyRabbit/Qwen3-8B-Ocyroe-b16) |
| `Qwen/Qwen3-14B` | Thinking | 1.84B | 361.5 tok/s (4.12× AR, τ=6.48) | [Hugging Face](https://huggingface.co/naughtyrabbit/Qwen3-14B-Ocyroe-b16) · [ModelScope](https://modelscope.cn/models/NaughtyRabbit/Qwen3-14B-Ocyroe-b16) |

Download a checkpoint from either hub and pass its local directory via `--draft`.

**Hugging Face**

```bash
hf download naughtyrabbit/Qwen3-8B-Ocyroe-b16 \
  --local-dir "$OCYROE_MODELS/naughtyrabbit/Qwen3-8B-Ocyroe-b16"
```

**ModelScope**

```bash
modelscope download NaughtyRabbit/Qwen3-8B-Ocyroe-b16 \
  --local_dir "$OCYROE_MODELS/NaughtyRabbit/Qwen3-8B-Ocyroe-b16"
```

## Setup

```bash
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip sync envs/requirements.lock
SGLANG_BUILD_RUST_EXTS=none uv pip install --no-build-isolation --no-deps "sglang @ git+https://github.com/sgl-project/sglang.git@c757c4bb7c55d1eb69fdb2bdc6e6fb8507acb7a0#subdirectory=python"
patch -d "$(python -c 'import sglang; print(sglang.__path__[0])')" -p1 < patches/sglang-deepspec-dflash.patch

git clone https://github.com/slin-zhq/Domino-Tree.git third_party/domino-tree
git -C third_party/domino-tree checkout 6f5a2bfec7bb07bfbe98800d741bd6c30b0ceb0d
git -C third_party/domino-tree apply ../../patches/dominotree-sglang.patch

git clone https://github.com/sgl-project/SpecForge.git third_party/specforge
git -C third_party/specforge checkout f40a717e194063839e656130c5907e315be12966

uv pip install --no-deps -e third_party/domino-tree/sglang_dominotree -e third_party/specforge third_party/specforge/plugins/sglang-spec-capture -e .
```

**Model and data paths**

```bash
export OCYROE_MODELS=/path/to/models
export OCYROE_DATA=/path/to/prepared-data
```

Target-model and baseline-draft downloads are listed in
[ae/](ae/README.md#checkpoint-downloads).

## Data

### Evaluation data

```bash
for dataset in math-500 aime-2024 aime-2025 gpqa-diamond livecodebench-v6 spec-bench swe-bench; do
  python scripts/prepare_data.py --output "$OCYROE_DATA" --cache /path/to/download-cache "$dataset"
done
```

### Training data

Training prompts come from versioned Nemotron, CodeAlpaca, ShareGPT and UltraChat
sources. `ae/configs/training/sources.toml` defines the mixture and split sizes.
Preparation deduplicates prompts and filters overlap with the evaluation
sets, then fixes the training and validation splits.

```bash
python scripts/prepare_data.py --output "$OCYROE_DATA" --cache /path/to/download-cache training
```

Each target model tokenizes these prompts, filters them by length and generates
its own trajectories. Collection excludes repetitive responses from the training
trajectories.

```bash
python scripts/collect_trajectories.py \
  --config ae/configs/models/qwen3-8b.toml \
  --method ar \
  --prompts "$OCYROE_DATA/training/prompts.jsonl" \
  --output /path/to/trajectories \
  --gpus 0 \
  --concurrency 16 \
  --thinking \
  --temperature 1
```

## Draft training

The SGLang teacher computes features on demand and transfers them through
SpecForge's Mooncake memory store. Start it on GPU 0:

```bash
python scripts/serve_teacher.py \
  --config ae/configs/models/qwen3-8b.toml \
  --initial-draft "$OCYROE_MODELS/Huang2020/Qwen3-8B-Domino-b16" \
  --gpus 0 \
  --output /path/to/training/teacher
```

Run the trainer on GPU 1 in another terminal:

```bash
source .venv/bin/activate
python scripts/train_draft.py \
  --config ae/configs/models/qwen3-8b.toml \
  --initial-draft "$OCYROE_MODELS/Huang2020/Qwen3-8B-Domino-b16" \
  --trajectories /path/to/trajectories/trajectories \
  --output /path/to/training \
  --gpu 1 \
  --teacher-url http://127.0.0.1:30000
```

Training recipes and checkpoint selection are described in
[ae/](ae/README.md#training-reproduction).

## Evaluation

```bash
python scripts/evaluate.py \
  --config ae/configs/models/qwen3-8b.toml \
  --method ocyroe \
  --draft /path/to/trained-draft \
  --data "$OCYROE_DATA/evaluation/gpqa-diamond.jsonl" \
  --output results/benchmarks/qwen3-8b/gpqa-diamond/thinking-t1/ocyroe \
  --gpus 0 \
  --thinking \
  --temperature 1
```

See [Artifact evaluation](ae/README.md) for baseline comparisons, ablations,
experiment configurations and reproduction commands.

## Repository layout

```text
Ocyroe/
├── ae/
│   ├── configs/
│   │   ├── models/              # Baseline, method and ablation configurations
│   │   └── training/            # Training data mixture and experiment recipes
│   ├── figures/                 # Data figures from benchmark summaries
│   ├── scripts/                 # Artifact data collection and summarization
│   ├── tables/                  # Standalone LaTeX table generators
│   └── README.md                # Experiment reproduction instructions
├── configs/
│   └── upstream.toml            # Dependency revisions
├── envs/
│   └── requirements.lock        # Shared training and inference dependencies
├── LICENSES/                    # Third-party license texts
├── patches/
│   ├── dominotree-sglang.patch  # DominoTree compatibility with pinned SGLang
│   └── sglang-deepspec-dflash.patch  # DFlash checkpoints in the DeepSpec backend
├── scripts/
│   ├── common/                  # Shared configuration, serving and request helpers
│   ├── data/                    # Dataset preparation and overlap filtering
│   ├── analyze_tree_coverage.py # Token and tree pruning diagnostics
│   ├── benchmark_concurrency.py # Closed-loop concurrent serving measurements
│   ├── collect_trajectories.py  # Target-model trajectory generation
│   ├── convert_dflash.py        # DFlash checkpoint conversion
│   ├── evaluate.py              # Method selection and dataset evaluation
│   ├── initialize_draft.py      # Draft initialization for a target model
│   ├── prepare_data.py          # Evaluation data and training prompts
│   ├── report.py                # Result aggregation and comparison
│   ├── serve_teacher.py         # SGLang teacher and Mooncake feature store
│   └── train_draft.py           # Draft training
├── src/ocyroe/
│   ├── runtime/                 # Speculative verification integration
│   ├── training/                # Draft model, teacher features and distillation
│   └── io.py                    # Trajectory and checkpoint metadata I/O
├── third_party/                 # Cloned during setup (ignored)
│   ├── domino-tree/             # DominoTree SGLang plugin
│   └── specforge/               # Teacher capture and feature transfer
├── LICENSE                      # Apache-2.0 license
├── NOTICE.md                    # Source acknowledgements
└── pyproject.toml               # Package metadata
```

## License

Ocyroe is released under the [Apache-2.0 License](LICENSE). Third-party
attributions and license texts are documented in [NOTICE.md](NOTICE.md) and
[LICENSES/](LICENSES/).

## Acknowledgements

We thank the authors and maintainers of
[SGLang](https://github.com/sgl-project/sglang),
[DSpark / DeepSpec](https://github.com/deepseek-ai/DeepSpec),
[Domino](https://github.com/jianuo-huang/Domino),
[DominoTree](https://github.com/slin-zhq/Domino-Tree),
[LongSpec](https://github.com/sail-sg/LongSpec),
[DFlash](https://github.com/z-lab/dflash),
[EAGLE](https://github.com/SafeAILab/EAGLE),
[FlashInfer](https://github.com/flashinfer-ai/flashinfer),
[SpecForge](https://github.com/sgl-project/SpecForge), and
[Transformers](https://github.com/huggingface/transformers)
for their open research and implementations. Source attribution and license
details are recorded in [NOTICE.md](NOTICE.md).

## Citation

If you find Ocyroe useful in your research, please cite our paper:

```bibtex
@article{zeng2026ocyroe,
  title={Ocyroe: Learning and Verifying Draft Trees for Long-Horizon Speculative Decoding},
  author={Zeng, Hui and Wei, Xinran and Hou, Wenxuan and Wei, Zixiang and Xiang, Xuwen and Li, Hui and Zheng, Tianyang and Ju, Fusong and Xia, Huanhuan and Yang, Pengfei},
  journal={arXiv preprint arXiv:2612.26162},
  year={2026}
}
```
