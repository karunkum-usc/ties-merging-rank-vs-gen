# Does TIES-Merging Hold Up Under Text Generation?

**Eeshani Shilamkar, Maha Aldajaani, Soham Warke, Keerthana Arunkumar**
CSCI 567 Final Project, University of Southern California, Fall 2026

We reproduce the T5-Base results of **TIES-Merging** ([Yadav et al., NeurIPS 2023](https://arxiv.org/abs/2306.01708)) and test whether its advantage over Task Arithmetic survives when the merged models must **write** their answers (greedy generation) instead of only **ranking** the answer choices (rank classification, the paper's metric).

**Short answer:** under the paper's metric, TIES is ahead of Task Arithmetic in both seeds, as in the paper. Under generation, with λ chosen for generation, **Task Arithmetic is ahead in both seeds**. Most of the gap comes from merged models giving answers in the wrong format, not from lost knowledge. We read this as moderate support for our hypothesis.

This repository is built on the authors' code ([prateeky2806/ties-merging](https://github.com/prateeky2806/ties-merging)); their original README is in [ORIGINAL_README.md](ORIGINAL_README.md).

---

## 1. Background

TIES-Merging combines several models, each fine-tuned on a different task from the same pretrained model, into one multitask model without further training. It:

1. **Trims** each task vector (fine-tuned minus pretrained weights), keeping the top 20% largest changes.
2. **Elects a sign** for each parameter, by which direction has the larger total change.
3. **Averages only the agreeing changes** (disjoint mean), scales the result by λ and adds it to the pretrained model.

The paper's language results all use **rank classification** (Appendix C.6): the model scores each candidate label and the most likely one is taken as its answer. The model never has to produce the answer itself, so a merged model could rank the correct label first and still generate something else.

## 2. Hypothesis

> The advantage of TIES-Merging over Task Arithmetic on language tasks depends on rank classification. It will disappear or reverse when the same tasks are scored with greedy autoregressive generation.

If the paper is right, TIES should stay ahead under both metrics. We change **only how models are scored**: same fine-tuned models, same merging recipes, same test sets.

**Decision rule** (fixed before running): let Δ_RC and Δ_gen be TIES minus Task Arithmetic under each metric, each with the λ chosen by that metric. We support the alternative if **Δ_gen − Δ_RC < 0 with a 95% interval that excludes 0**.

## 3. Setup

| | |
|---|---|
| Model | T5-Base |
| Tasks | PAWS, QASC, QuaRTz, Story Cloze, Wiki QA, Winogrande, WSC (template 0, as in the authors' config) |
| Fine-tuning | up to 1,000 updates per task, 1,024 examples per update (16 × 64 gradient accumulation); validation every 100 updates; early stop after 5 evaluations without improvement |
| Seeds | 42 and 2024 |
| Merging | Averaging; Task Arithmetic (λ 0.1–1.0); TIES, top 20% (λ 0.8–2.5); step 0.1. Embedding matrices left out of task vectors, as in the authors' code |
| Choosing λ | On validation, by average accuracy over tasks, **twice**: by rank classification (as the paper does) and by generation |
| Rank classification | The authors' own `predict_mulChoice`, no length normalization (as in `configs/t5_base.json`) |
| Generation | The authors' own greedy decoding, up to 64 new tokens, bf16. Correct only if the text equals the correct choice after lowercasing, collapsing spaces and stripping end punctuation (exact match) |
| Diagnostics | **Valid-answer rate** (the text is one of the allowed choices); **nearest-choice accuracy** (the text is mapped to the most similar choice) |
| References | Each task's own fine-tuned model (should score the same under both metrics, as a check on the generation setup); pretrained model as a floor |
| Compute | Jetstream2, GPU slice of about 10 GB. Fine-tuning: about 12 hours per seed. Evaluation: about 1 hour per seed |

Validation / test sizes: PAWS 8000 / 8000, QASC 32 / 894, QuaRTz 384 / 784, Story Cloze 32 / 1839, Wiki QA 2733 / 6165, Winogrande 32 / 1235, WSC 32 / 72.

## 4. Results

### Average over the 7 tasks (test split, %)

s1 = seed 42, s2 = seed 2024. "λ gen" = λ chosen by generation accuracy on validation.

| Model | λ (s1/s2) | Rank s1 | Rank s2 | Exact s1 | Exact s2 | Valid s1 | Valid s2 |
|---|---|---|---|---|---|---|---|
| Pretrained (zero-shot) | – | 53.1 | 53.1 | 0.0 | 0.0 | 0.0 | 0.0 |
| Fine-tuned (each task) | – | 80.5 | 80.9 | 80.3 | 80.7 | 99.8 | 99.8 |
| Averaging | – | 63.9 | 64.4 | 35.5 | 36.1 | 58.2 | 57.8 |
| Task Arithmetic | 0.5 / 0.4 | 71.3 | 75.5 | 51.1 | 65.7 | 68.8 | 85.1 |
| Task Arithmetic (λ gen) | 0.3 / 0.3 | 69.9 | 73.4 | **65.9** | **69.8** | 93.4 | 93.8 |
| TIES | 1.8 / 1.9 | **72.1** | **76.7** | 53.1 | 53.2 | 72.4 | 68.6 |
| TIES (λ gen) | 1.3 / 1.2 | 71.3 | 76.0 | 62.1 | 65.3 | 86.0 | 84.1 |

For reference, the paper's Table 9 (rank classification, T5-Base): TIES 73.9, Task Arithmetic 73.2, Averaging 65.9, fine-tuned 82.8.

### TIES minus Task Arithmetic (points, 95% paired-bootstrap intervals over test examples)

| Comparison | Seed | Rank classification | Generation exact match |
|---|---|---|---|
| Paper's λ | 42 | +0.8 [−1.8, +3.3] | +2.0 [−0.8, +4.6] |
| | 2024 | +1.2 [−0.5, +2.7] | −12.5 [−14.1, −10.9] |
| λ tuned for generation | 42 | +1.4 [0.0, +3.0] | −3.8 [−5.2, −2.2] |
| | 2024 | +2.7 [+1.4, +4.0] | −4.6 [−5.8, −3.3] |
| **Δ_gen − Δ_RC** | 42 | **−4.5 [−7.4, −1.8]** | |
| | 2024 | **−5.7 [−7.8, −3.7]** | |

### What we found

- **The setup is sound.** Fine-tuned models score almost the same under both metrics (80.5 → 80.3, 80.9 → 80.7) with 99.8% valid answers.
- **The reproduction holds.** Under rank classification, TIES > Task Arithmetic > Averaging in both seeds. TIES leads by +0.8 / +1.2 points, close to the paper's +0.7. Our fine-tuned models are slightly below the paper's (80.5–80.9 vs. 82.8), likely because of the 1,000-update limit.
- **The metric changes the ranking.** With λ tuned for generation, Task Arithmetic beats TIES in both seeds (−3.8 and −4.6, intervals excluding 0). The decision rule is met in both seeds.
- **The failures are mostly answer format.** At the paper's λ, TIES answers "no" to most QuaRTz questions (choices "weaker"/"stronger"): 623 of 784 in seed 42, 600 of 784 in seed 2024. In seed 2024 it also answers "no" to 1501 of 1839 Story Cloze questions. PAWS, Wiki QA and WSC have Yes/No answers, so we read this as the merged model carrying their answer style into other tasks (an interpretation, not a tested cause).
- **λ matters.** Rank accuracy is nearly flat over a wide range of λ, while generation accuracy peaks at a smaller λ and falls steeply after it. At the paper's λ alone, seed 42 shows no reversal (+2.0) while seed 2024 shows a large one (−12.5).
- **Mostly format, not knowledge.** With nearest-choice scoring at the generation-tuned λ, TIES is almost level with Task Arithmetic (−0.4 and −0.2).

Per-task results are in `results/seed42/summary.md` and `results/seed2024/summary.md`.

### Limitations

- Two seeds only; the bootstrap intervals cover test-example sampling, not seed or λ-selection noise.
- λ is chosen on only 32 validation examples for QASC, Story Cloze, Winogrande and WSC.
- Exact match penalizes answer format as well as knowledge, and nearest-choice cannot rescue "no" for "weaker/stronger".
- One model size (T5-Base) and one task set; 1,000 fine-tuning updates per task.

## 5. Repository layout

```
scripts/
  finetune_all_tasks.sh                 fine-tune T5-Base on each of the 7 tasks (seed and run name configurable)
  merge_and_eval_rank_vs_generation.py  build task vectors, merge (averaging, Task Arithmetic, TIES),
                                        sweep λ, and score every model with both metrics
  merge_with_authors_code.sh            the authors' own merge pipeline (src/ties_merging.py); not used for our results
  activate_env.sh                       activates the Python environment and sets paths (use with `source`)
  check_training_status.sh              shows training progress on the GPU machine
results/
  seed42/  seed2024/
    summary.md        results table (averages and per task)
    results.json      all numbers, including every λ in the validation sweeps
    preds/<model>/    per-example predictions (input, choices, label, rank prediction, generated text)
    eval_run.log      evaluation log
    training_logs/    fine-tuning log per task, plus summary.txt
src/, configs/        the authors' code and configs, with the small changes listed below
ORIGINAL_README.md    the authors' README
```

## 6. How to rerun

The scripts assume the layout we used on a Jetstream2 instance: code in `/workspace/ties-merging`, environment in `/workspace/ties-env`, Hugging Face cache in `/workspace/hf`, Story Cloze data in `/workspace/data/story_cloze`. Adjust these paths in `scripts/activate_env.sh`, `src/training.py` and `src/data/dataset_readers.py` for another machine.

1. **Environment:** install the packages in `requirements.txt` (see [ORIGINAL_README.md](ORIGINAL_README.md)), then:
   ```bash
   source scripts/activate_env.sh
   ```
2. **Story Cloze data:** it must be requested from its authors; place it in the folder set in `src/data/dataset_readers.py`.
3. **Fine-tune the 7 models** (about 12 hours; safe to rerun, finished tasks are skipped):
   ```bash
   SEED=42 PROJECT=t5base_ft bash scripts/finetune_all_tasks.sh
   SEED=2024 PROJECT=t5base_ft_seed2024 bash scripts/finetune_all_tasks.sh
   ```
   Each run links each task's best checkpoint to `/workspace/checkpoints/<PROJECT>/<task>/best.pt`.
4. **Merge and evaluate** (about 1 hour per seed):
   ```bash
   python scripts/merge_and_eval_rank_vs_generation.py --eval_bs 32 --out_dir /workspace/results/h5
   CKPT_DIR=/workspace/checkpoints/t5base_ft_seed2024 python scripts/merge_and_eval_rank_vs_generation.py --eval_bs 32 --out_dir /workspace/results/h5_seed2024
   ```

## 7. Not included

- **Model checkpoints** (7 tasks × 2 seeds, about 16 GB): too large for GitHub. The authors did not release T5-Base checkpoints either; they can be recreated with step 3 above.
- **Story Cloze data and its per-example predictions** (`preds/*/story_cloze.jsonl`): the dataset is only available on request, so we do not redistribute it. Story Cloze scores are still in `summary.md` and `results.json`.

## 8. Changes to the authors' code

| File | Change |
|---|---|
| `src/training.py` | `HF_HOME` no longer hard-coded to the authors' server; when evaluating a single split, the split is now passed through (the training config's `split=None` otherwise overrode it) |
| `src/data/dataset_readers.py` | Path to our Story Cloze data |
| `src/utils/merge_utils.py` | `load_dir` for T5-Base points to our fine-tuned models |

Our TIES implementation in `merge_and_eval_rank_vs_generation.py` is a memory-saving, chunked version of the authors' `merge_methods("topk", ..., 20, "mass", "dis-mean")`; we checked that the two give the same merged weights (max difference 1.2e-7).

## Acknowledgments

This work used computational resources provided by the NSF ACCESS program through Jetstream2 at Indiana University.

## Citation

The method and the original code are by Yadav et al.; please cite their paper:

```bibtex
@inproceedings{
      yadav2023tiesmerging,
      title={{TIES}-Merging: Resolving Interference When Merging Models},
      author={Prateek Yadav and Derek Tam and Leshem Choshen and Colin Raffel and Mohit Bansal},
      booktitle={Thirty-seventh Conference on Neural Information Processing Systems},
      year={2023},
      url={https://openreview.net/forum?id=xtaX3WyCj1}
}
```

The authors' code is released under the BSD 3-Clause License ([LICENSE.txt](LICENSE.txt)).
