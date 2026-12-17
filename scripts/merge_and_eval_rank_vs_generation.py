"""
Hypothesis 5: do TIES-Merging's T5-Base results hold under a different evaluation metric?

The paper scores every model with RANK CLASSIFICATION: the model never writes an answer, it only
picks whichever answer choice it gives the highest probability. Here every model is scored on the
same examples in two ways:

  rank_acc      the paper's metric (rank classification, exactly as in the authors' code)
  gen_exact     GREEDY GENERATION: the model writes its answer freely, and it counts only if the
                text matches the correct answer choice (ignoring case, spacing and end punctuation)
  gen_nearest   lenient generation: the written text is mapped to the most similar answer choice
  valid_rate    fraction of generated answers that are one of the allowed answer choices
  empty_rate    fraction of generated answers that are empty
  repeat_rate   fraction of generated answers that are repetitive loops
  no_eos_rate   fraction of generated answers that never stopped (hit the 64-token limit)
  agree_rate    fraction where the generated answer is the same choice rank classification picked

Models: pretrained (zero-shot), finetuned (each task's own model), average, task_arithmetic, ties.
Lambda for task_arithmetic and ties is chosen on the validation split, as in the paper, once using
the paper's metric and once using generation; both chosen models are then scored on the test split.

Run from /workspace/ties-merging after `source /workspace/ties.sh`:
    python scripts/merge_and_eval_rank_vs_generation.py                       # everything (about 1-2 hours on the GPU)
    python scripts/merge_and_eval_rank_vs_generation.py --methods finetuned   # one method
Results: /workspace/results/h5/results.json, summary.md, and per-example predictions in preds/.
Finished parts are skipped on rerun.
"""
import sys, os, re, json, time, argparse, difflib

sys.path.insert(0, os.getcwd())
import torch

from src.train.TrainingConfig import TrainingConfig
from src.model.ModelConfig import ModelConfig
from src.model.load_model import construct_model, loadCheckpoint_intoModel
from src.data.dataset_readers import get_datasetReader
from src.data.Batcher import Batcher
from src.data.PytorchDataset import PytorchDataset
from src.utils.merge_utils import state_dict_to_vector, vector_to_state_dict

TASKS = ["paws", "qasc", "quartz", "story_cloze", "wiki_qa", "winogrande", "wsc"]
CKPT_DIR = os.environ.get("CKPT_DIR", "/workspace/checkpoints/t5base_ft")
# T5 ties the encoder/decoder embeddings to transformer.shared.weight, so the authors leave them out of
# the task vectors (same list as load_t5 in src/utils/merge_utils.py).
REMOVE_KEYS = ["transformer.encoder.embed_tokens.weight", "transformer.decoder.embed_tokens.weight"]
TIES_TOPK = 20  # keep the top 20% of each task vector, as in the README's TIES command


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ----------------------------------------------------------------------------- scoring helpers
def norm(s):
    s = re.sub(r"\s+", " ", s.lower()).strip()
    return s.strip(" .!?,;:\"'")


def nearest_choice(gen, choices):
    g = norm(gen)
    ratios = [difflib.SequenceMatcher(None, g, norm(c)).ratio() for c in choices]
    return max(range(len(choices)), key=lambda i: ratios[i])


def is_repetitive(txt):
    w = txt.split()
    if len(w) < 6:
        return False
    tri = [tuple(w[i : i + 3]) for i in range(len(w) - 2)]
    return len(set(tri)) / len(tri) < 0.5


# ----------------------------------------------------------------------------- evaluation
_READERS = {}


def get_reader(task):
    if task not in _READERS:
        _READERS[task] = get_datasetReader(
            task,
            {"few_shot_random_seed": None, "num_val_samples": 32,
             "max_datapoints_per_dataset_without_templates": None},
        )
    return _READERS[task]


@torch.no_grad()
def evaluate_task(model, tokenizer, task, split, args, device, pred_path=None):
    """Score one model on one task with both metrics, on exactly the same examples."""
    model.eval()
    batcher = Batcher(
        get_reader(task),
        lambda ds: PytorchDataset(ds, tokenizer, device),
        train_batchSize=None, eval_batchSize=args.eval_bs, world_size=None, device=device,
    )
    use_bf16 = device.type == "cuda"
    eos = tokenizer.eos_token_id
    c = dict(n=0, rank=0, exact=0, nearest=0, valid=0, empty=0, repeat=0, no_eos=0, agree=0)
    rows = []
    limit = args.max_val_examples if split == "validation" else args.max_examples
    for batch in batcher.get_evalBatches(split, 0):  # template 0, as in configs/t5_base.json
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            rank_pred, _, _, _ = model.predict_mulChoice(batch, False)
            gen_ids, gen_txt = model.generate(batch, args.max_gen_len)
        labels = batch["lbl"].tolist()
        for i, lbl in enumerate(labels):
            choices = batch["answer_choices"][i]
            g = gen_txt[i]
            normed = [norm(x) for x in choices]
            exact_idx = normed.index(norm(g)) if norm(g) in normed else None
            near = nearest_choice(g, choices)
            c["n"] += 1
            c["rank"] += rank_pred[i] == lbl
            c["exact"] += exact_idx == lbl
            c["nearest"] += near == lbl
            c["valid"] += exact_idx is not None
            c["empty"] += norm(g) == ""
            c["repeat"] += is_repetitive(g)
            c["no_eos"] += eos not in gen_ids[i]
            c["agree"] += exact_idx == rank_pred[i]
            if pred_path:
                rows.append({"idx": batch["idx"][i], "input": batch["input"][i], "choices": choices,
                             "label": lbl, "rank_pred": rank_pred[i], "generated": g})
            if limit and c["n"] >= limit:
                break
        if limit and c["n"] >= limit:
            break
    n = max(c["n"], 1)
    if pred_path:
        os.makedirs(os.path.dirname(pred_path), exist_ok=True)
        with open(pred_path, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    return {
        "n": c["n"], "rank_acc": c["rank"] / n, "gen_exact": c["exact"] / n,
        "gen_nearest": c["nearest"] / n, "valid_rate": c["valid"] / n, "empty_rate": c["empty"] / n,
        "repeat_rate": c["repeat"] / n, "no_eos_rate": c["no_eos"] / n, "agree_rate": c["agree"] / n,
    }


def evaluate_all(model, tokenizer, tasks, split, args, device, pred_dir=None):
    per_task = {}
    for t in tasks:
        pred_path = os.path.join(pred_dir, f"{t}.jsonl") if pred_dir else None
        per_task[t] = evaluate_task(model, tokenizer, t, split, args, device, pred_path)
        log(f"    {t:12s} rank {per_task[t]['rank_acc']:.3f}  gen {per_task[t]['gen_exact']:.3f}"
            f"  valid {per_task[t]['valid_rate']:.3f}")
    keys = [k for k in per_task[tasks[0]] if k != "n"]
    avg = {k: sum(per_task[t][k] for t in tasks) / len(tasks) for k in keys}
    return {"per_task": per_task, "average": avg}


# ----------------------------------------------------------------------------- merging
def load_task_vectors(tasks, ptm_sd):
    """Stack (finetuned - pretrained) for each task into one [num_tasks, num_params] tensor.
    Loads one checkpoint at a time to keep memory low (load_t5 keeps all of them at once)."""
    first = torch.load(os.path.join(CKPT_DIR, tasks[0], "best.pt"), map_location="cpu")
    ptm = {}
    for k, v in first.items():
        pv = ptm_sd[k]
        ptm[k] = pv[: v.shape[0]] if pv.shape != v.shape else pv  # same slicing as load_t5
    del first
    flat_ptm = state_dict_to_vector(ptm, REMOVE_KEYS)
    tv = torch.empty(len(tasks), flat_ptm.numel())
    reference = None
    for i, t in enumerate(tasks):
        sd = torch.load(os.path.join(CKPT_DIR, t, "best.pt"), map_location="cpu")
        assert set(sd) == set(ptm), f"{t}: parameter names differ from the other checkpoints"
        tv[i] = state_dict_to_vector(sd, REMOVE_KEYS) - flat_ptm
        if reference is None:
            reference = sd
        else:
            del sd
    return flat_ptm, tv, reference


def ties_merge(tv, k=TIES_TOPK, chunk=20_000_000):
    """TIES-Merging (trim top-k%, elect sign by total mass, disjoint mean). Same maths as
    merge_methods('topk', tv, k, 'mass', 'dis-mean') in src/utils/merge_utils.py, done in column
    chunks so it fits in memory next to everything else."""
    n, d = tv.shape
    kk = d - int(d * k / 100)
    thresh = torch.stack([tv[i].abs().kthvalue(kk).values for i in range(n)])[:, None]
    signs = torch.empty(d)
    for s in range(0, d, chunk):
        blk = tv[:, s : s + chunk]
        trimmed = blk * (blk.abs() >= thresh)
        signs[s : s + chunk] = torch.sign(trimmed.sum(0))
    signs[signs == 0] = torch.sign(signs.sum())  # resolve_zero_signs(..., "majority")
    merged = torch.empty(d)
    for s in range(0, d, chunk):
        blk = tv[:, s : s + chunk]
        trimmed = blk * (blk.abs() >= thresh)
        sg = signs[s : s + chunk][None]
        keep = torch.where(sg > 0, trimmed > 0, trimmed < 0)
        sel = trimmed * keep
        merged[s : s + chunk] = sel.sum(0) / torch.clamp((sel != 0).sum(0).float(), min=1)
    return merged


def frange(a, b, step):
    out, x = [], a
    while x <= b + 1e-9:
        out.append(round(x, 1))
        x += step
    return out


# ----------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--methods", nargs="+",
                   default=["finetuned", "pretrained", "average", "task_arithmetic", "ties"])
    p.add_argument("--tasks", nargs="+", default=TASKS)
    p.add_argument("--out_dir", default="/workspace/results/h5")
    p.add_argument("--eval_bs", type=int, default=64)
    p.add_argument("--max_gen_len", type=int, default=64)
    p.add_argument("--max_examples", type=int, default=None, help="cap per task on test (for quick tests)")
    p.add_argument("--max_val_examples", type=int, default=None, help="cap per task on validation")
    p.add_argument("--ta_lambdas", default="0.1,1.0,0.1", help="start,end,step (README: 0.1 to 1.0)")
    p.add_argument("--ties_lambdas", default="0.8,2.5,0.1", help="start,end,step (README: 0.8 to 2.5)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    device = torch.device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)
    res_path = os.path.join(args.out_dir, "results.json")
    results = json.load(open(res_path)) if os.path.exists(res_path) else {}

    def save():
        json.dump(results, open(res_path, "w"), indent=1)
        write_summary(results, args.tasks, os.path.join(args.out_dir, "summary.md"))

    cfg = TrainingConfig(config_filepaths=["configs/t5_base.json"], kwargs={}, create_expDir=False)
    mcfg = ModelConfig(configDict_toInitializeFrom=cfg.get_dict())
    model, tokenizer, _ = construct_model(mcfg.pretrained_model, mcfg.peft_method, mcfg.max_seq_len,
                                          device="cpu", model_config=mcfg)
    ptm_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.to(device)
    log(f"Device {device}; tasks {args.tasks}; methods {args.methods}")

    def load_sd(sd):
        loadCheckpoint_intoModel({k: v for k, v in sd.items()}, model)

    # --- pretrained (zero-shot) and each task's own fine-tuned model
    for method in [m for m in args.methods if m in ("pretrained", "finetuned")]:
        if method in results:
            log(f"[{method}] already done, skipping"); continue
        log(f"[{method}] test split")
        if method == "pretrained":
            load_sd({k: ptm_sd[k] for k in ptm_sd})
            out = evaluate_all(model, tokenizer, args.tasks, "test", args, device,
                               os.path.join(args.out_dir, "preds", method))
        else:
            per_task = {}
            for t in args.tasks:
                load_sd(torch.load(os.path.join(CKPT_DIR, t, "best.pt"), map_location="cpu"))
                per_task[t] = evaluate_all(model, tokenizer, [t], "test", args, device,
                                           os.path.join(args.out_dir, "preds", method))["per_task"][t]
            keys = [k for k in per_task[args.tasks[0]] if k != "n"]
            out = {"per_task": per_task,
                   "average": {k: sum(per_task[t][k] for t in args.tasks) / len(args.tasks) for k in keys}}
        results[method] = {"test": out}
        save()

    # --- merged models
    merge_methods_wanted = [m for m in args.methods if m in ("average", "task_arithmetic", "ties")]
    if all(m in results and "test" in results[m] for m in merge_methods_wanted):
        merge_methods_wanted = []
    if merge_methods_wanted:
        log("Loading the 7 fine-tuned models and building task vectors")
        flat_ptm, tv, reference = load_task_vectors(args.tasks, ptm_sd)

    def build(direction, lam):
        return vector_to_state_dict(flat_ptm + lam * direction, reference, REMOVE_KEYS)

    for method in merge_methods_wanted:
        if method in results and "test" in results[method]:
            log(f"[{method}] already done, skipping"); continue
        if method == "average":
            # mean of the fine-tuned models = pretrained + mean of task vectors
            log("[average] test split")
            load_sd(build(tv.mean(0), 1.0))
            results[method] = {"test": evaluate_all(model, tokenizer, args.tasks, "test", args, device,
                                                     os.path.join(args.out_dir, "preds", method)),
                               "lambda": None}
            save(); continue

        direction = tv.sum(0) if method == "task_arithmetic" else ties_merge(tv)
        a, b, s = (float(x) for x in (args.ta_lambdas if method == "task_arithmetic" else args.ties_lambdas).split(","))
        sweep = results.setdefault(method, {}).setdefault("validation_sweep", {})
        for lam in frange(a, b, s):
            key = f"{lam:.1f}"
            if key in sweep:
                continue
            log(f"[{method}] validation, lambda {key}")
            load_sd(build(direction, lam))
            sweep[key] = evaluate_all(model, tokenizer, args.tasks, "validation", args, device)
            save()
        best_rank = max(sweep, key=lambda k: sweep[k]["average"]["rank_acc"])
        best_gen = max(sweep, key=lambda k: sweep[k]["average"]["gen_exact"])
        results[method]["lambda_by_rank"] = float(best_rank)
        results[method]["lambda_by_gen"] = float(best_gen)
        log(f"[{method}] best lambda: {best_rank} by rank classification, {best_gen} by generation")
        for tag, lam in (("test", best_rank), ("test_lambda_by_gen", best_gen)):
            if tag == "test_lambda_by_gen" and best_gen == best_rank:
                continue
            log(f"[{method}] test split, lambda {lam}")
            load_sd(build(direction, float(lam)))
            results[method][tag] = evaluate_all(model, tokenizer, args.tasks, "test", args, device,
                                                os.path.join(args.out_dir, "preds", f"{method}_lam{lam}"))
            save()
    save()
    log(f"Done. Summary: {os.path.join(args.out_dir, 'summary.md')}")


def write_summary(results, tasks, path):
    order = ["pretrained", "finetuned", "average", "task_arithmetic", "ties"]
    lines = ["# H5: rank classification vs greedy generation (test split, %)", "",
             "| Model | lambda | Rank-classification acc (paper's metric) | Generation exact-match acc | "
             "Generation nearest-choice acc | Valid-answer rate | Empty | Repetitive |",
             "|---|---|---|---|---|---|---|---|"]
    per_task = ["", "## Per task (rank / generation exact)", "",
                "| Model | " + " | ".join(tasks) + " |", "|---|" + "---|" * len(tasks)]
    for m in order:
        r = results.get(m)
        if not r:
            continue
        for tag, lam_key in (("test", "lambda_by_rank"), ("test_lambda_by_gen", "lambda_by_gen")):
            if tag not in r:
                continue
            a = r[tag]["average"]
            lam = r.get(lam_key, "")
            name = m + (" (lambda chosen by generation)" if tag == "test_lambda_by_gen" else "")
            lines.append(f"| {name} | {lam if lam is not None else ''} | {100*a['rank_acc']:.1f} | "
                         f"{100*a['gen_exact']:.1f} | {100*a['gen_nearest']:.1f} | {100*a['valid_rate']:.1f} | "
                         f"{100*a['empty_rate']:.1f} | {100*a['repeat_rate']:.1f} |")
            pt = r[tag]["per_task"]
            per_task.append(f"| {name} | " + " | ".join(
                f"{100*pt[t]['rank_acc']:.1f} / {100*pt[t]['gen_exact']:.1f}" if t in pt else "" for t in tasks) + " |")
    open(path, "w").write("\n".join(lines + per_task) + "\n")


if __name__ == "__main__":
    main()
