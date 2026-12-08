"""Short-context MoE-CORE evaluation suite (scheduled 6-task subset and final 12-task suite + WinoGrande probe).

Scheduled intermediate tasks (6):
  STEM:      arc_easy (10-shot MC), arc_challenge (10-shot MC)
  Knowledge: triviaqa (3-shot generative QA, normalized EM across answer + all aliases)
  General:   hellaswag (10-shot MC), lambada_openai (0-shot teacher-forced continuation match), piqa (10-shot MC)

Additional final tasks (6, bringing short suite to 12 tasks + 1 unscored probe):
  STEM:      mmlu_stem_cf (5-shot within-subject cloze MC, 18 STEM subjects),
             sciq (0-shot cloze MC, allenai/sciq test split)
  Knowledge: squad (10-shot generative QA, SQuAD normalized token-F1),
             mmlu_nonstem_cf (5-shot within-subject cloze MC, 39 non-STEM subjects),
             wikidata_qa (10-shot generative QA, 5,000-example deterministic subsample, normalized EM),
             jeopardy (10-shot generative QA, normalized EM)
  Probe:     winogrande (0-shot schema, unscored)

Scoring invariants:
  1. Model logits are always sliced to `[:vocab]` (`100,278` real dolma2 tokens, masking padding rows).
  2. Prompts exceeding the 4,096-token context drop earliest few-shot examples first and always preserve
     the leading `<|endoftext|>` document token (`100,257`).
  3. Multiple-choice and schema options are ranked by per-UTF8-byte cross-entropy on the option tokens.
"""
import csv
import json
from pathlib import Path
import random
import time

import pyarrow.parquet as pq
import torch
import torch.distributed as dist
import torch.nn.functional as F
import yaml

from moe.data import _download, directory, sha256
from moe.evaluation.generate import greedy
from moe.evaluation.score import exact_match, token_f1
from moe.spec import PROTOCOL
from moe.tokenizer import EOT, Dolma2Tokenizer
from nexttransformer.evaluation.metrics import verify_core

SCIQ = dict(
    repo="allenai/sciq",
    revision="2c94ad3e1aafab77146f384e23536f97a4849815",
    file="data/test-00000-of-00001.parquet",
    sha256="3a719356a29b127fc54ef3c7f51a034db4bd105d5717215e8c85d2aa58d60667",
    rows=1000,
)

STEM_SUBJECTS = frozenset({
    "abstract_algebra", "astronomy", "college_biology", "college_chemistry",
    "college_computer_science", "college_mathematics", "college_physics", "computer_security",
    "conceptual_physics", "electrical_engineering", "elementary_mathematics",
    "high_school_biology", "high_school_chemistry", "high_school_computer_science",
    "high_school_mathematics", "high_school_physics", "high_school_statistics", "machine_learning",
})

MID_TASKS = ("arc_easy", "arc_challenge", "triviaqa", "hellaswag", "lambada_openai", "piqa")
FINAL_TASKS = (
    "mmlu_stem_cf", "arc_easy", "arc_challenge", "sciq",
    "triviaqa", "squad", "mmlu_nonstem_cf", "wikidata_qa", "jeopardy",
    "hellaswag", "lambada_openai", "piqa",
)
PROBE_TASKS = ("winogrande",)
TASKS = FINAL_TASKS
GEN_MAX_NEW_TOKENS = 16
MAX_BATCH_TOKENS = 32768
MAX_BATCH_SEQS = 32


def ensure_sciq(resources):
    path = directory(resources) / "eval" / "sciq.parquet"
    rank = dist.get_rank() if dist.is_initialized() else 0
    if not path.is_file():
        if rank == 0:
            path.parent.mkdir(parents=True, exist_ok=True)
            src = _download(SCIQ["file"], resources, SCIQ["repo"], SCIQ["revision"])
            if sha256(src) != SCIQ["sha256"]:
                raise ValueError("downloaded SciQ parquet differs from the pinned SHA-256")
            tmp = path.with_suffix(".parquet.tmp")
            tmp.write_bytes(src.read_bytes())
            tmp.replace(path)
        if dist.is_initialized():
            dist.barrier()
    if sha256(path) != SCIQ["sha256"]:
        raise ValueError("SciQ parquet differs from the pinned SHA-256")
    return path


def definitions(resources, *, final=True):
    bundle = Path(resources) / "eval_bundle"
    entries = {t["label"]: t for t in yaml.safe_load((bundle / "core.yaml").read_text(encoding="utf-8"))["icl_tasks"]}
    with open(bundle / "eval_meta_data.csv", encoding="utf-8") as f:
        baselines = {row["Eval Task"]: float(row["Random baseline"]) / 100 for row in csv.DictReader(f)}

    specs = {
        "arc_easy": dict(label="arc_easy", kind="mc", dataset_uri=entries["arc_easy"]["dataset_uri"],
                         num_fewshot=10, delim="\nAnswer: ", baseline=baselines["arc_easy"]),
        "arc_challenge": dict(label="arc_challenge", kind="mc", dataset_uri=entries["arc_challenge"]["dataset_uri"],
                              num_fewshot=10, delim="\nAnswer: ", baseline=baselines["arc_challenge"]),
        "hellaswag": dict(label="hellaswag", kind="mc", dataset_uri=entries["hellaswag"]["dataset_uri"],
                          num_fewshot=10, delim=" ", baseline=baselines["hellaswag"]),
        "piqa": dict(label="piqa", kind="mc", dataset_uri=entries["piqa"]["dataset_uri"],
                     num_fewshot=10, delim="\nAnswer: ", baseline=baselines["piqa"]),
        "lambada_openai": dict(label="lambada_openai", kind="lm", dataset_uri=entries["lambada_openai"]["dataset_uri"],
                               num_fewshot=0, delim=" ", baseline=0.0),
        "triviaqa": dict(label="triviaqa", kind="gen", dataset_uri="world_knowledge/triviaqa.jsonl",
                         num_fewshot=3, delim=" ", baseline=0.0, metric="em"),
        "mmlu_stem_cf": dict(label="mmlu_stem_cf", kind="mc", dataset_uri="world_knowledge/mmlu_expand.jsonl",
                             num_fewshot=5, delim="\nAnswer: ", baseline=0.25, same_category=True, stem=True),
        "mmlu_nonstem_cf": dict(label="mmlu_nonstem_cf", kind="mc", dataset_uri="world_knowledge/mmlu_expand.jsonl",
                                num_fewshot=5, delim="\nAnswer: ", baseline=0.25, same_category=True, stem=False),
        "sciq": dict(label="sciq", kind="mc", dataset_uri=None, num_fewshot=0, delim=" ", baseline=0.25),
        "squad": dict(label="squad", kind="gen", dataset_uri=entries["squad"]["dataset_uri"],
                      num_fewshot=10, delim=" ", baseline=0.0, metric="f1"),
        "wikidata_qa": dict(label="wikidata_qa", kind="gen", dataset_uri="world_knowledge/bigbench_qa_wikidata.jsonl",
                            num_fewshot=10, delim=" ", baseline=0.0, metric="em", subsample=5000),
        "jeopardy": dict(label="jeopardy", kind="gen", dataset_uri=entries["jeopardy"]["dataset_uri"],
                         num_fewshot=10, delim="\nAnswer: ", baseline=0.0, metric="em"),
        "winogrande": dict(label="winogrande", kind="schema", dataset_uri=entries["winogrande"]["dataset_uri"],
                           num_fewshot=0, delim=" ", baseline=baselines["winogrande"]),
    }
    wanted = FINAL_TASKS if final else MID_TASKS
    probes = PROBE_TASKS if final else ()
    return bundle, [specs[k] for k in wanted], [specs[k] for k in probes]


def load_task_data(resources, bundle, task):
    label = task["label"]
    if label == "sciq":
        table = pq.read_table(ensure_sciq(resources))
        questions = table.column("question").to_pylist()
        ca = table.column("correct_answer").to_pylist()
        d1 = table.column("distractor1").to_pylist()
        d2 = table.column("distractor2").to_pylist()
        d3 = table.column("distractor3").to_pylist()
        data = []
        for i, (q, c0, c1, c2, c3) in enumerate(zip(questions, ca, d1, d2, d3)):
            opts = [(c0.strip(), True), (c1.strip(), False), (c2.strip(), False), (c3.strip(), False)]
            random.Random(1337 + i).shuffle(opts)
            gold = next(j for j, (_, is_gold) in enumerate(opts) if is_gold)
            data.append(dict(query=f"Question: {q.strip()}\nAnswer:", choices=[t for t, _ in opts], gold=gold))
        return data

    with open(bundle / "eval_data" / task["dataset_uri"], encoding="utf-8") as f:
        raw = [json.loads(line) for line in f]

    if label in ("mmlu_stem_cf", "mmlu_nonstem_cf"):
        want_stem = task["stem"]
        data = [
            dict(
                query=d["query"].split("\nChoices\n")[0],
                choices=[c[3:] for c in d["choices"]],
                gold=d["gold"],
                category=d["category"],
            )
            for d in raw
            if (d["category"] in STEM_SUBJECTS) == want_stem
        ]
    elif label == "triviaqa":
        data = [
            dict(
                context=d["context"],
                continuation=d["answer"],
                answers=list(dict.fromkeys([d["answer"], *d.get("aliases", ())])),
            )
            for d in raw
        ]
    else:
        data = raw

    random.Random(1337).shuffle(data)
    if task.get("subsample"):
        data = data[:task["subsample"]]
    return data


def _sample_fewshot(pool, idx, k, *, by_category=None):
    if k <= 0:
        return []
    rng = random.Random(1234 + idx)
    if by_category is not None:
        cat = pool[idx]["category"]
        candidates = [i for i in by_category[cat] if i != idx]
    else:
        candidates = [i for i in range(len(pool)) if i != idx]
    chosen = rng.sample(candidates, min(k, len(candidates)))
    return [pool[i] for i in chosen]


def _find_common_length(seqs, direction="left"):
    min_len = min(len(s) for s in seqs)
    indices = range(min_len) if direction == "left" else range(-1, -min_len - 1, -1)
    for step, pos in enumerate(indices):
        tok = seqs[0][pos]
        if not all(s[pos] == tok for s in seqs):
            return step
    return min_len


def _crop_keep_eot(tokens, start_idx, end_idx, max_tokens):
    if len(tokens) <= max_tokens:
        return tokens, start_idx, end_idx
    crop = len(tokens) - max_tokens
    cropped = [EOT, *tokens[crop + 1:]]
    new_si = max(1, start_idx - crop)
    new_ei = max(new_si + 1, end_idx - crop)
    return cropped, new_si, min(new_ei, len(cropped))


def _render_mc_strings(item, delim, fewshot):
    prefix = "".join(f"{ex['query']}{delim}{ex['choices'][ex['gold']]}\n\n" for ex in fewshot)
    q_prefix = f"{prefix}{item['query']}{delim}"
    return q_prefix.rstrip(" "), [f"{q_prefix}{c}" for c in item["choices"]]


def _render_schema_strings(item, delim, fewshot):
    prefix = "".join(f"{ex['context_options'][ex['gold']]}{delim}{ex['continuation']}\n\n" for ex in fewshot)
    return [f"{prefix}{ctx}{delim}{item['continuation']}" for ctx in item["context_options"]]


def _render_lm_strings(item, delim, fewshot):
    prefix = "".join(f"{ex['context'].strip()}{delim}{ex['continuation']}\n\n" for ex in fewshot)
    without = f"{prefix}{item['context'].strip()}{delim}".strip()
    with_cont = f"{prefix}{item['context'].strip()}{delim}{item['continuation']}"
    return without, with_cont


def _render_gen_string(item, delim, fewshot):
    prefix = "".join(f"{ex['context'].strip()}{delim}{ex['continuation']}\n\n" for ex in fewshot)
    return f"{prefix}{item['context'].strip()}{delim}".strip()


def _iter_length_batches(seqs):
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    pos = 0
    while pos < len(order):
        # Look ahead conservatively using the longest sequence in the window
        step = min(MAX_BATCH_SEQS, len(order) - pos)
        width = len(seqs[order[pos + step - 1]])
        if width * step > MAX_BATCH_TOKENS:
            step = max(1, min(step, MAX_BATCH_TOKENS // max(1, width)))
        yield order[pos:pos + step]
        pos += step


def _evaluate_mc(model, tokenizer, tbytes, vocab, pool, indices, task, device, max_tokens):
    by_cat = None
    if task.get("same_category"):
        by_cat = {}
        for j, r in enumerate(pool):
            by_cat.setdefault(r["category"], []).append(j)

    fewshots = [_sample_fewshot(pool, idx, task["num_fewshot"], by_category=by_cat) for idx in indices]
    bases, flat_choices, counts = [], [], []
    for idx, fs in zip(indices, fewshots):
        base_s, choice_s = _render_mc_strings(pool[idx], task["delim"], fs)
        bases.append(base_s)
        flat_choices.extend(choice_s)
        counts.append(len(choice_s))

    base_tks = tokenizer.encode(bases, prepend=EOT) if bases else []
    choice_tks = tokenizer.encode(flat_choices, prepend=EOT) if flat_choices else []

    seqs, spans, owners = [], [], []
    cursor = 0
    for local_i, (idx, fs, n_ch) in enumerate(zip(indices, fewshots, counts)):
        b_tok = base_tks[local_i]
        c_toks = choice_tks[cursor:cursor + n_ch]
        cursor += n_ch
        cur_fs = fs
        while cur_fs and max(len(t) for t in c_toks) > max_tokens:
            cur_fs = cur_fs[1:]
            base_s, choice_s = _render_mc_strings(pool[idx], task["delim"], cur_fs)
            b_tok = tokenizer.encode(base_s, prepend=EOT)
            c_toks = tokenizer.encode(choice_s, prepend=EOT)
        L = len(b_tok)
        if not all(len(t) > L and t[:L] == b_tok for t in c_toks):
            L = _find_common_length(c_toks, "left")
        for c_idx, t in enumerate(c_toks):
            si, ei = min(L, len(t) - 1), len(t)
            t, si, ei = _crop_keep_eot(t, si, ei, max_tokens)
            seqs.append(t)
            spans.append((si, ei))
            owners.append((local_i, c_idx))

    choice_losses = [[float("inf")] * n_ch for n_ch in counts]
    for batch_rows in _iter_length_batches(seqs):
        width = max(len(seqs[s]) for s in batch_rows)
        ids = torch.full((len(batch_rows), width), EOT, dtype=torch.long)
        for r, s in enumerate(batch_rows):
            ids[r, :len(seqs[s])] = torch.tensor(seqs[s], dtype=torch.long)
        ids = ids.to(device)
        logits = model(ids)[:, :, :vocab]
        pred_slices, tgt_slices, lengths = [], [], []
        for r, s in enumerate(batch_rows):
            si, ei = spans[s]
            pred_slices.append(logits[r, si - 1:ei - 1, :])
            tgt_slices.append(ids[r, si:ei])
            lengths.append(ei - si)
        cat_logits = torch.cat(pred_slices, dim=0).float()
        cat_targets = torch.cat(tgt_slices, dim=0)
        nlls = F.cross_entropy(cat_logits, cat_targets, reduction="none")
        byte_lens = tbytes[cat_targets]
        offset = 0
        for s, length in zip(batch_rows, lengths):
            seg_nll = nlls[offset:offset + length]
            seg_bytes = byte_lens[offset:offset + length]
            offset += length
            total_b = seg_bytes.sum().item()
            loss_val = (seg_nll * (seg_bytes > 0)).sum().item() / total_b if total_b > 0 else seg_nll.mean().item()
            local_i, c_idx = owners[s]
            choice_losses[local_i][c_idx] = loss_val

    wins = {}
    for local_i, idx in enumerate(indices):
        losses = choice_losses[local_i]
        pred = min(range(len(losses)), key=losses.__getitem__)
        wins[idx] = float(pred == pool[idx]["gold"])
    return wins


def _evaluate_schema(model, tokenizer, tbytes, vocab, pool, indices, task, device, max_tokens):
    fewshots = [_sample_fewshot(pool, idx, task["num_fewshot"]) for idx in indices]
    flat_prompts, counts = [], []
    for idx, fs in zip(indices, fewshots):
        ps = _render_schema_strings(pool[idx], task["delim"], fs)
        flat_prompts.extend(ps)
        counts.append(len(ps))
    all_tks = tokenizer.encode(flat_prompts, prepend=EOT) if flat_prompts else []

    seqs, spans, owners = [], [], []
    cursor = 0
    for local_i, (idx, fs, n_opt) in enumerate(zip(indices, fewshots, counts)):
        opt_tks = all_tks[cursor:cursor + n_opt]
        cursor += n_opt
        cur_fs = fs
        while cur_fs and max(len(t) for t in opt_tks) > max_tokens:
            cur_fs = cur_fs[1:]
            opt_tks = tokenizer.encode(_render_schema_strings(pool[idx], task["delim"], cur_fs), prepend=EOT)
        suffix = max(1, _find_common_length(opt_tks, "right"))
        for o_idx, t in enumerate(opt_tks):
            ei = len(t)
            si = max(1, ei - suffix)
            t, si, ei = _crop_keep_eot(t, si, ei, max_tokens)
            seqs.append(t)
            spans.append((si, ei))
            owners.append((local_i, o_idx))

    opt_losses = [[float("inf")] * n_opt for n_opt in counts]
    for batch_rows in _iter_length_batches(seqs):
        width = max(len(seqs[s]) for s in batch_rows)
        ids = torch.full((len(batch_rows), width), EOT, dtype=torch.long)
        for r, s in enumerate(batch_rows):
            ids[r, :len(seqs[s])] = torch.tensor(seqs[s], dtype=torch.long)
        ids = ids.to(device)
        logits = model(ids)[:, :, :vocab]
        pred_slices, tgt_slices, lengths = [], [], []
        for r, s in enumerate(batch_rows):
            si, ei = spans[s]
            pred_slices.append(logits[r, si - 1:ei - 1, :])
            tgt_slices.append(ids[r, si:ei])
            lengths.append(ei - si)
        nlls = F.cross_entropy(torch.cat(pred_slices, dim=0).float(), torch.cat(tgt_slices, dim=0), reduction="none")
        byte_lens = tbytes[torch.cat(tgt_slices, dim=0)]
        offset = 0
        for s, length in zip(batch_rows, lengths):
            seg_nll = nlls[offset:offset + length]
            seg_bytes = byte_lens[offset:offset + length]
            offset += length
            total_b = seg_bytes.sum().item()
            loss_val = (seg_nll * (seg_bytes > 0)).sum().item() / total_b if total_b > 0 else seg_nll.mean().item()
            local_i, o_idx = owners[s]
            opt_losses[local_i][o_idx] = loss_val

    wins = {}
    for local_i, idx in enumerate(indices):
        losses = opt_losses[local_i]
        pred = min(range(len(losses)), key=losses.__getitem__)
        wins[idx] = float(pred == pool[idx]["gold"])
    return wins


def _evaluate_lm(model, tokenizer, vocab, pool, indices, task, device, max_tokens):
    fewshots = [_sample_fewshot(pool, idx, task["num_fewshot"]) for idx in indices]
    withouts, withs = [], []
    for idx, fs in zip(indices, fewshots):
        wo, wi = _render_lm_strings(pool[idx], task["delim"], fs)
        withouts.append(wo)
        withs.append(wi)
    wo_tks = tokenizer.encode(withouts, prepend=EOT) if withouts else []
    wi_tks = tokenizer.encode(withs, prepend=EOT) if withs else []

    seqs, spans = [], []
    for idx, fs, t_wo, t_wi in zip(indices, fewshots, wo_tks, wi_tks):
        cur_fs = fs
        while cur_fs and len(t_wi) > max_tokens:
            cur_fs = cur_fs[1:]
            wo, wi = _render_lm_strings(pool[idx], task["delim"], cur_fs)
            t_wo = tokenizer.encode(wo, prepend=EOT)
            t_wi = tokenizer.encode(wi, prepend=EOT)
        si, ei = len(t_wo), len(t_wi)
        t_wi, si, ei = _crop_keep_eot(t_wi, si, ei, max_tokens)
        seqs.append(t_wi)
        spans.append((si, ei))

    wins = {}
    for batch_rows in _iter_length_batches(seqs):
        width = max(len(seqs[s]) for s in batch_rows)
        ids = torch.full((len(batch_rows), width), EOT, dtype=torch.long)
        for r, s in enumerate(batch_rows):
            ids[r, :len(seqs[s])] = torch.tensor(seqs[s], dtype=torch.long)
        ids = ids.to(device)
        logits = model(ids)[:, :, :vocab]
        for r, s in enumerate(batch_rows):
            si, ei = spans[s]
            preds = logits[r, si - 1:ei - 1, :].argmax(dim=-1)
            targets = ids[r, si:ei]
            wins[indices[s]] = float(torch.all(preds == targets).item())
    return wins


def _evaluate_gen(model, tokenizer, vocab, pool, indices, task, device, max_tokens):
    budget = max(8, max_tokens - GEN_MAX_NEW_TOKENS)
    fewshots = [_sample_fewshot(pool, idx, task["num_fewshot"]) for idx in indices]
    raw_prompts = [_render_gen_string(pool[idx], task["delim"], fs) for idx, fs in zip(indices, fewshots)]
    prompt_tks = tokenizer.encode(raw_prompts, prepend=EOT) if raw_prompts else []

    prompts = []
    for idx, fs, tks in zip(indices, fewshots, prompt_tks):
        cur_fs = fs
        while cur_fs and len(tks) > budget:
            cur_fs = cur_fs[1:]
            tks = tokenizer.encode(_render_gen_string(pool[idx], task["delim"], cur_fs), prepend=EOT)
        if len(tks) > budget:
            tks = [EOT, *tks[len(tks) - budget + 1:]]
        prompts.append(tks)

    def stop(j, generated):
        return "\n" in tokenizer.decode(generated)

    outputs = greedy(model, prompts, device, max_new_tokens=GEN_MAX_NEW_TOKENS, batch_size=16, done=stop, vocab=vocab)
    wins = {}
    metric = task["metric"]
    for idx, ids in zip(indices, outputs):
        pred = tokenizer.decode([t for t in ids if t != EOT]).split("\n")[0].strip()
        item = pool[idx]
        if metric == "f1":
            wins[idx] = float(token_f1(pred, item["continuation"]))
        elif "answers" in item:
            wins[idx] = max(exact_match(pred, ans) for ans in item["answers"])
        else:
            wins[idx] = float(exact_match(pred, item["continuation"]))
    return wins


def _run_task(model, tokenizer, tbytes, vocab, resources, bundle, task, device, max_per_task, max_tokens):
    pool = load_task_data(resources, bundle, task)
    n_eval = len(pool) if max_per_task <= 0 else min(max_per_task, len(pool))
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    mine = list(range(rank, n_eval, world))
    kind = task["kind"]
    if kind == "mc":
        wins = _evaluate_mc(model, tokenizer, tbytes, vocab, pool, mine, task, device, max_tokens)
    elif kind == "schema":
        wins = _evaluate_schema(model, tokenizer, tbytes, vocab, pool, mine, task, device, max_tokens)
    elif kind == "lm":
        wins = _evaluate_lm(model, tokenizer, vocab, pool, mine, task, device, max_tokens)
    elif kind == "gen":
        wins = _evaluate_gen(model, tokenizer, vocab, pool, mine, task, device, max_tokens)
    else:
        raise ValueError(f"Unsupported task kind: {kind}")
    scores = torch.zeros(n_eval, dtype=torch.float64, device=device)
    for idx, val in wins.items():
        scores[idx] = val
    if world > 1:
        dist.all_reduce(scores)
    return scores.mean().item()


@torch.no_grad()
def evaluate(model, resources, device, *, final=True, max_per_task=-1, max_tokens=PROTOCOL.sequence_len):
    verify_core(resources)
    bundle, tasks, probe_tasks = definitions(resources, final=final)
    tokenizer = Dolma2Tokenizer()
    vocab = min(tokenizer.vocab_size, model.config.vocab_size)
    if model.config.vocab_size >= tokenizer.vocab_size:
        tbytes = tokenizer.token_bytes().to(device=device, dtype=torch.float32)
    else:
        tbytes = torch.ones(vocab, device=device, dtype=torch.float32)

    accuracy, centered = {}, {}
    started = time.monotonic()
    for task in tasks:
        acc = _run_task(model, tokenizer, tbytes, vocab, resources, bundle, task, device, max_per_task, max_tokens)
        b = task["baseline"]
        accuracy[task["label"]] = acc
        centered[task["label"]] = (acc - b) / (1.0 - b)

    probes, probe_accuracy = {}, {}
    for task in probe_tasks:
        acc = _run_task(model, tokenizer, tbytes, vocab, resources, bundle, task, device, max_per_task, max_tokens)
        b = task["baseline"]
        probe_accuracy[task["label"]] = acc
        probes[task["label"]] = (acc - b) / (1.0 - b)

    out = dict(accuracy=accuracy, centered=centered, full=max_per_task <= 0, seconds=time.monotonic() - started)
    if final:
        out["probes"] = probes
        out["probe_accuracy"] = probe_accuracy
    return out
