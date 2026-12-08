"""RULER needle-in-a-haystack evaluation (Hsieh et al., 2024, arXiv 2404.06654).

Final MoE-CORE scores RULER Multi-Key NIAH-2 (`ruler_mk_niah_4k`, 4,096 tokens, 500 samples) where the entire
haystack consists of distractor key-value needles ("One of the special magic numbers for {key} is: {value}."),
preventing single-needle saturation at 4K context. RULER S-NIAH-1 at 8,192 tokens (`data/ruler_niah_single_1.json`)
is evaluated as an unscored length-extrapolation probe at both scheduled and final evaluations.

Both prompt tables are deterministically generated once with `wonderwords==3.0.1` and the dolma2 tokenizer and
committed under `moe/evaluation/data/`, so evaluation requires no extra runtime packages and every method scores
identical prompts.
"""
import argparse
import json
from pathlib import Path
import random
import re

import torch
import torch.distributed as dist

from moe.evaluation.generate import greedy
from moe.tokenizer import EOT, Dolma2Tokenizer

DATA_DIR = Path(__file__).resolve().parent / "data"
SINGLE_DATA = DATA_DIR / "ruler_niah_single_1.json"
MULTIKEY_DATA = DATA_DIR / "ruler_niah_multikey_2.json"
SCORED_LENGTH = 4096
PROBE_LENGTHS = (8192,)
SAMPLES = 500
TOKENS_TO_GENERATE = 128      # RULER's budget, used to size the haystack
MAX_NEW_TOKENS = 32
HAYSTACK = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again."
NEEDLE = "One of the special magic numbers for {key} is: {value}."
TEMPLATE = ("A special magic number is hidden within the following text. Make sure to memorize it. I will quiz you "
            "about the number afterwards.\n{context}\nWhat is the special magic number for {query} mentioned in the "
            "provided text?")
GEN_PREFIX = "The special magic number for {query} mentioned in the provided text is"


def render(key, value, index, lines):
    sentences = [HAYSTACK] * lines
    sentences.insert(index, NEEDLE.format(key=key, value=value))
    question = TEMPLATE.format(context="\n".join(sentences), query=key)
    return question + " " + GEN_PREFIX.format(query=key)


def render_multikey_2(adjs, nouns, sample_idx, key, value, index, lines, length=SCORED_LENGTH, seed=42):
    drng = random.Random(f"ruler-niah-multikey-2/distractors/{length}/{seed}/{sample_idx}")
    sentences = []
    while len(sentences) < lines:
        dk = f"{drng.choice(adjs)}-{drng.choice(nouns)}"
        if dk == key:
            continue
        dv = str(drng.randint(10 ** 6, 10 ** 7 - 1))
        sentences.append(NEEDLE.format(key=dk, value=dv))
    sentences.insert(index, NEEDLE.format(key=key, value=value))
    question = TEMPLATE.format(context="\n".join(sentences), query=key)
    return question + " " + GEN_PREFIX.format(query=key)


def postprocess(text):
    return re.sub(r"[\x00-\x1f]", "\n", text.strip()).strip()


def build(tokenizer, words, lengths=(2048, 4096, 8192), samples=SAMPLES, seed=42):
    out = {}
    for length in lengths:
        rng = random.Random(f"ruler-niah-single-1/{length}/{seed}")
        incremental = 25 if length >= 4096 else 5

        def draw(lines):
            key = rng.choice(words)
            value = str(rng.randint(10 ** 6, 10 ** 7 - 1))
            return key, value, rng.randrange(lines)

        lines = incremental
        while True:
            key, value, index = draw(lines)
            total = 1 + len(tokenizer.encode(render(key, value, index, lines) + " " + value))
            if total + TOKENS_TO_GENERATE > length:
                lines -= incremental
                break
            lines += incremental
        rows = []
        for _ in range(samples):
            used = lines
            while used > 0:
                key, value, index = draw(used)
                if 1 + len(tokenizer.encode(render(key, value, index, used))) + TOKENS_TO_GENERATE <= length:
                    rows.append([key, value, index, used])
                    break
                used -= incremental
        out[str(length)] = rows
    return out


def build_multikey_2(tokenizer, adjs, nouns, length=SCORED_LENGTH, samples=SAMPLES, seed=42):
    words = sorted({f"{a}-{n}" for a in adjs for n in nouns})
    rng = random.Random(f"ruler-niah-multikey-2/{length}/{seed}")
    incremental = 10

    def draw(lines):
        key = rng.choice(words)
        value = str(rng.randint(10 ** 6, 10 ** 7 - 1))
        return key, value, rng.randrange(lines)

    lines = incremental
    while True:
        key, value, index = draw(lines)
        total = 1 + len(tokenizer.encode(render_multikey_2(adjs, nouns, 0, key, value, index, lines, length, seed) + " " + value))
        if total + TOKENS_TO_GENERATE > length:
            lines -= incremental
            break
        lines += incremental
    rows = []
    for sample_idx in range(samples):
        used = lines
        while used > 0:
            key, value, index = draw(used)
            prompt = render_multikey_2(adjs, nouns, sample_idx, key, value, index, used, length, seed)
            if 1 + len(tokenizer.encode(prompt)) + TOKENS_TO_GENERATE <= length:
                rows.append([sample_idx, key, value, index, used])
                break
            used -= 2
    return {str(length): rows}


def samples():
    return json.loads(SINGLE_DATA.read_text())


def multikey_samples():
    return json.loads(MULTIKEY_DATA.read_text())


def _score_prompts(model, tokenizer, prompt_texts, gold_values, device, batch_size):
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    mine = list(range(rank, len(prompt_texts), world))
    prompts = tokenizer.encode([prompt_texts[i] for i in mine], prepend=EOT) if mine else []

    def found(j, generated):
        return gold_values[mine[j]].lower() in tokenizer.decode(generated).lower()

    outputs = greedy(model, prompts, device, max_new_tokens=MAX_NEW_TOKENS, batch_size=batch_size,
                     done=found, vocab=min(tokenizer.vocab_size, model.config.vocab_size))
    correct = torch.zeros(len(prompt_texts), device=device)
    for i, ids in zip(mine, outputs):
        prediction = postprocess(tokenizer.decode([t for t in ids if t != EOT]))
        correct[i] = float(gold_values[i].lower() in prediction.lower())
    if world > 1:
        dist.all_reduce(correct)
    return correct.mean().item()


@torch.no_grad()
def evaluate(model, device, *, final=True, limit=None, batch_size=8):
    tokenizer = Dolma2Tokenizer()
    capacity = model.cos.size(1)
    result = {}
    if final and SCORED_LENGTH <= capacity:
        mk = multikey_samples()
        adjs, nouns, seed = mk["adjectives"], mk["nouns"], mk.get("seed", 42)
        rows = mk["samples"][str(SCORED_LENGTH)][:limit]
        texts = [render_multikey_2(adjs, nouns, *row, length=SCORED_LENGTH, seed=seed) for row in rows]
        values = [row[2] for row in rows]
        result["ruler_mk_niah_4k"] = _score_prompts(model, tokenizer, texts, values, device, batch_size)
    single_table = samples()["samples"]
    for length in PROBE_LENGTHS:
        if length > capacity:
            continue
        rows = single_table[str(length)][:limit]
        texts = [render(*row) for row in rows]
        values = [row[1] for row in rows]
        result[str(length)] = _score_prompts(model, tokenizer, texts, values, device, batch_size)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("build",))
    p.parse_args(argv)
    import importlib.metadata
    import wonderwords
    r = wonderwords.RandomWord()
    adjs = sorted(set(r._categories["adjectives"]))
    nouns = sorted(set(r._categories["nouns"]))
    words = sorted({f"{a}-{n}" for a in adjs for n in nouns})
    tok = Dolma2Tokenizer()
    ver = importlib.metadata.version("wonderwords")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    single = dict(task="ruler_niah_single_1", source="lm-evaluation-harness lm_eval/tasks/ruler (NVIDIA RULER)",
                  tokenizer="dolma2", wonderwords=ver,
                  fields=["key", "value", "needle_line", "haystack_lines"], samples=build(tok, words))
    SINGLE_DATA.write_text(json.dumps(single, separators=(",", ":")) + "\n")
    mk2 = dict(task="ruler_niah_multikey_2",
               source="lm-evaluation-harness lm_eval/tasks/ruler (NVIDIA RULER niah_multikey_2)",
               tokenizer="dolma2", wonderwords=ver, seed=42, adjectives=adjs, nouns=nouns,
               fields=["sample_idx", "key", "value", "needle_line", "haystack_lines"],
               samples=build_multikey_2(tok, adjs, nouns))
    MULTIKEY_DATA.write_text(json.dumps(mk2, separators=(",", ":")) + "\n")
    print("single:", {k: (len(v), v[0][3]) for k, v in single["samples"].items()})
    print("multikey_2:", {k: (len(v), v[0][4]) for k, v in mk2["samples"].items()})


if __name__ == "__main__":
    main()
