"""MoE-CORE: two-tier centered Accuracy / F1 benchmark over four capability clusters.

    Clusters: stem, knowledge, general, long

    Scheduled intermediate MoE-CORE (7 tasks, evaluated at track.core_steps):
      stem      (prior 0.40): arc_easy, arc_challenge
      knowledge (prior 0.20): triviaqa
      general   (prior 0.25): hellaswag, lambada_openai, piqa
      long      (prior 0.15): swde
      Within each cluster d, task weights are inverse-SE: u_{d,t} proportional to SE_t^{-1},
      where SE_t = 0.5 / (sqrt(N_{eff,t}) * (1 - c_t)). Across clusters, sparse-cluster noise is
      dampened via W_d proportional to alpha_d * SE_d^{-1/2}, where SE_d = sqrt(sum_t (u_{d,t} SE_t)^2).

    Final MoE-CORE (15 tasks, evaluated on the final checkpoint):
      stem      (0.35): mmlu_stem_cf, arc_easy, arc_challenge, sciq
      knowledge (0.25): triviaqa, squad, mmlu_nonstem_cf, wikidata_qa, jeopardy
      general   (0.25): hellaswag, lambada_openai, piqa
      long      (0.15): ruler_mk_niah_4k, swde, fda_doc_f1
      Within each cluster d, task weights are inverse-SE: u_{d,t} proportional to SE_t^{-1}.
      Length-extrapolation RULER S-NIAH-1 at 8,192 tokens and 0-shot WinoGrande are reported in
      `probes` and excluded from the composite score.
"""
from collections import Counter
import math
import re
import string

CLUSTERS = ("stem", "knowledge", "general", "long")

MID_SPECS = {
    "stem": (
        ("arc_easy", 2376, 0.25),
        ("arc_challenge", 1172, 0.25),
    ),
    "knowledge": (
        ("triviaqa", 11313, 0.0),
    ),
    "general": (
        ("hellaswag", 10042, 0.25),
        ("lambada_openai", 5153, 0.0),
        ("piqa", 1838, 0.50),
    ),
    "long": (
        ("swde", 408, 0.0),
    ),
}
MID_ALPHA = {"stem": 0.40, "knowledge": 0.20, "general": 0.25, "long": 0.15}

FINAL_SPECS = {
    "stem": (
        ("mmlu_stem_cf", 3018, 0.25),
        ("arc_easy", 2376, 0.25),
        ("arc_challenge", 1172, 0.25),
        ("sciq", 1000, 0.25),
    ),
    "knowledge": (
        ("triviaqa", 11313, 0.0),
        ("squad", 10570, 0.0),
        ("mmlu_nonstem_cf", 11024, 0.25),
        ("wikidata_qa", 5000, 0.0),
        ("jeopardy", 2117, 0.0),
    ),
    "general": (
        ("hellaswag", 10042, 0.25),
        ("lambada_openai", 5153, 0.0),
        ("piqa", 1838, 0.50),
    ),
    "long": (
        ("ruler_mk_niah_4k", 500, 0.0),
        ("swde", 408, 0.0),
        ("fda_doc_f1", 314, 0.0),
    ),
}
FINAL_CLUSTER_WEIGHTS = {"stem": 0.35, "knowledge": 0.25, "general": 0.25, "long": 0.15}
PROBES = ("ruler_niah_8k", "winogrande")

_PUNCT = set(string.punctuation)
_ARTICLES = re.compile(r"\b(a|an|the)\b", re.UNICODE)


def normalize_answer(text):
    """Standard SQuAD v1.1 normalization: lowercase, strip punctuation, drop articles, collapse whitespace."""
    lowered = text.lower()
    no_punct = "".join(ch for ch in lowered if ch not in _PUNCT)
    no_articles = _ARTICLES.sub(" ", no_punct)
    return " ".join(no_articles.split())


def exact_match(prediction, ground_truth):
    return float(normalize_answer(prediction) == normalize_answer(ground_truth))


def token_f1(prediction, ground_truth):
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(ground_truth).split()
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(gold_tokens)
    same = sum(common.values())
    if same == 0:
        return 0.0
    precision = same / len(pred_tokens)
    recall = same / len(gold_tokens)
    return 2.0 * precision * recall / (precision + recall)


def task_se(n_eff, chance):
    return 0.5 / (math.sqrt(n_eff) * (1.0 - chance))


def _build_weights(specs, cluster_weights=None, alpha=None):
    within = {}
    cluster_se = {}
    entries = []
    for cluster in CLUSTERS:
        items = specs[cluster]
        ses = {name: task_se(n_eff, chance) for name, n_eff, chance in items}
        inv_sum = sum(1.0 / s for s in ses.values())
        u = {name: (1.0 / s) / inv_sum for name, s in ses.items()}
        within[cluster] = u
        cluster_se[cluster] = math.sqrt(sum((u[name] * ses[name]) ** 2 for name in u))
        entries.extend(name for name, _, _ in items)
    if cluster_weights is None:
        raw = {c: alpha[c] * (cluster_se[c] ** -0.5) for c in CLUSTERS}
        total = sum(raw.values())
        cluster_weights = {c: raw[c] / total for c in CLUSTERS}
    else:
        cluster_weights = dict(cluster_weights)
    flat = {name: cluster_weights[c] * u[name] for c, u in within.items() for name in u}
    return tuple(entries), cluster_weights, within, flat


MID_ENTRIES, MID_CLUSTER_WEIGHTS, MID_TASK_CLUSTER_WEIGHTS, MID_WEIGHTS = _build_weights(
    MID_SPECS, alpha=MID_ALPHA
)
FINAL_ENTRIES, _, FINAL_TASK_CLUSTER_WEIGHTS, FINAL_WEIGHTS = _build_weights(
    FINAL_SPECS, cluster_weights=FINAL_CLUSTER_WEIGHTS
)
ENTRIES = FINAL_ENTRIES


def _aggregate(source, entries, cluster_weights, within_weights, flat_weights):
    if any(k not in source for k in entries):
        missing = [k for k in entries if k not in source]
        raise ValueError(f"MoE-CORE missing entries: {missing}")
    centered = {k: float(source[k]) for k in entries}
    clusters = {
        c: sum(within_weights[c][k] * centered[k] for k in within_weights[c])
        for c in CLUSTERS
    }
    composite = sum(flat_weights[k] * centered[k] for k in entries)
    assert math.isclose(composite, sum(cluster_weights[c] * clusters[c] for c in CLUSTERS), rel_tol=1e-12, abs_tol=1e-12)
    return composite, clusters, centered


def mid_core_from_centered(centered_map, *, probes=None, ruler_probe=None):
    """Compute scheduled 7-task intermediate MoE-CORE from a centered task dictionary."""
    composite, clusters, centered = _aggregate(
        centered_map, MID_ENTRIES, MID_CLUSTER_WEIGHTS, MID_TASK_CLUSTER_WEIGHTS, MID_WEIGHTS
    )
    probe_out = dict(probes or {})
    if ruler_probe and "8192" in ruler_probe and "ruler_niah_8k" not in probe_out:
        probe_out["ruler_niah_8k"] = float(ruler_probe["8192"])
    out = dict(moe_core=composite, clusters=clusters, centered=centered, probes=probe_out)
    if ruler_probe is not None:
        out["ruler_probe"] = {k: float(v) for k, v in ruler_probe.items()}
    elif "ruler_niah_8k" in probe_out:
        out["ruler_probe"] = {"8192": float(probe_out["ruler_niah_8k"])}
    return out


def final_core_from_centered(centered_map, *, probes):
    """Compute final 15-task MoE-CORE from a centered task dictionary and unscored probes."""
    if any(k not in probes for k in PROBES):
        missing = [k for k in PROBES if k not in probes]
        raise ValueError(f"Final MoE-CORE missing probes: {missing}")
    composite, clusters, centered = _aggregate(
        centered_map, FINAL_ENTRIES, FINAL_CLUSTER_WEIGHTS, FINAL_TASK_CLUSTER_WEIGHTS, FINAL_WEIGHTS
    )
    return dict(
        moe_core=composite,
        clusters=clusters,
        centered=centered,
        probes={k: float(probes[k]) for k in PROBES},
    )


def mid_core(short, ruler, recall):
    if "swde" not in recall:
        raise ValueError("Intermediate MoE-CORE needs recall['swde']")
    merged = dict(short["centered"])
    merged["swde"] = recall["swde"]
    ruler_probe = {"8192": ruler["8192"]} if "8192" in ruler else {}
    probes = {"ruler_niah_8k": ruler["8192"]} if "8192" in ruler else {}
    return mid_core_from_centered(merged, probes=probes, ruler_probe=ruler_probe)


def final_core(short, ruler, recall):
    if "ruler_mk_niah_4k" not in ruler or any(k not in recall for k in ("swde", "fda_doc_f1")):
        raise ValueError("Final MoE-CORE needs ruler_mk_niah_4k, swde and fda_doc_f1")
    merged = dict(short["centered"])
    merged["ruler_mk_niah_4k"] = ruler["ruler_mk_niah_4k"]
    merged["swde"] = recall["swde"]
    merged["fda_doc_f1"] = recall["fda_doc_f1"]
    short_probes = short.get("probes") or {}
    if "8192" not in ruler or "winogrande" not in short_probes:
        raise ValueError("Final MoE-CORE needs probes ruler['8192'] and short['probes']['winogrande']")
    probes = {"ruler_niah_8k": ruler["8192"], "winogrande": short_probes["winogrande"]}
    return final_core_from_centered(merged, probes=probes)


def moe_core(short, ruler, recall, *, final=True):
    return final_core(short, ruler, recall) if final else mid_core(short, ruler, recall)
