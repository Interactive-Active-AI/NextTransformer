"""Regenerate the documentation pages and README charts derived from results/ and configs/.

    python docs/scripts/generate.py           # rewrite the generated files
    python docs/scripts/generate.py --check   # exit 1 when a generated file is out of date (CI)

Writes docs/src/content/docs/methods/zoo.md, methods/configurations.md and moe/results.md, the Dense and MoE results
charts in .github/assets/readme/, and the generated blocks (`<!-- generated:leaderboard -->`,
`<!-- generated:moe-leaderboard -->`, `<!-- generated:model-zoo -->`, `<!-- generated:moe-results -->`) in
results/leaderboard.md, README.md and README.zh-CN.md.
"""
import argparse, html, json, math, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from nexttransformer.export_run import CARD_ALIASES, method_labels, summary  # noqa: E402
from nexttransformer.arena import arena_only_runs  # noqa: E402

DOCS = ROOT/"docs/src/content/docs"
REPO_FILE = "https://github.com/Interactive-Active-AI/NextTransformer/blob/main/"
SITE = "https://interactive-active-ai.github.io/NextTransformer/"
FAMILIES = ["baseline", "looped", "sparse", "linear", "residual", "hybrid", "others"]
TITLE = {"baseline": "Baseline", "looped": "Looped", "sparse": "Sparse", "linear": "Linear", "residual": "Residual",
         "hybrid": "Hybrid", "others": "Others"}
ASSETS = ROOT/".github/assets/readme"
START, END = "<!-- generated:leaderboard -->", "<!-- /generated:leaderboard -->"
MOE = ROOT/"moe"
MOE_START, MOE_END = "<!-- generated:moe-results -->", "<!-- /generated:moe-results -->"
MOE_LB_START, MOE_LB_END = "<!-- generated:moe-leaderboard -->", "<!-- /generated:moe-leaderboard -->"
MOE_FAMILY = {
    "baseline": "baseline",
    "hc": "residual", "mhc": "residual", "simplehc": "residual", "ihc": "residual", "more": "residual",
    "looped_moe": "looped", "loopmoe_full": "looped", "mor": "looped",
    "gated_deltanet": "hybrid", "gdn2": "hybrid", "kda_plus": "hybrid", "mamba3_siso": "hybrid",
}
def load(path): return json.loads(path.read_text())


def arena_only_methods():
    """Methods whose published runs all belong to arena-only entries: shown in the arena, not with the results."""
    hidden, runs = arena_only_runs(), [load(p) for p in (ROOT/"results/runs").glob("*.json")]
    return {r["methodId"] for r in runs if r["id"] in hidden} - {r["methodId"] for r in runs if r["id"] not in hidden}


def zoo(chinese=False):
    cards = [load(p) for p in (ROOT/"results/methods").glob("*.json")]
    arena_only = arena_only_methods()
    published = {p.stem for p in (ROOT/"results/runs").glob("*.json")} - arena_only
    rows = []
    for c in sorted(cards, key=lambda c: (FAMILIES.index(c["family"]), c.get("order", 99), c["id"])):
        paper = f"[{c['paperTitle']}]({c['paperUrl']})" if c.get("paperUrl") else c.get("paperTitle", "")
        status = ("published" if c["id"] in published else "arena only" if c["id"] in arena_only
                  else "coming soon" if c.get("status") == "pending" else "registered")
        family = FAMILY_ZH[c["family"]] if chinese else TITLE[c["family"]]
        if chinese:
            status = {"published": "已发布", "arena only": "仅竞技场", "coming soon": "待发布", "registered": "已注册"}[status]
        name = METHOD_LABELS.get(c["id"], c["name"])
        rows.append(f"| {family} | {name} (`{c['id']}`) | {paper} | {status} |")
    if chinese:
        return f"""---
title: 模型库
description: 按模型族浏览已注册的架构、论文和结果状态。
---

当前共有 {len(cards)} 张模型卡。各方法在同一骨干上校准至相同训练算力。在[观测站]({SITE}#atlas)选择模型可查看结构图、曲线和模型卡。“已注册”表示已有配置与模型卡，尚无公开运行结果；“仅竞技场”表示结果只在[竞技场]({SITE}#arena)展示，不进入排行榜。

| 模型族 | 方法 | 论文 | 结果 |
|---|---|---|---|
{chr(10).join(rows)}

训练配置见[模型配置](../configurations/)。新增架构请参见[编写插件](../../guides/plugins/)。
"""
    return f"""---
title: Model zoo
description: Every method in NextTransformer, by family.
---

NextTransformer has {len(cards)} model cards in seven families. Every method runs in the same shell and is calibrated to
the same training compute. Open a method in the [observatory]({SITE}#atlas) for its architecture diagram, curves and
model card; "registered" methods have a card and a configuration but no published run, and "arena only" results are
shown in the [arena]({SITE}#arena), not on the leaderboard.

| Family | Method | Paper | Result |
|---|---|---|---|
{chr(10).join(rows)}

See the [configuration reference](../configurations/) for training configurations. Add your own as a [plugin](../../guides/plugins/).
"""


def dense_groups(path):
    """Parameter groups of a dense reference, split as `GPT.num_scaling_params` does and checked against its proof."""
    config = load(ROOT/path)
    m = config["model"]
    width, heads, layers, ffn = m["width"], m["heads"], m["layers"], m["mlp_width"]
    vocab = -(-m["vocab_size"]//64)*64
    ve_layers = sum(i % 2 == (layers - 1) % 2 for i in range(layers))
    pattern = m["window_pattern"]
    full_layers = sum(pattern[i % len(pattern)] == "L" or i == layers - 1 for i in range(layers))
    groups = {"blocks": layers*(4*width*width + 2*width*ffn) + ve_layers*12*heads, "wte": vocab*width,
              "lm_head": vocab*width, "value_embeds": ve_layers*vocab*width, "scalars": 2*layers + 24 + 2}
    groups["total"] = sum(groups.values())
    proof = load((ROOT/path).parent/config["calibration"]["cost_record"])
    if groups["total"] != proof["parameters"]:
        raise ValueError(f"{path}: parameter groups sum to {groups['total']:,}, its cost proof to {proof['parameters']:,}")
    return groups, dict(width=width, vocab=vocab, layers=layers, ve_layers=ve_layers, full_layers=full_layers)


def parameter_groups(chinese=False):
    """The parameter-group table of the two dense references and the facts quoted around it."""
    (full, f), (anchor, a) = dense_groups("configs/baseline/dense_full.json"), dense_groups("configs/others/dense.json")
    if f["ve_layers"] != a["ve_layers"]: raise ValueError("the dense references differ in value-embedding tables")
    names = {"blocks": ("Transformer 块（`transformer.h`，含 value embedding 门控）",
                        "Transformer blocks (`transformer.h`, including value-embedding gates)"),
             "wte": ("词嵌入（`wte`）", "Token embedding (`wte`)"),
             "lm_head": ("输出头（`lm_head`）", "Output head (`lm_head`)"),
             "value_embeds": (f"Value embedding（`value_embeds`，{f['ve_layers']} 张表）",
                              f"Value embeddings (`value_embeds`, {f['ve_layers']} tables)"),
             "scalars": ("标量", "Scalars"), "total": ("**合计**", "**Total**")}
    rows = ["| 分组 | `dense_full`（基线） | `dense`（SSSL 锚点） |" if chinese
            else "| Group | `dense_full` (Baseline) | `dense` (SSSL anchor) |", "|---|---:|---:|"]
    for key, (zh, en) in names.items():
        mark = "**" if key == "total" else ""
        rows.append(f"| {zh if chinese else en} | {mark}{full[key]:,}{mark} | {mark}{anchor[key]:,}{mark} |")
    return dict(table="\n".join(rows), share=100*full["value_embeds"]/full["total"], vocab=f["vocab"], width=f["width"],
                full=f, anchor=a)


def configurations(chinese=False):
    # The sources guide also documents the output-normalization reference used by ELU-Norm.
    documented = {p.stem for p in (ROOT/"results/methods").glob("*.json")} | {"elu_norm"}
    rows = []
    for family in FAMILIES:
        for path in sorted((ROOT/"configs"/family).glob("*.json")):
            if CARD_ALIASES.get(path.stem, path.stem) not in documented:
                continue
            config = load(path)
            calibration = config["calibration"]
            proof = load((path.parent/calibration["cost_record"]).resolve())
            stages = []
            for stage in proof["stages"]:
                if not stages or stages[-1] != stage["stage"]: stages.append(stage["stage"])
            method = "`dense` (SSSL)" if path.stem == "dense" else f"`{path.stem}`"
            label = FAMILY_ZH[family] if chinese else family
            rows.append(f"| {label} | {method} | {proof['physical_layers']} | {proof['selected_ffn']:,} | "
                        f"{proof['parameters']:,} | {calibration['flops_per_token']/1e9:.6f} | "
                        f"{100*calibration['relative_error']:+.3f}% | {', '.join(stages)} |")
    g = parameter_groups(chinese)
    if chinese:
        return f"""---
title: 模型配置
description: 公开模型及其文档所列参考配置的结构、参数量与审计计算量。
---

表中方法的准入配置位于 `configs/<family>/<method>.json`，并指向当前凭证集中的对应文件。下表直接从配置与凭证生成。每个输入 token 的训练 GFLOPs 相对 SSSL 锚点 4.67239832544785 计算偏差；参数量是校准的结果。

| 模型族 | 方法 | 物理块数 | FFN 宽度 | 参数量 | GFLOPs/token | 相对 SSSL | 训练阶段 ID |
|---|---|---:|---:|---:|---:|---:|---|
{chr(10).join(rows)}

循环方法跨轮复用物理块，展开后的深度会大于表内块数，详见[方法来源与实现](../sources/)。各阶段按更新次数加权。DSA、QSA、Seer 和 QSA 混合架构先做 512 步稠密预热，Ouro 在最后 1,024 步仅训练退出门。Huginn 按固定种子逐步采样深度，凭证枚举了全部 46,875 次采样。

## 参数构成

上表的参数量中，value embedding 查找表占了很大一部分。两个稠密参考模型的参数按 `nexttransformer/models/backbone.py` 中 `GPT.num_scaling_params` 的分组拆分如下。各分组由配置推算，合计与成本凭证中的参数量一致：

{g['table']}

每张 value embedding 表是 {g['vocab']:,} × {g['width']:,} 的查找表，每隔一层配置一张，最后一层总有一张。这些表合计占基线参数量的 {g['share']:.1f}%，但算力账本对查表不计 FLOPs，反向每张表每 token 只计 {g['width']:,} FLOPs，而每 token 的总算力约为 4.67 GFLOPs。因此参数量不反映每 token 的算力：`kda_hybrid` 没有 value embedding，在同等算力下比其他混合方法少约 0.6B 参数。token 与参数的比例随计入的分组而变化。

排行榜上的稠密基线和算力锚点是两个不同的模型。基线是 `dense_full`，{g['full']['layers']} 层全部使用完整因果注意力。所有方法校准对齐的锚点是 `dense`，共 {g['anchor']['layers']} 层，按 SSSL 模式每三层短滑动窗口注意力（每个 token 最多可见 513 个 token）接一层完整因果注意力，最后一层总是完整注意力，因此只有 {g['anchor']['full_layers']} 层看到完整上下文，详见[模型外壳](../../protocol/model-shell/)。文档其他位置所说的“约 1.4B 参数”是全部分组的合计。

## 阅读配置

`model` 定义模型结构，`protocol` 给出准入协议及其指纹。`calibration` 保存每 token 的审计算力及偏差、方法的源码指纹、用于审计的 PyTorch 构建和凭证路径。配置由 `python -m nexttransformer.protocol.calibrate` 写入，再由 `admit_config` 检查；请通过校准流程更新。

SSSL、MoR、LoopFormer 和 Circle Loop 的历史原生配置位于 `configs/native/`，采用历史矩阵 FLOPs 核算。
"""
    return f"""---
title: Configurations
description: Admitted shapes, parameters and audited compute for the documented models and their reference configurations.
---

Each method in the table has an admitted configuration, `configs/<family>/<method>.json`, and a cost proof in the current
proof set. The table is generated from those files: physical blocks, FFN width, independent parameters, audited training
GFLOPs per input token and the deviation from the SSSL anchor (4.67239832544785). Parameters are outcomes, not controls.

| Family | Method | Blocks | FFN | Parameters | GFLOPs / token | vs SSSL | Stages |
|---|---|---:|---:|---:|---:|---:|---|
{chr(10).join(rows)}

Blocks count physical layers; looped methods reuse them across loops, so their unfolded depth is larger (see the
[source notes](../sources/)). Multi-stage methods weight each stage by its updates: DSA, QSA, Seer and the QSA hybrid run
512 dense burn-in updates before sparse training; Ouro trains its exit gate alone for the final 1,024 updates; Huginn
samples a depth per update from a fixed seed, and its proof enumerates all 46,875 samples.

## Parameter groups

Value-embedding tables account for a large share of the parameter counts above. The two dense references split as
follows, using the groups of `GPT.num_scaling_params` in `nexttransformer/models/backbone.py`. The groups are derived
from the configurations, and their totals match the parameter counts in the cost proofs:

{g['table']}

Each value-embedding table is a {g['vocab']:,} × {g['width']:,} lookup on alternating layers, the last layer included.
Together they hold {g['share']:.1f}% of the Baseline's parameters, yet the cost ledger charges no FLOPs for the lookup
and {g['width']:,} FLOPs per token per table for its backward, against about 4.67 GFLOPs per token in total. Parameter
counts therefore do not track per-token compute: `kda_hybrid` has no value embeddings and about 0.6B fewer parameters
than the other hybrids at the same compute. Ratios of tokens to parameters change with the groups they count.

The leaderboard's Dense Baseline and the compute anchor are different models. The Baseline is `dense_full`, with full
causal attention in all {g['full']['layers']} layers. The anchor that every method is calibrated against is `dense`, with
{g['anchor']['layers']} layers in the SSSL pattern: three short sliding-window layers (at most 513 visible tokens) to one
full causal layer, and the last layer always full, so {g['anchor']['full_layers']} layers see the whole context (see the
[model shell](../../protocol/model-shell/)). The "about 1.4B parameters" quoted elsewhere in the documentation is the
total over all groups.

## Reading a configuration

A configuration holds the model fields (`model`), the protocol it is admitted under (`protocol`, with its fingerprint)
and the calibration record (`calibration`: the audited FLOPs per token and their deviation, the method's source
fingerprint, the PyTorch build of the audit and the path of the cost proof). Configurations are written by
`python -m nexttransformer.protocol.calibrate` and checked by `admit_config`; never edit them by hand.

The historical native track (SSSL, MoR, LoopFormer, Circle Loop) keeps its own configurations under `configs/native/`,
with the historical matrix-FLOPs accounting.
"""


COLOR = {"baseline": "#7A8288", "looped": "#8B5CF6", "sparse": "#E5607E", "linear": "#3F7FD9", "residual": "#33456E",
         "hybrid": "#F07856", "others": "#D99A2B"}
FAMILY_ZH = {"baseline": "基线", "looped": "循环", "sparse": "稀疏", "linear": "线性", "residual": "残差", "hybrid": "混合", "others": "其他"}
METHOD_LABELS = method_labels()


def finished():
    """Finished runs with their card, final validation BPB and CORE (x100)."""
    cards = {c["id"]: c for c in (load(p) for p in (ROOT/"results/methods").glob("*.json"))}
    rows, hidden = [], arena_only_runs()
    for path in sorted((ROOT/"results/runs").glob("*.json")):
        r = load(path)
        if r["status"] != "finished" or r["id"] in hidden: continue
        card = cards[CARD_ALIASES.get(r["methodId"], r["methodId"])]
        rows.append({"method": r["methodId"], "id": r["id"], "name": METHOD_LABELS.get(card["id"], card["name"]), "family": card["family"], "bpb": r["val"][-1]["value"],
                     "core": 100*r["core"][-1]["value"], "base": bool(r.get("baselineAcceptance"))})
    rows.sort(key=lambda r: (-r["core"], r["method"], r["id"]))
    previous_core = None
    for position, row in enumerate(rows, 1):
        # The observatory ranks unrounded CORE and gives equal scores the same rank.
        if previous_core is None or abs(row["core"] - previous_core) > 1e-10:
            rank = position
        row["rank"] = rank
        previous_core = row["core"]
    return rows


def render_chart(rows, zh, title, subtitle, heads, base_label, families, tick, right=760, cols=None):
    """Shared SVG horizontal bar chart card for Dense and MoE leaderboard snapshots."""
    base = next(r for r in rows if r["base"])
    width, top, step, left = 980, 172, 24, 300
    c1, c2, c3 = (right + 52, right + 132, width - 36) if cols is None else cols
    mn, mx = min(r["core"] for r in rows), max(r["core"] for r in rows)
    lo, hi = tick * math.floor(mn / tick - 1), tick * math.ceil(mx / tick)
    if hi <= lo:
        hi = lo + tick
    x = lambda v: left + (v-lo)/(hi-lo)*(right-left)
    height = top + step*len(rows) + 40
    font = "'Avenir Next','Segoe UI',-apple-system,Helvetica,Arial,'PingFang SC','Microsoft YaHei',sans-serif"
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" font-family="{font}">',
           f'<rect x="1" y="1" width="{width-2}" height="{height-2}" rx="26" fill="#FFFFFF" stroke="#E6E9EE" stroke-width="1.5"/>',
           f'<text x="36" y="56" font-size="25" font-weight="700" fill="#262C33">{html.escape(title)}</text>',
           f'<text x="36" y="84" font-size="14.5" fill="#6B7480">{html.escape(subtitle)}</text>']
    lx = 36
    for family in families:
        label = FAMILY_ZH[family] if zh else family.title()
        out.append(f'<rect x="{lx}" y="104" width="11" height="11" rx="3" fill="{COLOR[family]}"/>'
                   f'<text x="{lx+17}" y="114" font-size="13" font-weight="600" fill="#5A646E">{label}</text>')
        lx += 17 + 8*len(label) + 26 if not zh else 17 + 14*len(label) + 26
    for text, cx in zip(heads, (c1, c2, c3)):
        out.append(f'<text x="{cx}" y="{top-12}" font-size="12.5" font-weight="700" fill="#8A939C" text-anchor="end">{html.escape(text)}</text>')
    for i, r in enumerate(rows):
        y = top + i*step
        if r["base"]: out.append(f'<rect x="20" y="{y}" width="{width-40}" height="{step}" rx="8" fill="#FBF2F3"/>')
        elif i % 2: out.append(f'<rect x="20" y="{y}" width="{width-40}" height="{step}" rx="8" fill="#F7F8FA"/>')
        weight = "700" if r["base"] else "500"
        name = html.escape(r["name"])
        delta = r["core"] - base["core"]
        dtext = "—" if r["base"] else ("±0.00" if abs(delta) < 0.005 else f"{delta:+.2f}".replace("-", "−"))
        dcolor = "#8A939C" if r["base"] or delta < 0.005 else "#3F7FD9"
        out.append(f'<text x="44" y="{y+16.5}" font-size="12" font-weight="600" fill="#A2AAB3" text-anchor="end">{r["rank"]}</text>'
                   f'<circle cx="58" cy="{y+12}" r="4.5" fill="{COLOR[r["family"]]}"/>'
                   f'<text x="70" y="{y+16.5}" font-size="14" font-weight="{weight}" fill="#2F363D">{name}</text>'
                   f'<rect x="{left}" y="{y+6}" width="{x(r["core"])-left:.1f}" height="12" rx="6" fill="{COLOR[r["family"]]}" opacity="{1 if r["base"] else .9}"/>'
                   f'<text x="{c1}" y="{y+16.5}" font-size="14" font-weight="{weight}" fill="#2F363D" text-anchor="end">{r["core"]:.2f}</text>'
                   f'<text x="{c2}" y="{y+16.5}" font-size="13.5" font-weight="700" fill="{dcolor}" text-anchor="end">{dtext}</text>'
                   f'<text x="{c3}" y="{y+16.5}" font-size="13.5" fill="#5A646E" text-anchor="end">{r["bpb"]:.4f}</text>')
    bx, bottom = x(base["core"]), top + step*len(rows)
    out.append(f'<line x1="{bx:.1f}" y1="{top-28}" x2="{bx:.1f}" y2="{bottom+4}" stroke="#CA6F6F" stroke-width="1.5" stroke-dasharray="4 4"/>'
               f'<text x="{bx:.1f}" y="{top-34}" font-size="12.5" font-weight="700" fill="#CA6F6F" text-anchor="middle">{html.escape(base_label)}</text>')
    for v in range(lo, hi+1, tick):
        out.append(f'<text x="{x(v):.1f}" y="{bottom+22}" font-size="12" fill="#A2AAB3" text-anchor="middle">{v}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def chart(lang):
    """SVG bar chart of CORE at the final update for every finished run, with the Dense Baseline marked."""
    zh, rows = lang == "zh", finished()
    base = next(r for r in rows if r["base"])
    title = "第 46,875 次更新时的 CORE" if zh else "CORE at update 46,875"
    subtitle = (f"{len(rows)} 个已完成运行 · 单种子 · CORE 越高越好" if zh
                else f"{len(rows)} completed runs · single seed · higher CORE is better")
    heads = ("CORE ×100", "差值", "验证 BPB") if zh else ("CORE ×100", "vs Dense", "Val BPB")
    return render_chart(rows, zh, title, subtitle, heads, f"Dense {base['core']:.2f}",
                        ("baseline", "looped", "sparse", "linear", "residual", "hybrid", "others"), 5)


def snapshot(chinese):
    """The README block: the results chart and its caption."""
    n = len(finished())
    if chinese:
        return (f'<a href="{SITE}#leaderboard"><img src=".github/assets/readme/results-zh.svg" '
                f'alt="全部 {n} 个运行在第 46,875 次更新时的 CORE，与 Dense Baseline 对比" width="100%"></a>\n\n'
                f"[完整排行榜]({SITE}docs/zh-cn/results/leaderboard/) · [训练回放]({SITE}#leaderboard)")
    return (f'<a href="{SITE}#leaderboard"><img src=".github/assets/readme/results-en.svg" '
            f'alt="CORE at update 46,875 for all {n} runs, against the Dense Baseline" width="100%"></a>\n\n'
            f"[Full leaderboard]({SITE}docs/results/leaderboard/) · [Training replay]({SITE}#leaderboard)")


def moe_tracks():
    """Budget facts come from the admitted baseline even when a different method leads."""
    tracks = []
    for baseline_path in sorted((MOE / "configs").glob("*/baseline.json")):
        cfg = load(baseline_path)
        name = cfg["track"]["name"]
        track = cfg["track"]
        tracks.append(dict(name=name, width=track["width"], updates=track["updates"],
                           tokens=track["updates"] * track["rows_per_update"] * cfg["protocol"]["sequence_len"],
                           main=name.endswith("-240tpp")))
    return sorted(tracks, key=lambda t: (not t["main"], t["width"]))


def moe_results(chinese=False):
    """Preserve the documentation address and track anchors as entry points into the observatory."""
    title = "MoE 结果" if chinese else "MoE results"
    intro = ("在观测站的 Leaderboard、Results 和 Model atlas 中可以切换 Dense 与 MoE。"
             "MoE 主榜按 240 TPP 的两个档位分别排名。" if chinese else
             "Choose Dense or MoE in the observatory’s Leaderboard, Results and Model atlas. "
             "The main MoE comparison ranks each 240 TPP budget independently.")
    description = ("按训练预算查看 MoE 榜单、学习曲线、任务分数和模型配置。" if chinese else
                   "Explore MoE rankings, learning curves, task scores and model configurations by training budget.")
    out = ["---", f"title: {title}", f"description: {description}", "---", "", intro]
    for t in moe_tracks():
        name = t["name"]
        heading = f"d{t['width']} · 240 TPP" if t["main"] else name
        budget = ("Marin 原始参考预算" if chinese else "Original Marin reference budget") if not t["main"] else "240 TPP"
        labels = ("榜单", "曲线与任务分数", "模型配置") if chinese else ("Leaderboard", "Curves and task scores", "Model atlas")
        links = " · ".join(f"[{label}]({SITE}#{view}?track={name})"
                           for label, view in zip(labels, ("leaderboard", "results", "atlas")))
        out.extend(["", f"## {heading}", "", f"{budget} · {t['updates']:,} updates · {t['tokens']/1e9:.2f}B tokens", "", links])
    out += ["", ("榜单取最后一次完整评测的 MoE-CORE 和六源宏平均验证 BPB。训练曲线展示计划内评测和抽样验证。"
                 "原始记录与审计可从模型卡打开。" if chinese else
                 "Rankings use the separate final MoE-CORE evaluation and full six-source macro BPB. "
                 "Curves use scheduled task evaluations and sampled validation. Model cards link to the run and audit.")]
    return "\n".join(out) + "\n"


def moe_finished(track_name):
    """Audited published MoE runs on one track, ranked by final MoE-CORE (x100)."""
    rows = []
    for config_path in sorted((MOE / "configs" / track_name).glob("*.json")):
        cfg = load(config_path)
        key = cfg["model"]["method"]
        if cfg["track"]["name"] != track_name or cfg["calibration"]["status"] != "admitted":
            continue
        record_path = MOE / "results" / track_name / f"{key}.json"
        audit_path = MOE / "evidence/audits" / track_name / f"{key}.json"
        if not (record_path.is_file() and audit_path.is_file()):
            continue
        record, audit = load(record_path), load(audit_path)
        updates = cfg["track"]["updates"]
        tokens = updates * cfg["track"]["rows_per_update"] * cfg["protocol"]["sequence_len"]
        final = record.get("final", {})
        core_val, bpb_val = final.get("moe_core"), final.get("val_macro_bpb")
        if (audit.get("passed") is not True
                or record.get("audit") != f"moe/evidence/audits/{track_name}/{key}.json"
                or record.get("track") != track_name or audit.get("track") != track_name
                or record.get("method") != key or audit.get("method") != key
                or record.get("model_hash") != cfg["model_hash"] or audit.get("model_hash") != cfg["model_hash"]
                or audit.get("protocol_hash") != record.get("protocol_hash")
                or audit.get("track_hash") != cfg["track_hash"]
                or record.get("tokens") != tokens or audit.get("input_tokens") != tokens
                or audit.get("updates") != updates
                or not (isinstance(core_val, (int, float)) and math.isfinite(core_val))
                or not (isinstance(bpb_val, (int, float)) and math.isfinite(bpb_val))):
            continue
        plugin_path = MOE / "methods" / key / "method.json"
        plugin = load(plugin_path) if plugin_path.is_file() else {}
        name = "MoE Baseline" if key == "baseline" else METHOD_LABELS.get(key, plugin.get("title", record["name"]))
        family = plugin.get("family") if plugin.get("family") in COLOR else MOE_FAMILY.get(key, "others")
        rows.append({"method": key, "name": name, "family": family, "bpb": bpb_val,
                     "core": 100 * core_val, "base": key == "baseline"})
    rows.sort(key=lambda r: (-r["core"], r["method"]))
    previous_core = None
    for position, row in enumerate(rows, 1):
        if previous_core is None or abs(row["core"] - previous_core) > 1e-10:
            rank = position
        row["rank"] = rank
        previous_core = row["core"]
    return rows


def moe_leaderboard_tracks():
    """Main 240 TPP tracks that have audited published results including the baseline."""
    tracks = []
    for t in moe_tracks():
        if not t["main"]:
            continue
        rows = moe_finished(t["name"])
        if any(r["base"] for r in rows):
            tracks.append((t, rows))
    return tracks


def moe_chart(track, lang, rows=None):
    """SVG bar chart of final MoE-CORE for one 240 TPP MoE track, with its MoE Baseline marked."""
    zh = lang == "zh"
    rows = moe_finished(track["name"]) if rows is None else rows
    base = next(r for r in rows if r["base"])
    span = max(r["core"] for r in rows) - min(r["core"] for r in rows)
    tick = 1 if span <= 5 else (2 if span <= 12 else 5)
    present = {r["family"] for r in rows}
    families = tuple(f for f in ("baseline", "looped", "sparse", "linear", "residual", "hybrid", "others") if f in present)
    title = f"MoE-CORE · d{track['width']} · 240 TPP"
    subtitle = (f"{len(rows)} 个已完成运行 · {track['updates']:,} 步 · {track['tokens']/1e9:.2f}B tokens · MoE-CORE 越高越好" if zh
                else f"{len(rows)} completed runs · {track['updates']:,} updates · {track['tokens']/1e9:.2f}B tokens · higher MoE-CORE is better")
    heads = ("MoE-CORE", "差值", "验证 BPB") if zh else ("MoE-CORE", "vs Baseline", "Val BPB")
    return render_chart(rows, zh, title, subtitle, heads, f"Baseline {base['core']:.2f}", families, tick,
                        right=746, cols=(802, 880, 944))


def moe_leaderboard_snapshot(chinese):
    """The README MoE results block: one SVG snapshot per 240 TPP track and its caption."""
    lang = "zh" if chinese else "en"
    tracks = moe_leaderboard_tracks()
    blocks, links = [], []
    for t, rows in tracks:
        name, w, n = t["name"], t["width"], len(rows)
        alt = (f"全部 {n} 个运行在 d{w}（240 TPP，{t['updates']:,} 步）时的 MoE-CORE，与 MoE Baseline 对比" if chinese
               else f"MoE-CORE on d{w} (240 TPP) at update {t['updates']:,} for all {n} runs, against the MoE Baseline")
        blocks.append(f'<a href="{SITE}#leaderboard?track={name}"><img src=".github/assets/readme/results-moe-{name}-{lang}.svg" '
                      f'alt="{alt}" width="100%"></a>')
        links.append(f"[d{w} 榜单]({SITE}#leaderboard?track={name})" if chinese
                     else f"[d{w} leaderboard]({SITE}#leaderboard?track={name})")
    if chinese:
        links += [f"[MoE 结果]({SITE}docs/zh-cn/moe/results/)", "[MoE 协议](#moe-赛道)"]
    else:
        links += [f"[MoE results]({SITE}docs/moe/results/)", "[MoE protocol](#the-moe-track)"]
    blocks.append(" · ".join(links))
    return "\n\n".join(blocks)


def moe_snapshot(chinese):
    out = ["| 240 TPP 榜单 | 更新步数 | 输入 tokens | 观测站入口 |" if chinese else
           "| 240 TPP leaderboard | Updates | Input tokens | Observatory views |",
           "|---|---:|---:|---|"]
    atlas, results = ("模型配置", "曲线与评测") if chinese else ("Model atlas", "Curves and evaluations")
    for t in moe_tracks():
        if t["main"]:
            name = t["name"]
            out.append(f"| [d{t['width']}]({SITE}#leaderboard?track={name}) | {t['updates']:,} | "
                       f"{t['tokens']/1e9:.2f}B | [{atlas}]({SITE}#atlas?track={name}) · [{results}]({SITE}#results?track={name}) |")
    return "\n".join(out)


def splice(text, block, start=START, end=END):
    before, rest = text.split(start, 1)
    return before + start + "\n" + block + "\n" + end + rest.split(end, 1)[1]


def readme_sections(path, chinese):
    arena_only = arena_only_methods()
    cards = sorted((card for card in (load(p) for p in (ROOT / "results/methods").glob("*.json")) if card["id"] not in arena_only),
                   key=lambda card: (card.get("order", 99), card["id"]))
    table = ["| 模型族 | 模型 |" if chinese else "| Family | Models |", "|---|---|"]
    for family in ("baseline", "residual", "looped", "sparse", "linear", "hybrid", "others"):
        label = TITLE[family]
        alt = FAMILY_ZH[family] if chinese else label
        badge = f'<img src="https://img.shields.io/badge/{label}-{COLOR[family][1:]}?style=flat-square" alt="{alt}">'
        names = [METHOD_LABELS.get(card["id"], card["name"]) + (r"\*" if card.get("status") == "pending" else "")
                 for card in cards if card["family"] == family]
        table.append(f"| {badge} | {' · '.join(names)} |")
    text = splice(path.read_text(), snapshot(chinese))
    text = splice(text, moe_leaderboard_snapshot(chinese), MOE_LB_START, MOE_LB_END)
    text = splice(text, "\n".join(table), "<!-- generated:model-zoo -->", "<!-- /generated:model-zoo -->")
    return splice(text, moe_snapshot(chinese), MOE_START, MOE_END)


def chinese_leaderboard(table):
    lines = table.splitlines()
    lines[0] = "| 模型 | 模型族 | 验证 BPB ↓ | Δ BPB | CORE ↑ | Δ CORE | 训练 GFLOPs/token |"
    for i in range(2, len(lines)):
        cells = lines[i].split("|")
        cells[2] = " " + FAMILY_ZH[cells[2].strip()] + " "
        lines[i] = "|".join(cells)
    return "\n".join(lines)


def outputs():
    table = summary()
    docs_table = table.replace("](results/runs/", f"]({REPO_FILE}results/runs/")
    leaderboard, readme, readme_zh = DOCS/"results/leaderboard.md", ROOT/"README.md", ROOT/"README.zh-CN.md"
    zh = DOCS / "zh-cn"
    zh_leaderboard = zh / "results/leaderboard.md"
    moe_charts = {
        ASSETS / f"results-moe-{t['name']}-{lang}.svg": moe_chart(t, lang, rows)
        for t, rows in moe_leaderboard_tracks() for lang in ("en", "zh")
    }
    return {DOCS/"methods/zoo.md": zoo(), DOCS/"methods/configurations.md": configurations(),
            zh/"methods/zoo.md": zoo(True), zh/"methods/configurations.md": configurations(True),
            DOCS/"moe/results.md": moe_results(), zh/"moe/results.md": moe_results(True),
            zh_leaderboard: splice(zh_leaderboard.read_text(), chinese_leaderboard(docs_table)),
            leaderboard: splice(leaderboard.read_text(), docs_table),
            readme: readme_sections(readme, False),
            readme_zh: readme_sections(readme_zh, True),
            ASSETS/"results-en.svg": chart("en"), ASSETS/"results-zh.svg": chart("zh"),
            **moe_charts}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="fail when a generated file is out of date")
    args = ap.parse_args()
    files = outputs()
    stale = [path for path, text in files.items() if not path.exists() or path.read_text() != text]
    if args.check:
        pages = {p.relative_to(DOCS).with_suffix("") for p in DOCS.rglob("*") if p.suffix in {".md", ".mdx"}}
        missing = [p for p in sorted(pages) if p.parts[0] != "zh-cn" and Path("zh-cn") / p not in pages]
        if missing:
            sys.exit("Missing Chinese documentation: " + ", ".join(map(str, missing)))
        for path in stale: print(f"out of date: {path.relative_to(ROOT)} (run python docs/scripts/generate.py)")
        sys.exit(1 if stale else 0)
    for path in stale:
        path.write_text(files[path])
    print(f"updated {len(stale)} file(s)" if stale else "all generated files are up to date")


if __name__ == "__main__":
    main()
