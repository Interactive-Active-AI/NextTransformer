"""Regenerate the documentation pages and README charts derived from results/ and configs/.

    python docs/scripts/generate.py           # rewrite the generated files
    python docs/scripts/generate.py --check   # exit 1 when a generated file is out of date (CI)

Writes the bilingual method catalog, results pages and compact README previews.
"""
import argparse, html, json, math, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from nexttransformer.export_run import CARD_ALIASES, leaderboard_rows, method_labels, ranked, summary  # noqa: E402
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


FAMILY_ZH = {"baseline": "基线", "looped": "循环", "sparse": "稀疏", "linear": "线性", "residual": "残差", "hybrid": "混合", "others": "其他"}
METHOD_LABELS = method_labels()


def preview(rows, metric, label, zh):
    """Small, self-contained GitHub image. Full rankings and evidence live in the observatory."""
    top = [r for r in rows if r["rank"]][:5]
    base = next(r for r in rows if r["base"])
    shown = top if base in top else [*top, base]
    primary = "Final BPB ↓" if metric == "bpb" else label + " ↑"
    secondary = label if metric == "bpb" else "Final BPB"
    other = "core" if metric == "bpb" else "bpb"
    digits = {"bpb": 6, "core": 3}
    ink, accent, tint = "#213247", "#225da1", "#edf5ff"
    if metric == "core":
        accent, tint = "#6a4895", "#f4f0fb"
    delta = "相对基线" if zh else "vs base"
    width, height = 612, 52 + 39 * len(shown)
    fmt = lambda row, key: f"{row[key]:.{digits[key]}f}" if row.get(key) is not None else "—"
    title = primary + " · " + ", ".join(f"{r['name']} {fmt(r, metric)}" for r in top)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
           'font-family="system-ui, sans-serif" font-size="17" fill="#213247">',
           f'<title>{html.escape(title)}</title>',
           f'<rect x="1" y="1" width="610" height="{height-2}" rx="15" fill="#fff" stroke="#dbe3eb"/>']

    def text(x, y, value, color=ink, weight=500, align="end", size=19):
        out.append(f'<text x="{x}" y="{y}" text-anchor="{align}" fill="{color}" font-weight="{weight}" '
                   f'font-size="{size}">{html.escape(str(value))}</text>')

    for x, value in [(37, "#"), (54, "方法" if zh else "Method"), (356, primary), (480, delta), (594, secondary)]:
        text(x, 28, value, accent if x == 356 else "#53687d", 650, "start" if x == 54 else "end", 15)
    for i, row in enumerate(shown):
        y = 40 + 39 * i
        bg = "#fbf2f3" if row["base"] else tint if not i else "#f7f9fc" if i % 2 == 0 else "#fff"
        out.append(f'<rect x="10" y="{y}" width="592" height="38" rx="6" fill="{bg}"/>')
        text(37, y+25, row["rank"] or "—", "#52677d", 550)
        name = row["name"]
        text(54, y+25, name, ink, 650 if i == 0 or row["base"] else 500, "start", min(19, 345 // len(name)))
        text(356, y+25, fmt(row, metric), accent, 700)
        diff = "—" if row["base"] or base[metric] is None else f"{row[metric]-base[metric]:+.{digits[metric]}f}"
        text(480, y+25, diff.replace("-", "−"), "#53687d", 450, size=18)
        text(594, y+25, fmt(row, other))
    return "\n".join(out + ["</svg>", ""])


def snapshot(rows, track, zh, images):
    """GitHub keeps named disclosure groups. Older readers can expand both panels separately."""
    lang = "zh" if zh else "en"
    name = track["name"] if track else "dense"
    model = f"MoE · d{track['width']} · 240 TPP" if track else "Dense · 49.152B"
    label = "MoE-CORE" if track else "CORE-22"
    url = SITE + "#leaderboard?" + (f"track={name}&" if track else "")
    suffix = f"-moe-{name}" if track else ""
    count = f"{len(rows)} 个方法" if zh else f"{len(rows)} methods"
    out = ['<details name="nt-track"' + ('' if track else ' open') + '>',
           f'<summary><strong>{model}</strong> · {count}</summary>', '']
    for metric, title in [("bpb", "Final BPB ↓"), ("core", label + " ↑")]:
        ordered = ranked(rows, metric)
        path = ASSETS / f"results{suffix}{'-core' if metric == 'core' else ''}-{lang}.svg"
        images[path] = preview(ordered, metric, label, zh)
        eligible = [r for r in ordered if r["rank"]]
        length = f"{len(eligible)} 项上榜" if zh else f"{len(eligible)} ranked"
        link = url + "metric=" + metric
        alt = ", ".join(f"{r['name']} {r[metric]:.{6 if metric == 'bpb' else 3}f}" for r in eligible[:5])
        out.extend([f'<details name="nt-{name}"' + (' open' if metric == "bpb" else '') + '>',
                    f'<summary><b>{title}</b> · {length}</summary>', '',
                    f'[![{title} · {alt}]({path.relative_to(ROOT)})]({link})', '', '</details>', ''])
    links = [f"[Final BPB ↗]({url}metric=bpb)", f"[{label} ↗]({url}metric=core)"]
    if not track:
        links.append(f"[{'等权' if zh else 'Equal CORE'} ↗]({url}metric=equal)")
    out.extend([("完整榜　" if zh else "All　") + " · ".join(links), "", "</details>"])
    return "\n".join(out)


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
        labels = ("曲线与任务分数", "模型配置") if chinese else ("Curves and task scores", "Model atlas")
        links = (f"[Final BPB ↓]({SITE}#leaderboard?track={name}&metric=bpb) · "
                 f"[MoE-CORE ↑]({SITE}#leaderboard?track={name}&metric=core) · ")
        links += " · ".join(f"[{label}]({SITE}#{view}?track={name})"
                           for label, view in zip(labels, ("results", "atlas")))
        out.extend(["", f"## {heading}", "", f"{budget} · {t['updates']:,} updates · {t['tokens']/1e9:.2f}B tokens", "", links])
    out += ["", ("各预算默认按六源宏平均 Final BPB 从低到高排名，也可选择按独立终评的 11 项 MoE-CORE 从高到低排名。训练曲线展示计划内评测和抽样验证。"
                 "原始记录与审计可从模型卡打开。" if chinese else
                 "Rank each budget by full six-source macro Final BPB (lowest first, the default) or final 11-task MoE-CORE (highest first). "
                 "Curves use scheduled task evaluations and sampled validation. Model cards link to the run and audit.")]
    return "\n".join(out) + "\n"


def moe_finished(track_name):
    """Audited published MoE runs on one track, with separate final scores."""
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
        rows.append(dict(method=key, name=name, bpb=bpb_val, core=100 * core_val, base=key == "baseline"))
    return ranked(rows, "bpb")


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


def splice(text, block, start=START, end=END):
    before, rest = text.split(start, 1)
    return before + start + "\n" + block + "\n" + end + rest.split(end, 1)[1]


def readme_sections(path, chinese, images):
    panels = [snapshot(leaderboard_rows(), None, chinese, images)]
    panels.extend(snapshot(rows, track, chinese, images) for track, rows in moe_leaderboard_tracks())
    return splice(path.read_text(), "\n\n".join(panels))


def chinese_leaderboard(table):
    lines = table.splitlines()
    lines[0] = "| 排名 | 模型 | 模型族 | Final BPB ↓ | Δ BPB | CORE-22 ↑ | Δ CORE | 等权 ↑ | GFLOPs/token |"
    for i in range(2, len(lines)):
        cells = lines[i].split("|")
        cells[3] = " " + FAMILY_ZH[cells[3].strip()] + " "
        lines[i] = "|".join(cells)
    return "\n".join(lines)


def outputs():
    table = summary()
    docs_table = table.replace("](results/runs/", f"]({REPO_FILE}results/runs/")
    leaderboard, readme, readme_zh = DOCS/"results/leaderboard.md", ROOT/"README.md", ROOT/"README.zh-CN.md"
    zh = DOCS / "zh-cn"
    zh_leaderboard = zh / "results/leaderboard.md"
    images = {}
    return {DOCS/"methods/zoo.md": zoo(), DOCS/"methods/configurations.md": configurations(),
            zh/"methods/zoo.md": zoo(True), zh/"methods/configurations.md": configurations(True),
            DOCS/"moe/results.md": moe_results(), zh/"moe/results.md": moe_results(True),
            zh_leaderboard: splice(zh_leaderboard.read_text(), chinese_leaderboard(docs_table)),
            leaderboard: splice(leaderboard.read_text(), docs_table),
            readme: readme_sections(readme, False, images),
            readme_zh: readme_sections(readme_zh, True, images),
            **images}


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
