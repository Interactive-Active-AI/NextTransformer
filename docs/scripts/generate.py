"""Regenerate the documentation pages and README charts derived from results/ and configs/.

    python docs/scripts/generate.py           # rewrite the generated files
    python docs/scripts/generate.py --check   # exit 1 when a generated file is out of date (CI)

Writes the bilingual method catalog, results pages and scrollable README charts.
"""
import argparse, html, json, math, re, sys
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
MOE_START, MOE_END = "<!-- generated:moe-results -->", "<!-- /generated:moe-results -->"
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


def chart(rows, metric, label, zh):
    """Keep rows at reading size inside GitHub's scrollable tables, even in a narrow README."""
    base = next(row for row in rows if row["base"])
    other = "core" if metric == "bpb" else "bpb"
    titles = {"bpb": "Final BPB", "core": label}
    digits = {"bpb": 6, "core": 3}
    title = titles[metric] + (" ↓" if metric == "bpb" else " ↑")
    scores = [r[metric] for r in rows if r["rank"]]
    low, high = min(scores), max(scores)
    top, step = 98, 32
    height = top + step * len(rows) + 12
    # Omit the viewBox so text stays legible when the image shrinks to phone width.
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="100%" height="{height}" '
           'font-family="system-ui, sans-serif" font-size="14" fill="#263441">',
           f'<title>{title} · {len(scores)}</title>',
           """<style>
    text {font-variant-numeric:tabular-nums}
    .score {transform:translateX(-204px)}
    .delta {transform:translateX(-100px)}
    .bar {x:214px; width:calc((100% - 530px) * var(--length))}
    .reference {x:calc(214px + (100% - 530px) * var(--length))}
    @media (max-width:665px) {
      .wide {display:none}
      .bar {x:44px; y:28px; height:3px; width:calc((100% - 62px) * var(--length))}
      .score {transform:translateX(-112px)}
      .delta {transform:translateX(-12px)}
    }
    @media (max-width:565px) {
      .legend {transform:translate(var(--x),var(--y))}
      .legend text {font-size:10px}
    }
    @media (max-width:455px) {
      .delta {display:none}
      .score {transform:translateX(-9px)}
      .name {font-size:12px}
      .value {font-size:13px}
    }
</style>""",
           f'<rect width="100%" height="{height}" fill="white" rx="18"/>']

    def text(x, y, value, color="#293748", weight=500, size=14, cls="", end=False):
        anchor = "end" if end else "start"
        out.append(f'<text x="{x}" y="{y}" class="{cls}" text-anchor="{anchor}" fill="{color}" '
                   f'font-weight="{weight}" font-size="{size}">{html.escape(str(value))}</text>')

    def fmt(row, key):
        return "—" if row[key] is None else f"{row[key]:.{digits[key]}f}"

    def length(value):
        # Longer bars are better for both metrics. Leave the last ranked row a visible stub.
        if high == low:
            return 1
        return .06 + .94 * ((high - value) if metric == "bpb" else (value - low)) / (high - low)

    accent = "#255F99" if metric == "bpb" else "#694CA0"
    muted = "#59697B"
    text(12, 27, title, accent, 750, 18)
    reference = ("基线 " if zh else "Base ") + fmt(base, metric)
    text("98%", 26, reference, "#A45258", 650, 12, end=True)
    x = 12
    index = 0
    for family in FAMILIES:
        if not any(r["family"] == family for r in rows):
            continue
        name = FAMILY_ZH[family] if zh else TITLE[family]
        small_x, small_y = 6 + 63 * (index % 4), 43 + 16 * (index // 4)
        out.append(f'<g class="legend" transform="translate({x} 51)" style="--x:{small_x}px;--y:{small_y}px">'
                   f'<circle cx="4" cy="0" r="4" fill="{COLOR[family]}"/>')
        text(12, 4, name, muted, 550, 12)
        out.append("</g>")
        x += 54 if zh else 27 + 7 * len(name)
        index += 1
    text(12, 86, "#", muted, 650, 12)
    text(44, 86, "方法" if zh else "Method", muted, 650, 12)
    text("100%", 86, title, accent, 700, 12, "score", True)
    text("100%", 86, "相对基线" if zh else "vs base", muted, 650, 12, "delta", True)
    text("98%", 86, titles[other], muted, 650, 12, "wide", True)
    for i, r in enumerate(rows):
        color = COLOR[r["family"]]
        bg = "#FBEEF0" if r["base"] else "#EFF5FC" if not i else "#F6F8FA" if i % 2 else "#FFFFFF"
        out.append(f'<g transform="translate(0 {top + i * step})">'
                   f'<rect width="100%" height="{step-1}" rx="6" fill="{bg}"/>'
                   f'<circle cx="33" cy="16" r="4.5" fill="{color}"/>')
        text(23, 21, r["rank"] or "–", muted, 600, 12, end=True)
        flag = "‡" if r.get("core_only") else "†" if not r.get("complete", True) else ""
        text(44, 21, r["name"] + flag, weight=700 if r["base"] or not i else 500, cls="name")
        if r["rank"]:
            out.append(f'<rect class="bar" style="--length:{length(r[metric]):.6f}" '
                       f'y="10" height="12" rx="6" fill="{color}" opacity=".9"/>')
        diff = None if r["base"] or r[metric] is None or base[metric] is None else r[metric] - base[metric]
        delta = "—" if diff is None else f"{diff:+.{digits[metric]}f}".replace("-", "−")
        better = diff is not None and (diff < 0 if metric == "bpb" else diff > 0)
        text("100%", 21, fmt(r, metric), accent if r["rank"] else muted, 700, 14, "score value", True)
        text("100%", 21, delta, "#2166A6" if better else muted, 550, 13, "delta", True)
        text("98%", 21, fmt(r, other), muted, 500, 13, "wide", True)
        out.append("</g>")
    if base["rank"]:
        out.append(f'<rect class="wide reference" style="--length:{length(base[metric]):.6f}" width="1" '
                   f'y="{top-4}" height="{step*len(rows)+4}" fill="none" stroke="#C36970" stroke-dasharray="4 4"/>')
    return "\n".join(out + ["</svg>", ""])


README_VIEWS = ROOT / "docs/readme"
TRACK_SPECS = [
    ("dense", None, "Dense · 49.152B", "CORE-22", ""),
    ("moe-d768", "d768-240tpp", "MoE · d768", "MoE-CORE", "-moe-d768-240tpp"),
    ("moe-d1024", "d1024-240tpp", "MoE · d1024", "MoE-CORE", "-moe-d1024-240tpp"),
]


def view_relpath(lang, track_key, metric_key):
    if track_key == "dense" and metric_key == "bpb":
        return "README.zh-CN.md" if lang == "zh" else "README.md"
    return f"docs/readme/{lang}-{track_key}-{metric_key}.md"


def view_href(cur_track, cur_metric, dst_track, dst_metric, lang, is_subview):
    if (cur_track, cur_metric) == (dst_track, dst_metric):
        return "#results"
    target = view_relpath(lang, dst_track, dst_metric)
    if is_subview:
        if target.startswith("docs/readme/"):
            return Path(target).name + "#results"
        return "../../" + target + "#results"
    return target + "#results"


def rewrite_subview_paths(markdown_text):
    """Rewrite root-relative asset and repository links for files inside docs/readme/."""
    skip = ("http://", "https://", "#", "../", "mailto:")

    def fix(val):
        if val.startswith(skip):
            return val
        if val.startswith("docs/readme/"):
            return val[len("docs/readme/"):]
        return "../../" + val

    text = re.sub(r'(href|src)="([^"]+)"', lambda m: f'{m.group(1)}="{fix(m.group(2))}"', markdown_text)
    text = re.sub(r"\]\(([^)\s]+)\)", lambda m: f"]({fix(m.group(1))})", text)
    return text


def ensure_charts(tracks_map, zh, images):
    """Generate all 12 leaderboard SVGs (3 tracks x 2 metrics x 2 languages)."""
    lang = "zh" if zh else "en"
    meta = {}
    for track_key, track_name, model, core_label, suffix in TRACK_SPECS:
        rows = tracks_map[track_key]
        for metric_key in ("bpb", "core"):
            ordered = ranked(rows, metric_key)
            path = ASSETS / f"results{suffix}{'-core' if metric_key == 'core' else ''}-{lang}.svg"
            images[path] = chart(ordered, metric_key, core_label, zh)
            eligible = [r for r in ordered if r["rank"]]
            alt = ", ".join(f"{r['name']} {r[metric_key]:.{6 if metric_key == 'bpb' else 3}f}" for r in eligible[:5])
            meta[(track_key, metric_key)] = (path, len(rows), len(eligible), alt)
    return meta


def leaderboard_view(cur_track, cur_metric, meta, zh, is_subview=False):
    """Render a 2D button-controlled full-width scrollable leaderboard view."""
    lang = "zh" if zh else "en"
    prefix = "../../" if is_subview else ""
    ctrl = f"{prefix}.github/assets/readme/controls"
    ui = f"{prefix}.github/assets/readme/ui"
    docs_prefix = SITE + ("docs/zh-cn/" if zh else "docs/")

    spec = next(s for s in TRACK_SPECS if s[0] == cur_track)
    _, track_name, model, core_label, _ = spec
    chart_path, row_count, _, alt = meta[(cur_track, cur_metric)]
    metric_title = "Final BPB ↓" if cur_metric == "bpb" else f"{core_label} ↑"
    obs_url = SITE + "#leaderboard?" + (f"track={track_name}&" if track_name else "") + f"metric={cur_metric}"

    t_btns = []
    for t_key, _, t_label, _, _ in TRACK_SPECS:
        state = "on" if t_key == cur_track else "off"
        href = view_href(cur_track, cur_metric, t_key, cur_metric, lang, is_subview)
        t_btns.append(f'<a href="{href}"><img src="{ctrl}/track-{t_key}-{state}-{lang}.svg" alt="{t_label}" height="30"></a>')

    core_btn_key = "core-dense" if cur_track == "dense" else "core-moe"
    bpb_href = view_href(cur_track, cur_metric, cur_track, "bpb", lang, is_subview)
    core_href = view_href(cur_track, cur_metric, cur_track, "core", lang, is_subview)
    bpb_state = "on" if cur_metric == "bpb" else "off"
    core_state = "on" if cur_metric == "core" else "off"

    track_alt = "赛道" if zh else "Track"
    metric_alt = "指标" if zh else "Metric"
    controls = "\n".join([
        "<p>",
        f'<a href="#results"><img src="{ctrl}/lbl-track-{lang}.svg" alt="{track_alt}" height="30"></a>&thinsp;',
        "&thinsp;\n".join(t_btns),
        f'<a href="#results"><img src="{ctrl}/sep.svg" alt="" height="30"></a>',
        f'<a href="#results"><img src="{ctrl}/lbl-metric-{lang}.svg" alt="{metric_alt}" height="30"></a>&thinsp;',
        f'<a href="{bpb_href}"><img src="{ctrl}/metric-bpb-{bpb_state}-{lang}.svg" alt="Final BPB ↓" height="30"></a>&thinsp;',
        f'<a href="{core_href}"><img src="{ctrl}/metric-{core_btn_key}-{core_state}-{lang}.svg" alt="{core_label} ↑" height="30"></a>',
        "</p>",
    ])

    height = 392 if row_count > 7 else 326
    chart_html = "\n".join([
        f'<table height="{height}"><tr><td>',
        f'<a href="{html.escape(obs_url)}"><img width="980" src="{prefix}{chart_path.relative_to(ROOT)}" '
        f'alt="{html.escape(model + " · " + metric_title + " · " + alt)}"></a>',
        "</td></tr></table>",
    ])

    action_pills = [
        (obs_url, f"pill-observatory-{lang}.svg", "打开交互式观测站" if zh else "Open Interactive Observatory"),
        (docs_prefix + ("moe/results/" if track_name else "results/leaderboard/"),
         f"pill-{'moe-results' if track_name else 'full-table'}-{lang}.svg",
         ("MoE 结果" if zh else "MoE Results") if track_name else ("完整榜单表格" if zh else "Full Table")),
        (docs_prefix + "results/scoring/", f"pill-scoring-{lang}.svg", "计分说明" if zh else "Scoring Guide"),
    ]
    if not track_name:
        action_pills.append((SITE + "#leaderboard?metric=equal", f"pill-equal-core-{lang}.svg", "等权 CORE" if zh else "Equal-weight CORE"))
    action_pills.append(("https://github.com/Interactive-Active-AI/NextTransformer/discussions/159",
                         f"pill-d159-{lang}.svg", "Discussion #159"))

    footer_lines = [
        "<sub>† 历史记录不完整 · ‡ 仅参与 CORE 排名 · 图表内可上下滚动查看全部方法</sub>"
        if (zh and not track_name) else
        "<sub>† Partial record · ‡ CORE rank only · Scroll vertically inside the chart for all methods</sub>"
        if (not zh and not track_name) else
        "<sub>图表内可上下滚动查看全部方法 · 点击上方按钮切换赛道或排序指标</sub>"
        if zh else
        "<sub>Scroll vertically inside the chart for all methods · Click buttons above to switch track or metric</sub>",
        "",
        "<p>",
        "&thinsp;\n".join(
            f'<a href="{html.escape(u)}"><img src="{ui}/{img}" alt="{html.escape(a)}" height="26"></a>'
            for u, img, a in action_pills
        ),
        "</p>",
    ]
    return "\n\n".join([controls, chart_html, "\n".join(footer_lines)])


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
        family = plugin.get("family") if plugin.get("family") in COLOR else MOE_FAMILY.get(key, "others")
        rows.append(dict(method=key, name=name, family=family, bpb=bpb_val, core=100 * core_val, base=key == "baseline"))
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


def readme_sections(path, chinese, images):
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

    moe_by_name = {track["name"]: rows for track, rows in moe_leaderboard_tracks()}
    tracks_map = {
        "dense": leaderboard_rows(),
        "moe-d768": moe_by_name["d768-240tpp"],
        "moe-d1024": moe_by_name["d1024-240tpp"],
    }
    meta = ensure_charts(tracks_map, chinese, images)

    base = path.read_text()
    base = splice(base, "\n".join(table), "<!-- generated:model-zoo -->", "<!-- /generated:model-zoo -->")
    base = splice(base, moe_snapshot(chinese), MOE_START, MOE_END)

    main_text = splice(base, leaderboard_view("dense", "bpb", meta, chinese, is_subview=False))
    lang = "zh" if chinese else "en"
    subviews = {}
    sub_base = rewrite_subview_paths(base)
    for track_key, _, _, _, _ in TRACK_SPECS:
        for metric_key in ("bpb", "core"):
            if (track_key, metric_key) == ("dense", "bpb"):
                continue
            target = ROOT / view_relpath(lang, track_key, metric_key)
            block = leaderboard_view(track_key, metric_key, meta, chinese, is_subview=True)
            subviews[target] = splice(sub_base, block)
    return main_text, subviews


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
    en_text, en_views = readme_sections(readme, False, images)
    zh_text, zh_views = readme_sections(readme_zh, True, images)
    return {DOCS/"methods/zoo.md": zoo(), DOCS/"methods/configurations.md": configurations(),
            zh/"methods/zoo.md": zoo(True), zh/"methods/configurations.md": configurations(True),
            DOCS/"moe/results.md": moe_results(), zh/"moe/results.md": moe_results(True),
            zh_leaderboard: splice(zh_leaderboard.read_text(), chinese_leaderboard(docs_table)),
            leaderboard: splice(leaderboard.read_text(), docs_table),
            readme: en_text,
            readme_zh: zh_text,
            **en_views,
            **zh_views,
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
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(files[path])
    print(f"updated {len(stale)} file(s)" if stale else "all generated files are up to date")


if __name__ == "__main__":
    main()
