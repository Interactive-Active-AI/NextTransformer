"""The optional `embed_override` forward argument: token and value embeddings replaced at given positions (issue #14, item 1)."""
from contextlib import contextmanager
import copy
import threading

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from nexttransformer.models.config import METHODS, debug_config
from nexttransformer.models.embed_override import embedding_override, scatter_rows
from nexttransformer.models.lm import ReferenceLM, build_model
from nexttransformer.protocol.compute import Ledger, attention_rules, count_optimizer

# Plugins with a `model` hook: no value embeddings, its own `forward`, and tables it reads itself.
MODEL_HOOKS = ("mla_qknorm", "sconv_out", "hydra")
ROWS = ((0, 1, 4, 7), (1, 2, 5))


@pytest.fixture(autouse=True)
def reproducible():
    torch.manual_seed(42)
    torch.set_num_threads(1)


def inputs(config, rows=ROWS, batch=2, seed=4):
    """Tokens, a mask with the listed positions True, and one row of values per True position."""
    generator = torch.Generator().manual_seed(3)
    idx = torch.randint(config.vocab_size, (batch, config.sequence_len), generator=generator)
    mask = torch.zeros(idx.shape, dtype=torch.bool)
    for row, *columns in rows: mask[row, columns] = True
    values = torch.randn((int(mask.sum()), config.width), generator=torch.Generator().manual_seed(seed))
    return idx, mask, values


@contextmanager
def reference_override(model, mask, values):
    """The downstream workaround the issue describes: masked_scatter on wte, zeroed value embeddings."""
    wte = model.transformer.wte.register_forward_hook(lambda module, args, out: out.masked_scatter(mask[..., None], values))
    tables = [table.register_forward_hook(lambda module, args, out: out.masked_fill(mask[..., None], 0))
              for table in model.value_embeds.values()]
    try: yield
    finally:
        wte.remove()
        for handle in tables: handle.remove()


def test_rows_replace_the_lookup_only_where_the_mask_is_true():
    # A hand-computed example: the True positions in row-major order are (0, 0), (0, 2), (1, 1).
    lookup = torch.tensor([[[1., 1., 1.], [2., 2., 2.], [3., 3., 3.]],
                           [[4., 4., 4.], [5., 5., 5.], [6., 6., 6.]]])
    mask = torch.tensor([[True, False, True], [False, True, False]])
    values = torch.tensor([[7., 7., 7.], [8., 8., 8.], [9., 9., 9.]])
    expected = torch.tensor([[[7., 7., 7.], [2., 2., 2.], [8., 8., 8.]],
                             [[4., 4., 4.], [9., 9., 9.], [6., 6., 6.]]])
    assert torch.equal(scatter_rows(lookup, mask, values), expected)
    # No True positions: nothing changes, not even bitwise.
    empty = torch.empty((0, 3))
    assert torch.equal(scatter_rows(lookup, torch.zeros_like(mask), empty), lookup)


def test_rows_match_masked_scatter():
    generator = torch.Generator().manual_seed(0)
    for batch, length, width, count in ((1, 1, 4, 1), (3, 7, 5, 11), (2, 16, 3, 0), (2, 9, 2, 18)):
        lookup = torch.randn((batch, length, width), generator=generator)
        flat = torch.zeros(batch*length, dtype=torch.bool); flat[torch.randperm(batch*length, generator=generator)[:count]] = True
        mask = flat.view(batch, length)
        values = torch.randn((count, width), generator=generator)
        expected = lookup.masked_scatter(mask[..., None], values)
        assert torch.equal(scatter_rows(lookup, mask, values), expected)
        # A strided mask is read by its values, not by its layout.
        wide = torch.zeros((batch, 2*length), dtype=torch.bool); wide[:, ::2] = mask
        assert torch.equal(scatter_rows(lookup, wide[:, ::2], values), expected)
        # Rows that are not contiguous, as a projected slice produces them.
        assert torch.equal(scatter_rows(lookup, mask, values.t().contiguous().t()), expected)


def test_the_override_replaces_token_embeddings_and_zeroes_value_embeddings_at_the_positions_only():
    c = debug_config("dense"); model = build_model(c)
    idx, mask, values = inputs(c)
    plain = model.transformer.wte(idx)
    tables = {key: table(idx) for key, table in model.value_embeds.items()}
    with embedding_override(model, idx, (mask, values)):
        out = model.transformer.wte(idx)
        zeroed = {key: table(idx) for key, table in model.value_embeds.items()}
    assert torch.equal(out[mask], values) and torch.equal(out[~mask], plain[~mask])
    for key, table in zeroed.items():
        assert torch.count_nonzero(table[mask]) == 0 and torch.equal(table[~mask], tables[key][~mask]), key
    assert torch.equal(scatter_rows(plain, mask, values), out)
    # Outside the override the lookups are the plain ones again.
    assert torch.equal(model.transformer.wte(idx), plain)


@pytest.mark.parametrize("method", ("dense", "gdn", "attnres"))
def test_the_forward_argument_runs_the_model_under_the_override(method):
    c = debug_config(method); model = build_model(c); model.eval()
    idx, mask, values = inputs(c)
    plain = model(idx)
    with torch.no_grad():
        with embedding_override(model, idx, (mask, values)): under = model(idx)
        with reference_override(model, mask, values): reference = model(idx)
    override = model(idx, embed_override=(mask, values))
    assert torch.equal(override, under) and torch.equal(override, reference)
    # An override at positions from 8 on is causal like any input: the earlier logits are the plain ones.
    _, later, changed = inputs(c, rows=((0, 8, 9, 10), (1, 8, 9)))
    shifted = model(idx, embed_override=(later, changed))
    assert torch.equal(shifted[:, :8], plain[:, :8]) and not torch.equal(shifted[:, 8:], plain[:, 8:])


@pytest.mark.parametrize("method", METHODS)
def test_without_the_argument_nothing_changes(method):
    c = debug_config(method); model = build_model(c); model.set_step(c.burnin_steps+1)
    idx, mask, values = inputs(c)
    labels = torch.randint(c.vocab_size, idx.shape)
    first = model(idx, labels); first.backward(); gradients = [p.grad.clone() if p.grad is not None else None for p in model.parameters()]
    model.zero_grad()
    logits = model(idx)
    empty = (torch.zeros_like(mask), values[:0])
    second = model(idx, labels, embed_override=empty); second.backward()
    assert torch.equal(first, second) and torch.equal(logits, model(idx, embed_override=empty))
    for before, p in zip(gradients, model.parameters()):
        assert (p.grad is None) == (before is None)
        if before is not None: assert torch.equal(before, p.grad)
    model(idx, embed_override=(mask, values))
    # An override leaves nothing behind, and the next call is the plain call again.
    assert torch.equal(model(idx), logits)


@pytest.mark.parametrize("method", ("dense", "gdn", *MODEL_HOOKS))
def test_a_row_does_not_depend_on_the_other_rows(method):
    c = debug_config(method); model = build_model(c); model.eval()
    idx, mask, values = inputs(c)
    # The same row 0, another override in row 1: other positions and other values.
    other_mask = mask.clone(); other_mask[1] = False; other_mask[1, [0, 8, 9, 10]] = True
    first = int(mask[0].sum())
    other_values = torch.cat((values[:first], torch.randn((4, c.width), generator=torch.Generator().manual_seed(9))))
    assert torch.equal(mask[0], other_mask[0]) and torch.equal(values[:first], other_values[:first])
    a = model(idx, embed_override=(mask, values)); b = model(idx, embed_override=(other_mask, other_values))
    assert torch.equal(a[0], b[0]) and not torch.equal(a[1], b[1])
    # The same holds for a loss that reduces over the batch: only the other row's tokens change.
    labels = torch.randint(c.vocab_size, idx.shape)
    a = model(idx, labels, loss_reduction="none", embed_override=(mask, values)).view(idx.shape)
    b = model(idx, labels, loss_reduction="none", embed_override=(other_mask, other_values)).view(idx.shape)
    assert torch.equal(a[0], b[0]) and not torch.equal(a[1], b[1])


def test_overlapping_calls_do_not_share_the_override():
    # Two calls on one model instance overlap: one plain, one overridden. A hook carrying the override on the
    # instance would leak into the plain call; the override is a context variable, so each call reads only its
    # own. A plain call on a fresh model is the reference, and the overridden call must see its own mask and values.
    c = debug_config("dense"); model = build_model(c); model.eval()
    fresh = build_model(c); fresh.eval()
    idx, mask, values = inputs(c)
    with torch.no_grad():
        plain_reference = fresh(idx)
        expected_override = model(idx, embed_override=(mask, values))

    entered = threading.Event(); release = threading.Event()
    outcome = {}
    def hold_first_embedding_read(module, args, out):
        if not entered.is_set():  # pause the overridden call at its first embedding read, override active
            entered.set(); release.wait(timeout=30)
        return None
    handle = model.transformer.wte.register_forward_hook(hold_first_embedding_read)
    def overridden():
        try:
            with torch.no_grad(): outcome["override"] = model(idx, embed_override=(mask, values))
        except BaseException as error:
            outcome["error"] = error
    try:
        thread = threading.Thread(target=overridden); thread.start()
        assert entered.wait(timeout=30), "the overridden call did not reach its first embedding read"
        with torch.no_grad(): outcome["plain"] = model(idx)  # overlaps it, on the same instance
        release.set(); thread.join(timeout=30)
    finally:
        handle.remove()
    assert not thread.is_alive(), "the overridden call did not finish"
    assert "error" not in outcome, outcome.get("error")
    assert torch.equal(outcome["plain"], plain_reference)
    assert torch.equal(outcome["override"], expected_override)


def test_an_override_on_one_model_does_not_reach_another():
    # Two models overlap in one calling context: the outer call holds an override on `model` while `other`
    # runs plain and with its own override. A process-global context variable would apply the outer mask to
    # `other`; each model reads only its own.
    c = debug_config("dense")
    model = build_model(c); model.eval()
    other = build_model(c); other.eval()  # the same seed: identical weights
    idx, mask, values = inputs(c)
    other_mask = torch.zeros(idx.shape, dtype=torch.bool); other_mask[:, 2:6] = True
    other_values = torch.randn((int(other_mask.sum()), c.width), generator=torch.Generator().manual_seed(9))
    with torch.no_grad():
        plain = other(idx)
        expected = other(idx, embed_override=(other_mask, other_values))
        under = model(idx, embed_override=(mask, values))
        with embedding_override(model, idx, (mask, values)):
            assert torch.equal(other(idx), plain)
            assert torch.equal(other(idx, embed_override=(other_mask, other_values)), expected)
            assert torch.equal(model(idx), under)
        assert torch.equal(other(idx), plain)


def test_a_copied_model_gets_its_own_context():
    # ResearchParallel deepcopies the model per device; the copy must take its own override and never read
    # the original's.
    c = debug_config("dense"); model = build_model(c); model.eval()
    replica = copy.deepcopy(model)
    idx, mask, values = inputs(c)
    with torch.no_grad():
        plain = model(idx)
        expected = model(idx, embed_override=(mask, values))
        assert torch.equal(replica(idx), plain)
        assert torch.equal(replica(idx, embed_override=(mask, values)), expected)
        with embedding_override(model, idx, (mask, values)):
            assert torch.equal(replica(idx), plain)
        assert torch.equal(model(idx), plain)


def test_a_directly_constructed_model_takes_the_argument():
    # ReferenceLM(config) without build_model has no hooks installed; the first overridden call installs
    # them, the override applies, and nothing leaks into the next call.
    c = debug_config("dense")
    model = ReferenceLM(c); model.eval()
    idx, mask, values = inputs(c)
    with torch.no_grad():
        plain = model(idx)
        with reference_override(model, mask, values): expected = model(idx)
        override = model(idx, embed_override=(mask, values))
        assert torch.equal(override, expected) and not torch.equal(override, plain)
        assert torch.equal(model(idx), plain)
    labels = torch.randint(c.vocab_size, idx.shape)
    rows = values.clone().requires_grad_()
    model(idx, labels, embed_override=(mask, rows)).backward()
    assert torch.isfinite(rows.grad).all() and (torch.count_nonzero(rows.grad, 1) > 0).all()
    with torch.no_grad():
        assert torch.equal(model(idx), plain)


@pytest.mark.parametrize("method", ("dense", "gdn", "attnres", *MODEL_HOOKS))
def test_gradients_flow_to_values(method):
    c = debug_config(method); model = build_model(c); model.set_step(c.burnin_steps+1)
    idx, mask, values = inputs(c)
    labels = torch.randint(c.vocab_size, idx.shape)
    values = values.clone().requires_grad_()
    model(idx, labels, embed_override=(mask, values)).backward()
    assert torch.isfinite(values.grad).all() and (torch.count_nonzero(values.grad, 1) > 0).all()
    assert torch.count_nonzero(values.grad[1]) > 0 and torch.count_nonzero(values.grad[2]) > 0
    reference = values.detach().clone().requires_grad_()
    model(idx, labels, embed_override=(mask, reference)).backward()
    assert torch.equal(values.grad, reference.grad)


def test_a_replaced_embedding_gets_no_gradient_from_its_position():
    c = debug_config("dense"); model = build_model(c)
    idx = torch.arange(c.sequence_len).view(1, -1).expand(2, -1).clone()  # every id once per row
    mask = torch.zeros(idx.shape, dtype=torch.bool); mask[:, 3] = True
    values = torch.zeros((2, c.width), requires_grad=True)
    with embedding_override(model, idx, (mask, values)): model.transformer.wte(idx).sum().backward()
    # d sum(out) / d values is one for every replaced element; the embedding of id 3 is read at no position.
    assert torch.equal(values.grad, torch.ones((2, c.width)))
    assert torch.count_nonzero(model.transformer.wte.weight.grad[3]) == 0 and torch.count_nonzero(model.transformer.wte.weight.grad[4]) > 0


@pytest.mark.parametrize("problem,message", [
    (lambda idx, mask, values: (mask, values, values), "embed_override"),
    (lambda idx, mask, values: (mask.float(), values), "mask"),
    (lambda idx, mask, values: (mask[:, :-1], values), "mask"),
    (lambda idx, mask, values: (mask, values[0]), "values"),
    (lambda idx, mask, values: (mask, values[:, :-1]), "values"),
    (lambda idx, mask, values: (mask, values.double()), "values"),
    (lambda idx, mask, values: (mask, values[:-1]), "values"),
    (lambda idx, mask, values: (mask, torch.cat((values, values[:1]))), "values"),
    (lambda idx, mask, values: mask, "embed_override"),
])
def test_invalid_overrides_are_refused_with_a_clear_error(problem, message):
    c = debug_config("dense"); model = build_model(c)
    idx, mask, values = inputs(c)
    with pytest.raises(ValueError, match=message): model(idx, embed_override=problem(idx, mask, values))
    assert torch.isfinite(model(idx)).all()


@pytest.mark.parametrize("method", MODEL_HOOKS)
def test_a_plugin_with_a_model_hook_takes_the_argument(method):
    c = debug_config(method); model = build_model(c); model.eval()
    idx, mask, values = inputs(c)
    with torch.no_grad():
        with embedding_override(model, idx, (mask, values)):
            under = model(idx)
            tables = {key: table(idx) for key, table in model.value_embeds.items()}
    override = model(idx, embed_override=(mask, values))
    assert torch.equal(override, under) and not torch.equal(override, model(idx))
    for key, table in tables.items(): assert torch.count_nonzero(table[mask]) == 0, key
    assert torch.equal(model(idx, embed_override=(mask, values)), override)


@pytest.mark.parametrize("method", ("dense", "gdn", "qsa", *MODEL_HOOKS))
def test_the_cost_audit_passes_with_the_override(method):
    c = debug_config(method)
    plain, override = audited(c, None), audited(c, ROWS)
    assert not override["unknown"]
    assert override["phases"]["forward"] == plain["phases"]["forward"]
    assert override["phases"]["backward"] > plain["phases"]["backward"] and override["phases"]["optimizer"] == plain["phases"]["optimizer"]


def audited(config, rows):
    """The audit loop of protocol.compute.audit_graph, with the embedding override the audit cannot pass."""
    batch, length = 2, config.sequence_len
    ledger = Ledger()
    with FakeTensorMode(allow_non_fake_inputs=True):
        model = build_model(config, "cpu")
        model.set_training_stage(config.burnin_steps+1)
        idx = torch.zeros((batch, length), dtype=torch.long)
        override = None
        if rows:
            mask = torch.zeros(idx.shape, dtype=torch.bool)
            for row, *columns in rows: mask[row, columns] = True
            rows_count = sum(len(columns) for _, *columns in rows)
            values = torch.zeros((rows_count, config.width), dtype=model.transformer.wte.weight.dtype, requires_grad=True)
            override = mask, values
        with attention_rules(model, ledger, "joint"), ledger:
            loss = model(idx, idx, embed_override=override)
            ledger.phase = "backward"; loss.backward()
        count_optimizer(model, ledger)
    return ledger.report()
