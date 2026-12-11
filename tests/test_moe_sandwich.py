from contextlib import ExitStack
from dataclasses import replace

import torch
from moe.loop_probe import route_overlap
from moe.model import build_model
from moe.plugins import config_for
from moe.spec import track
from moe.train import optimizer


def tiny():
    return replace(config_for("loopmoe_full", "d768-240tpp", debug=True), layers=8)


def test_topology_masks_checkpoint_and_shared_routing():
    lm = build_model(tiny()).eval()
    ids = torch.randint(0, lm.config.vocab_size, (2, 19))
    calls = []
    with ExitStack() as stack:
        for i,b in enumerate(lm.blocks):
            hook = b.attn.register_forward_pre_hook(lambda _, args, i=i: calls.append((i, args[-1])))
            stack.callback(hook.remove)
        ref = lm(ids)
    assert calls == list(zip((0,1,2,3,2,3,4,5),range(8)))
    probe = route_overlap(lm,ids)
    assert [sum(h) for h in probe["counts_by_shared_experts"]] == [38,38]
    assert len(lm.routers()) == 5 and not hasattr(lm.blocks[0].ffn, "router")
    assert len(lm.blocks)==6 and [b.core for b in lm.blocks]==[False,False,True,True,False,False]
    restored = build_model(tiny(),initialize=False).eval()
    restored.load_state_dict(lm.state_dict())
    torch.testing.assert_close(restored(ids),ref)


def test_mla_causality_document_isolation_and_learning():
    torch.manual_seed(17)
    lm = build_model(tiny())
    ids = torch.randint(1, lm.config.vocab_size, (1,25))
    ids[0,12]=0
    with torch.no_grad():
        y=lm.eval()(ids)
        changed=ids.clone()
        changed[0,:12]=1
        torch.testing.assert_close(y[:,12:],lm(changed)[:,12:])
        changed=ids.clone()
        changed[0,18:]=2
        torch.testing.assert_close(y[:,:18],lm(changed)[:,:18])
    lm.train()
    opt=optimizer(lm,track(lm.config.track))
    lm(ids,ids).backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    lm(ids,ids).backward()
    assert lm.blocks[2].attn.q_down.weight.grad.abs().max()>0
    assert lm.blocks[2].attn.kv_down.weight.grad.abs().max()>0
    assert lm.blocks[2].time[0].weight.grad.abs().max()>0
