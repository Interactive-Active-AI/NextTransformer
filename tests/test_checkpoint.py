"""Runtime checkpoints: compact pending tokens, per-rank checksums and legacy reads."""
import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from nexttransformer.models.native.config import NativeModelConfig, NativeTrainConfig
from nexttransformer.models.native.model import build_model
from nexttransformer.native.optimizer import build_optimizer
from nexttransformer.runtime.checkpoint import load_checkpoint, save_checkpoint
from nexttransformer.runtime.data import BestFitStream
from nexttransformer.runtime.files import sha256

CPU = torch.device("cpu")


class Tokenizer:
    def get_vocab_size(self): return 128
    def get_bos_token_id(self): return 127
    def encode(self, texts, prepend=None, num_threads=4):
        return [[prepend]+[ord(x) % 100 for x in text] for text in texts]


def tiny():
    return NativeModelConfig(architecture="dense", vocab_size=128, width=32, heads=2, mlp_width=128,
                             sequence_len=16, dense_layers=6, pre_layers=1, core_layers=2, post_layers=1,
                             fourier_dim=16, circle_max_steps=6, circle_target_steps=4., circle_random_warmup=0,
                             circle_route_transition=0)


def prepare_data(tmp_path):
    docs = [("abcdefghij"*((i % 9)+1))[:3+i % 20] for i in range(200)]
    for name in ("shard_00000.parquet", "shard_06542.parquet"):
        pq.write_table(pa.table({"text": docs}), tmp_path/name, row_group_size=25)


def new_stream(tmp_path):
    return BestFitStream(tmp_path, Tokenizer(), "train", sequence_len=16, buffer_size=8)


def assert_tree_equal(left, right, path=""):
    if isinstance(left, dict):
        assert left.keys() == right.keys(), path
        for key in left: assert_tree_equal(left[key], right[key], f"{path}/{key}")
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right), path
        for index, (a, b) in enumerate(zip(left, right)): assert_tree_equal(a, b, f"{path}/{index}")
    elif isinstance(left, torch.Tensor):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    else:
        assert left == right, path


def worked_state(tmp_path):
    """A model, optimizer and stream after one real update, with documents still pending."""
    prepare_data(tmp_path)
    model, train_config = build_model(tiny(), CPU), NativeTrainConfig()
    optimizer, stream = build_optimizer(model, train_config), new_stream(tmp_path)
    x, y = stream.batch(2, CPU)
    optimizer.zero_grad(set_to_none=True)
    model(x, y)["loss"].backward()
    optimizer.step()
    assert len(stream.buffer) > 1 and stream.buffer[0]
    return model, optimizer, stream, train_config


def test_checkpoint_state_stores_pending_tokens_as_tensors(tmp_path):
    _, _, stream, _ = worked_state(tmp_path)
    pending = [list(document) for document in stream.buffer]
    state = stream.state_dict()
    assert isinstance(state["buffer"], dict) and set(state["buffer"]) == {"tokens", "lengths"}
    assert state["buffer"]["tokens"].dtype == torch.int32
    assert state["buffer"]["tokens"].tolist() == [token for document in pending for token in document]
    assert state["buffer"]["lengths"].tolist() == [len(document) for document in pending]
    assert state["cursor"] == stream.cursor and state["rows"] == stream.rows


def test_checkpoint_roundtrip_restores_tokens_order_cursors_and_training_state(tmp_path):
    model, optimizer, stream, train_config = worked_state(tmp_path)
    saved = save_checkpoint(tmp_path/"run", model, optimizer, stream, tiny(), train_config, {"step": 3}, 0, 1)
    pending, cursor, rows = [list(d) for d in stream.buffer], dict(stream.cursor), stream.rows
    weights = {name: value.detach().clone() for name, value in model.state_dict().items()}
    optimizer_state = optimizer.state_dict()
    expected_rows = torch.cat([stream.batch(2, CPU)[0] for _ in range(2)])

    restored_model, restored_optimizer = build_model(tiny(), CPU), None
    restored_optimizer = build_optimizer(restored_model, train_config)
    restored_stream = new_stream(tmp_path)
    load_checkpoint(saved, restored_model, restored_optimizer, restored_stream, 0, 1)

    assert restored_stream.buffer == pending and restored_stream.cursor == cursor
    assert restored_stream.rows == rows
    for name, value in restored_model.state_dict().items(): torch.testing.assert_close(value, weights[name], rtol=0, atol=0)
    assert_tree_equal(restored_optimizer.state_dict(), optimizer_state)
    assert torch.equal(torch.cat([restored_stream.batch(2, CPU)[0] for _ in range(2)]), expected_rows)


def test_checkpoint_written_in_the_old_list_format_still_loads(tmp_path):
    model, optimizer, stream, train_config = worked_state(tmp_path)
    saved = save_checkpoint(tmp_path/"run", model, optimizer, stream, tiny(), train_config, {"step": 1}, 0, 1)
    pending, cursor, rows = [list(d) for d in stream.buffer], dict(stream.cursor), stream.rows

    # Rewrite the rank file as the old writer did: the buffer was a list of token lists.
    rank_file = saved/"rank_0000.pt"
    payload = torch.load(rank_file, map_location="cpu", weights_only=False)
    payload["data"]["buffer"] = [list(d) for d in pending]
    torch.save(payload, rank_file)
    manifest = json.loads((saved/"complete.json").read_text())
    for name, item in manifest["files"].items():
        item["bytes"], item["sha256"] = (saved/name).stat().st_size, sha256(saved/name)
    (saved/"complete.json").write_text(json.dumps(manifest))

    restored_model = build_model(tiny(), CPU)
    restored_optimizer = build_optimizer(restored_model, train_config)
    restored_stream = new_stream(tmp_path)
    load_checkpoint(saved, restored_model, restored_optimizer, restored_stream, 0, 1)
    assert restored_stream.buffer == pending and restored_stream.cursor == cursor and restored_stream.rows == rows


@pytest.mark.parametrize("name", ["model.pt", "rank_0000.pt"])
def test_load_rejects_a_corrupted_checkpoint_file(tmp_path, name):
    model, optimizer, stream, train_config = worked_state(tmp_path)
    saved = save_checkpoint(tmp_path/"run", model, optimizer, stream, tiny(), train_config, {"step": 1}, 0, 1)
    with open(saved/name, "r+b") as file:
        file.seek(64)
        byte = file.read(1)
        file.seek(64)
        file.write(bytes([byte[0] ^ 0xFF]))
    with pytest.raises(ValueError, match=f"checksum mismatch: {name}"):
        load_checkpoint(saved, build_model(tiny(), CPU), build_optimizer(build_model(tiny(), CPU), train_config),
                        new_stream(tmp_path), 0, 1)
