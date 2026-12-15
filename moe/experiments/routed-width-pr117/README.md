# Earlier routed-width runs

These four `d768-240tpp` runs from [PR #117](https://github.com/Interactive-Active-AI/NextTransformer/pull/117)
kept shared expert width at 768 and varied routed expert width. GDN used 448, GDN-2 used 352, and KDA+ and
Mamba-3 used 320. The [shared-width runs](../shared-width-20261212/) supersede them on the leaderboard.

The [original evidence](moe/) is preserved byte for byte. Resolve `moe/` paths in these records relative to
this directory. Run `python -m pytest tests/test_moe_shared_width_results.py -q` from the repository root
to validate this archive separately from the current results.
