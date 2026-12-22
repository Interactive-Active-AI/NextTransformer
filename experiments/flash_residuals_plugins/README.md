# Experimental Flash Residuals plugins

From the repository root, opt in to either track for research runs.

```bash
export NEXTTRANSFORMER_METHOD_PATHS="$PWD/experiments/flash_residuals_plugins"
export NEXTT_MOE_METHOD_PATHS="$PWD/experiments/flash_residuals_plugins/moe"
```

Dense discovers `dense_gated` and `dense_single_pass_mhc`. MoE discovers `moe_gated`.
Each loader reads the immediate children of its own root. Leave both variables
unset when checking published configurations and fingerprints.
