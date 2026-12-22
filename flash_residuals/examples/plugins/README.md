# Experimental Flash Residuals plugins

Optional NextTransformer and MoE integration plugins for research runs (excluded
from the standalone `flash-residuals` wheel and release distribution).

From the repository root, opt in to either track:

```bash
export NEXTTRANSFORMER_METHOD_PATHS="$PWD/flash_residuals/examples/plugins"
export NEXTT_MOE_METHOD_PATHS="$PWD/flash_residuals/examples/plugins/moe"
```

Dense discovers `dense_gated` and `dense_single_pass_mhc`. MoE discovers `moe_gated`.
Each loader reads the immediate children of its own root. Leave both variables
unset when checking published configurations and fingerprints.
