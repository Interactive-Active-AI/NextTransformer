"""Keep stateful native training hooks aligned with Transformers optimizer steps."""

from transformers import TrainerCallback

from .modeling import NextTransformerForCausalLM


class NextTransformerCallback(TrainerCallback):
    """Use with a single-process Trainer, including gradient accumulation."""

    def on_train_begin(self, args, state, control, model, **kwargs):
        if not isinstance(model, NextTransformerForCausalLM):
            raise TypeError("use NextTransformerForCausalLM with this callback")
        if args.world_size != 1 or args.n_gpu > 1:
            raise ValueError("the NextTransformer callback supports single-device training")
        if args.label_smoothing_factor:
            raise ValueError("label smoothing would replace native auxiliary objectives")
        if state.global_step:
            raise ValueError("resuming Trainer checkpoints is not supported")
        self.rows = 0
        if model.config.method == "dense/huginn":
            model.native.set_row_offset(0)
            self.handle = model.register_forward_pre_hook(self._offset, with_kwargs=True)

    def _offset(self, model, args, kwargs):
        if model.training:
            model.native.set_row_offset(self.rows)
            ids = args[0] if args else kwargs["input_ids"]
            self.rows += ids.shape[0]

    def on_step_begin(self, args, state, control, model, **kwargs):
        if model.config.method.startswith("dense/"):
            if model.config.method == "dense/ouro":
                model.native.set_training_stage(state.global_step)
            else:
                model.native.set_step(state.global_step)

    def on_pre_optimizer_step(self, args, state, control, model, **kwargs):
        if model.config.method.startswith("moe/"):
            # Single-rank equivalent of moe.train.balance_routers. Accumulate over all
            # microbatches and let the original router compute its quantile bias.
            for router in model.native.routers():
                router.balance(router.beta_sum, router.beta_count)
                router.beta_sum.zero_()
                router.beta_count.zero_()
                router.load.zero_()
            if hasattr(model.native, "finish_compute_update"):
                model.native.finish_compute_update(world=1)

    def on_train_end(self, args, state, control, model, **kwargs):
        if hasattr(self, "handle"):
            self.handle.remove()
            del self.handle
            model.native.set_row_offset(0)
