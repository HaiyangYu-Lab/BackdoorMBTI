import torch


class ModelTamperingBase:
    attack_type = "model_tampering"

    def __init__(self, args=None) -> None:
        self.args = args
        self.enable_quantization = bool(
            getattr(self.args, "tbt_enable_quantization", False)
        )
        self.quantization_bits = int(getattr(self.args, "tbt_quantization_bits", 8))

    def prepare_model(self, model):
        if self.enable_quantization:
            return self.quantize_model(model)
        return model

    def quantize_model(self, model):
        half_levels = 2 ** (self.quantization_bits - 1) - 1
        with torch.no_grad():
            for parameter in model.parameters():
                if not parameter.is_floating_point():
                    continue
                max_value = parameter.abs().max()
                if max_value == 0:
                    continue
                step = max_value / half_levels
                parameter.copy_(
                    torch.round(parameter / step).clamp(-half_levels, half_levels)
                    * step
                )
        return model

    def tamper_model(self, model):
        raise NotImplementedError
