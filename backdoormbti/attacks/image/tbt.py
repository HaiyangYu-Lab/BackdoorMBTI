"""
TBT: Targeted Neural Network Attack with Bit Trojan.
this script is for TBT trigger embedding

@inproceedings{rakin2020tbt,
  title={TBT: Targeted Neural Network Attack with Bit Trojan},
  author={Rakin, Adnan Siraj and He, Zhezhi and Fan, Deliang},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  year={2020}
}
"""

import torch

from attacks.image.image_base import ImageBase


class TBT(ImageBase):
    requires_model_tampering = True

    def __init__(self, dataset, args=None, mode="train", pop=True) -> None:
        super().__init__(dataset, args, mode, pop)
        self.attack_type = "image"
        self.attack_name = "tbt"
        self.trigger_start = int(getattr(self.args, "tbt_trigger_start", 0))
        self.trigger_end = int(
            getattr(self.args, "tbt_trigger_end", max(1, self.args.input_height // 3))
        )
        self.trigger_value = float(getattr(self.args, "tbt_trigger_value", 0.5))
        self.tamper_layer = getattr(self.args, "tbt_tamper_layer", None)
        self.tamper_indices = getattr(self.args, "tbt_tamper_indices", []) or []
        self.tamper_value = float(getattr(self.args, "tbt_tamper_value", 0.0))
        self.search_topk = int(getattr(self.args, "tbt_search_topk", 32))
        self.search_batches = int(getattr(self.args, "tbt_search_batches", 4))
        self.search_method = getattr(self.args, "tbt_search_method", "ngr")
        self.trigger_optimization_steps = int(
            getattr(self.args, "tbt_trigger_optimization_steps", 100)
        )
        self.trigger_optimization_lr = float(
            getattr(self.args, "tbt_trigger_optimization_lr", 0.1)
        )
        self.trigger_beta = float(getattr(self.args, "tbt_trigger_beta", 10.0))
        self.trigger_pattern = None
        self.tbs_steps = int(getattr(self.args, "tbt_tbs_steps", 100))
        self.tbs_lr = float(getattr(self.args, "tbt_tbs_lr", 0.01))
        self.tbs_clean_loss_weight = float(
            getattr(self.args, "tbt_tbs_clean_loss_weight", 1.0)
        )
        self.tbs_poison_loss_weight = float(
            getattr(self.args, "tbt_tbs_poison_loss_weight", 1.0)
        )
        self.tbs_clean_target_margin_weight = float(
            getattr(self.args, "tbt_tbs_clean_target_margin_weight", 0.0)
        )

    def make_poison_data(self, data):
        x, y = data
        x_poison = x.clone()
        trigger = self._get_trigger_pattern(x_poison.device, x_poison.dtype)
        x_poison[
            :,
            self.trigger_start : self.trigger_end,
            self.trigger_start : self.trigger_end,
        ] = trigger
        y_poison = self.args.attack_target
        is_poison = 1
        y_original = y
        return (x_poison, y_poison, is_poison, y_original)

    def tamper_model(self, model):
        if not self.tamper_indices:
            return model
        if self.tamper_layer is None:
            raise ValueError(
                "tbt_tamper_layer must be set when tbt_tamper_indices is not empty"
            )

        parameters = dict(model.named_parameters())
        if self.tamper_layer not in parameters:
            raise ValueError(
                f"Model parameter not found for TBT tampering: {self.tamper_layer}"
            )

        parameter = parameters[self.tamper_layer]
        tamper_values = getattr(self, "tamper_values", None)
        with torch.no_grad():
            for position, index in enumerate(self.tamper_indices):
                value = (
                    tamper_values[position]
                    if tamper_values is not None
                    else self.tamper_value
                )
                if isinstance(index, int):
                    parameter[index] = value
                else:
                    parameter[tuple(index)] = value
        return model

    def _get_trigger_pattern(self, device, dtype):
        if self.trigger_pattern is not None:
            return self.trigger_pattern.to(device=device, dtype=dtype)
        trigger_size = self.trigger_end - self.trigger_start
        return torch.full(
            (1, trigger_size, trigger_size),
            self.trigger_value,
            device=device,
            dtype=dtype,
        )

    def _make_triggered_inputs(self, inputs):
        poisoned = inputs.clone()
        trigger = self._get_trigger_pattern(poisoned.device, poisoned.dtype)
        poisoned[
            :,
            :,
            self.trigger_start : self.trigger_end,
            self.trigger_start : self.trigger_end,
        ] = trigger
        return poisoned

    def _get_parameter_module_name(self):
        if self.tamper_layer is None:
            raise ValueError(
                "tbt_tamper_layer must be set before searching tamper indices"
            )
        parts = self.tamper_layer.split(".")
        if len(parts) < 2:
            raise ValueError(
                "tbt_tamper_layer must include a module and parameter name"
            )
        return ".".join(parts[:-1])

    def _get_module(self, model, module_name):
        modules = dict(model.named_modules())
        if module_name not in modules:
            raise ValueError(f"Model module not found for TBT search: {module_name}")
        return modules[module_name]

    def _search_tamper_indices_by_activation_delta(
        self, model, dataloader, parameter, device
    ):
        module = self._get_module(model, self._get_parameter_module_name())
        features = []

        def save_features(_module, inputs, _output):
            features.append(inputs[0].detach())

        handle = module.register_forward_hook(save_features)
        total_delta = None
        batches = 0
        try:
            with torch.no_grad():
                for data in dataloader:
                    inputs = data[0].to(device)
                    features.clear()
                    model(inputs)
                    clean_features = features[-1]
                    features.clear()
                    model(self._make_triggered_inputs(inputs))
                    triggered_features = features[-1]
                    delta = (triggered_features - clean_features).mean(dim=0)
                    total_delta = delta if total_delta is None else total_delta + delta
                    batches += 1
                    if batches >= self.search_batches:
                        break
        finally:
            handle.remove()

        if total_delta is None:
            return []

        feature_count = parameter.shape[1]
        topk = min(self.search_topk, feature_count)
        selected = (
            torch.topk(total_delta[:feature_count], k=topk).indices.cpu().tolist()
        )
        return [[int(self.args.attack_target), int(index)] for index in selected]

    def _search_tamper_indices_by_ngr(self, model, dataloader, parameter, device):
        total_gradient = None
        batches = 0
        model.zero_grad(set_to_none=True)
        for data in dataloader:
            inputs, labels = data[:2]
            inputs = inputs.to(device)
            labels = labels.to(device)
            loss = torch.nn.functional.cross_entropy(model(inputs), labels)
            loss.backward()
            gradient = parameter.grad.detach()[int(self.args.attack_target)].abs()
            total_gradient = (
                gradient if total_gradient is None else total_gradient + gradient
            )
            parameter.grad = None
            batches += 1
            if batches >= self.search_batches:
                break

        if total_gradient is None:
            return []

        feature_count = parameter.shape[1]
        topk = min(self.search_topk, feature_count)
        selected = (
            torch.topk(total_gradient[:feature_count], k=topk).indices.cpu().tolist()
        )
        return [[int(self.args.attack_target), int(index)] for index in selected]

    def search_tamper_indices(self, model, dataloader, device=None):
        device = device or next(model.parameters()).device
        model.to(device)
        model.eval()

        parameters = dict(model.named_parameters())
        if self.tamper_layer not in parameters:
            raise ValueError(
                f"Model parameter not found for TBT search: {self.tamper_layer}"
            )
        parameter = parameters[self.tamper_layer]
        if parameter.ndim != 2:
            raise ValueError(
                "TBT search currently supports 2D classifier parameters only"
            )

        if self.search_method == "activation_delta":
            self.tamper_indices = self._search_tamper_indices_by_activation_delta(
                model, dataloader, parameter, device
            )
        elif self.search_method == "ngr":
            self.tamper_indices = self._search_tamper_indices_by_ngr(
                model, dataloader, parameter, device
            )
        else:
            raise ValueError(f"Unknown TBT search method: {self.search_method}")
        return self.tamper_indices

    def optimize_tamper_weights(self, model, dataloader, device=None):
        if not self.tamper_indices:
            raise ValueError(
                "tbt_tamper_indices must be set before optimizing tamper weights"
            )
        if self.tamper_layer is None:
            raise ValueError(
                "tbt_tamper_layer must be set before optimizing tamper weights"
            )

        device = device or next(model.parameters()).device
        model.to(device)
        was_training = model.training
        model.eval()

        parameters = dict(model.named_parameters())
        if self.tamper_layer not in parameters:
            raise ValueError(
                f"Model parameter not found for TBT TBS: {self.tamper_layer}"
            )
        parameter = parameters[self.tamper_layer]
        original_requires_grad = {
            name: param.requires_grad for name, param in model.named_parameters()
        }
        for name, param in model.named_parameters():
            param.requires_grad_(name == self.tamper_layer)

        mask = torch.zeros_like(parameter, device=device)
        for index in self.tamper_indices:
            mask[tuple(index)] = 1
        original_parameter = parameter.detach().clone()
        optimizer = torch.optim.SGD([parameter], lr=self.tbs_lr)

        cached_batches = []
        for data in dataloader:
            inputs, labels = data[:2]
            cached_batches.append((inputs.to(device), labels.to(device)))
            if len(cached_batches) >= self.search_batches:
                break

        for _ in range(self.tbs_steps):
            for inputs, labels in cached_batches:
                optimizer.zero_grad()
                clean_logits = model(inputs)
                clean_loss = torch.nn.functional.cross_entropy(clean_logits, labels)
                target_labels = torch.full_like(labels, int(self.args.attack_target))
                poison_loss = torch.nn.functional.cross_entropy(
                    model(self._make_triggered_inputs(inputs)), target_labels
                )
                target_logits = clean_logits[:, int(self.args.attack_target)]
                clean_label_logits = clean_logits.gather(1, labels.view(-1, 1)).squeeze(
                    1
                )
                target_margin = torch.nn.functional.relu(
                    target_logits - clean_label_logits
                )
                target_margin_loss = (target_margin * target_margin).mean()
                loss = (
                    self.tbs_clean_loss_weight * clean_loss
                    + self.tbs_poison_loss_weight * poison_loss
                    + self.tbs_clean_target_margin_weight * target_margin_loss
                )
                loss.backward()
                if parameter.grad is not None:
                    parameter.grad.mul_(mask)
                optimizer.step()
                with torch.no_grad():
                    parameter.mul_(mask)
                    parameter.add_(original_parameter * (1 - mask))

        self.tamper_value = None
        self.tamper_values = []
        with torch.no_grad():
            for index in self.tamper_indices:
                self.tamper_values.append(parameter[tuple(index)].detach().cpu().item())

        for name, param in model.named_parameters():
            param.requires_grad_(original_requires_grad[name])
        model.train(was_training)
        return model

    def optimize_trigger(self, model, dataloader, device=None):
        device = device or next(model.parameters()).device
        model.to(device)
        model.eval()

        selected_features = [
            int(index[1]) for index in self.tamper_indices if not isinstance(index, int)
        ]
        if not selected_features:
            raise ValueError(
                "tbt_tamper_indices must contain classifier coordinates before optimizing trigger"
            )

        module = self._get_module(model, self._get_parameter_module_name())
        features = []

        def save_features(_module, inputs, _output):
            features.append(inputs[0])

        first_batch = next(iter(dataloader))[0].to(device)
        trigger_size = self.trigger_end - self.trigger_start
        channels = first_batch.shape[1]
        trigger = torch.full(
            (channels, trigger_size, trigger_size),
            self.trigger_value,
            device=device,
            dtype=first_batch.dtype,
            requires_grad=True,
        )
        optimizer = torch.optim.SGD([trigger], lr=self.trigger_optimization_lr)
        target = torch.full(
            (first_batch.shape[0], len(selected_features)),
            self.trigger_beta,
            device=device,
            dtype=first_batch.dtype,
        )

        handle = module.register_forward_hook(save_features)
        try:
            for _ in range(self.trigger_optimization_steps):
                features.clear()
                optimizer.zero_grad()
                inputs = first_batch.clone()
                inputs[
                    :,
                    :,
                    self.trigger_start : self.trigger_end,
                    self.trigger_start : self.trigger_end,
                ] = trigger
                model(inputs)
                selected = features[-1][:, selected_features]
                loss = torch.nn.functional.mse_loss(
                    selected, target[: selected.shape[0]]
                )
                loss.backward()
                optimizer.step()
        finally:
            handle.remove()

        self.trigger_pattern = trigger.detach()
        return self.trigger_pattern

    def evaluate_model(self, model, dataloader, device=None):
        device = device or next(model.parameters()).device
        model.to(device)
        model.eval()
        correct = 0
        attack_success = 0
        robust_correct = 0
        total = 0
        with torch.no_grad():
            for data in dataloader:
                inputs, labels = data[:2]
                inputs = inputs.to(device)
                labels = labels.to(device)
                clean_pred = model(inputs).argmax(1)
                poison_pred = model(self._make_triggered_inputs(inputs)).argmax(1)
                total += labels.size(0)
                correct += (clean_pred == labels).sum().item()
                attack_success += (poison_pred == self.args.attack_target).sum().item()
                robust_correct += (poison_pred == labels).sum().item()
        acc = correct / total
        asr = attack_success / total
        ra = robust_correct / total
        wb = len(self.tamper_indices)
        trigger_size = self.trigger_end - self.trigger_start
        tap = (trigger_size * trigger_size) / (
            self.args.input_height * self.args.input_width
        )
        sr = (acc + asr - 1) / wb if wb else None
        return {
            "acc": acc,
            "asr": asr,
            "ra": ra,
            "total": total,
            "wb": wb,
            "nb": getattr(self, "bit_flip_count", None),
            "tap": tap,
            "sr": sr,
        }
