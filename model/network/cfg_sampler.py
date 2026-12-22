from copy import deepcopy

import torch


# A wrapper model for Classifier-free guidance **SAMPLING** only
# https://arxiv.org/abs/2207.12598
class ClassifierFreeSampleModel:
    def __init__(self, model, strict_text_uncond=False):
        self.model = model  # model is the actual model to run
        self.strict_text_uncond = bool(strict_text_uncond)

    def __call__(self, x, timesteps, y=None, **kwargs):
        scale = y["scale"]
        if torch.is_tensor(scale):
            unit_guidance = (
                not scale.requires_grad
                and scale.numel() > 0
                and bool(torch.all(scale == 1))
            )
        else:
            unit_guidance = scale == 1
        supports_attention_branch = hasattr(self.model, "set_attention_branch")
        if unit_guidance:
            # u + 1 * (c - u) = c: neither unconditional inputs nor its
            # forward pass are needed. Return every conditional output head.
            try:
                if supports_attention_branch:
                    self.model.set_attention_branch("conditional")
                return self.model(x, timesteps, y, **kwargs)
            finally:
                if supports_attention_branch:
                    self.model.set_attention_branch("conditional")

        # 这里只关掉了文本，因为别的模态在create_mask的时候已经关掉了，已经在y["f_uncond"]里了: y_uncond["f_cond"] = y["f_uncond"]
        y_uncond = deepcopy(y)
        if y.get("camera_valid") is not None:
            # Match the same explicit cond/uncond policy as the camera MLP.
            if y.get("camera_valid_uncond") is None:
                raise ValueError("CFG with motion camera PRoPE requires camera_valid_uncond")
            y_uncond["camera_valid"] = y["camera_valid_uncond"]
        # 只在 encoded_text 存在且不为 None 时才进行零化处理
        if "encoded_text" in y and y["encoded_text"] is not None:
            y_uncond["encoded_text"] = torch.zeros_like(y["encoded_text"])
        if self.strict_text_uncond:
            for key in ("has_text_sample", "has_coord_sample"):
                value = y_uncond.get(key)
                if torch.is_tensor(value):
                    y_uncond[key] = torch.zeros_like(value, dtype=torch.bool)
        if "f_uncond" in y:
            y_uncond["f_cond"] = y["f_uncond"]
        if "multi_text_data" in y and y["multi_text_data"].get("text_embed") is not None:
            y_uncond["multi_text_data"]["text_embed"] = torch.zeros_like(
                y["multi_text_data"]["text_embed"]
            )

        try:
            if supports_attention_branch:
                self.model.set_attention_branch("conditional")
            out = self.model(x, timesteps, y, **kwargs)
            if supports_attention_branch:
                self.model.set_attention_branch("unconditional")
            out_uncond = self.model(x, timesteps, y_uncond, **kwargs)
        finally:
            if supports_attention_branch:
                self.model.set_attention_branch("conditional")
        outputs = dict()
        for k in out:
            if not torch.is_tensor(out[k]) or not torch.is_floating_point(out[k]):
                outputs[k] = out[k]
                continue
            outputs[k] = out_uncond[k] + y["scale"] * (out[k] - out_uncond[k]) # cfg的真正实现
        return outputs

    def parameters(self):
        return self.model.parameters()

    def named_parameters(self):
        return self.model.named_parameters()
