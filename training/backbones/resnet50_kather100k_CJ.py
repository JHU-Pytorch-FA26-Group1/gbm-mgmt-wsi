"""ResNet-50 Kather100K backbone (_CJ)."""
import torch.nn as nn


def _extract_module(obj) -> nn.Module:
    if isinstance(obj, nn.Module):
        return obj
    if isinstance(obj, (tuple, list)):
        for item in obj:
            if isinstance(item, nn.Module):
                return item
    if isinstance(obj, dict):
        for key in ("model", "module", "net", "network"):
            val = obj.get(key)
            if isinstance(val, nn.Module):
                return val
    raise TypeError(f"Expected nn.Module, got {type(obj).__name__}")


def _strip_head(model: nn.Module) -> int:
    if hasattr(model, "fc") and isinstance(model.fc, nn.Module):
        in_f = getattr(model.fc, "in_features", None)
        model.fc = nn.Identity()
        if in_f is not None:
            return int(in_f)
    if hasattr(model, "classifier") and isinstance(model.classifier, nn.Module):
        if isinstance(model.classifier, nn.Linear):
            in_f = model.classifier.in_features
            model.classifier = nn.Identity()
            return int(in_f)
        if isinstance(model.classifier, nn.Sequential) and len(model.classifier) > 0:
            last = model.classifier[-1]
            in_f = getattr(last, "in_features", None)
            model.classifier[-1] = nn.Identity()
            if in_f is not None:
                return int(in_f)
    raise AttributeError(f"Could not strip classification head on {type(model).__name__}")


def build(settings=None, pretrained: bool = True):
    del settings
    from tiatoolbox.models.architecture import get_pretrained_model

    raw = (
        get_pretrained_model(pretrained_model="resnet50-kather100k")
        if pretrained
        else get_pretrained_model(pretrained_model="resnet50-kather100k", pretrained_weights=None)
    )
    model = _extract_module(raw)
    return model, _strip_head(model)
