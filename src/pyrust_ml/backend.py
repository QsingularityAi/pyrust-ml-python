"""Per-estimator policy. Thresholds count work, not just samples."""

from . import _metal

metal_available = _metal.metal_available

# Dispatch, copying and host reductions dominate small operations.
_THRESHOLDS = {
    "assign": 32_000_000,
    "nearest_labels": 32_000_000,
    "topk": 20_000_000,
    "density": 8_000_000,
    "spanning": 6_000_000,
    "bin_features": 120_000,
    "walks": 1_300_000,
    "stats": 150_000_000,
    "transform": 100_000_000,
    "grouped": 16_000_000,
    "centers": 32_000_000,
    "linear": 100_000_000,
    "binary_label": 100_000_000,
    "loss": 100_000_000,
    "bayes": 16_000_000,
    "gaussian": 300_000,
    "store": 16_000_000,
}


def dispatch(model, fit, op, work, cpu, *args):
    policy = model.backend
    if policy not in ("auto", "metal", "cpu"):
        raise ValueError("backend must be 'auto', 'cpu' or 'metal'")
    field = "fit_backend_" if fit else "predict_backend_"
    candidate = policy == "auto" and work >= _THRESHOLDS[op]
    if candidate:
        # The MST still has a serial host scan. Narrow tables rarely offset
        # the cost of moving a quadratic distance matrix back to the CPU.
        if (
            op == "spanning"
            and (args[0].shape[1] < 12 or len(args[0]) > 11000)
            or op == "topk"
            and args[-1] > 16
            or op in ("grouped", "centers")
            and args[-1] > 8
        ):
            candidate = False
    if policy == "metal" or candidate:
        try:
            result = getattr(_metal, op)(*args)
            setattr(model, field, "metal")
            return result
        except _metal.MetalError:
            if policy == "metal":
                raise
    setattr(model, field, "cpu")
    return cpu(*args)
