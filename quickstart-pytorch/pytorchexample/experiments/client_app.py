"""Flower client dispatcher for the configured experiment protocol."""

from flwr.app import Context, Message
from flwr.clientapp import ClientApp

from pytorchexample.experiments.shared.client import (
    evaluate_client,
    train_client,
)
from pytorchexample.shared.config import require_config_string

app = ClientApp()


def _poisoning_flags(context: Context) -> tuple[bool, bool]:
    """Return (label_flipping_enabled, overlay_enabled) for the configured type."""
    experiment_type = require_config_string(
        context.run_config["experiment-type"],
        "experiment-type",
    )
    if experiment_type == "baseline":
        return False, False
    if experiment_type == "label-flipping":
        return True, False
    if experiment_type == "overlay":
        return False, True
    raise ValueError(
        "experiment-type must be one of 'baseline', 'label-flipping', or 'overlay'."
    )


@app.train()
def train(msg: Message, context: Context):
    label_flipping_enabled, overlay_enabled = _poisoning_flags(context)
    return train_client(
        msg,
        context,
        label_flipping_enabled=label_flipping_enabled,
        overlay_enabled=overlay_enabled,
    )


@app.evaluate()
def evaluate(msg: Message, context: Context):
    _poisoning_flags(context)
    return evaluate_client(msg, context)
