"""Construct the 16-pixel GateNet architecture for the saved weights."""

import torch
from DownStreamModel.gatenet.gatenet import GateNet

CONFIG = dict(
    input_shape=(3, 16, 16),
    output_shape=(1,),
    batch_norm_decay=0.1,
    batch_norm_epsilon=0.001,
)


def model():
    # The upstream constructor probes BatchNorm in training mode with batch=1.
    # At 16px its last spatial map is 1x1. Construct at 32px, then size the
    # same architecture's final layer for the actual 16px input.
    net = GateNet(dict(CONFIG, input_shape=(3, 32, 32)))
    net.fc = torch.nn.Linear(16, 1)
    return net
