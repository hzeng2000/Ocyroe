# coding=utf-8
# Licensed under the Apache License, Version 2.0 (the "License").
"""Chunked draft loss, weight and KL reduction with activation checkpointing."""

import torch
from torch.utils.checkpoint import checkpoint


def checkpointed_chunk_reduce(function, hidden, *tensors, chunk_size):
    """Sum objective terms over blocks along the first dimension.

    ``chunk_size=0`` evaluates the full dimension once without checkpointing.
    """
    if chunk_size < 0:
        raise ValueError('chunk_size must be nonnegative')
    length = hidden.shape[0]
    if length == 0:
        zero = hidden.sum() * 0
        return zero, zero.detach(), zero.detach()
    tensors = (hidden, *tensors)
    width = chunk_size or length
    use_checkpoint = chunk_size > 0 and torch.is_grad_enabled() and hidden.requires_grad
    loss_sum = weight_sum = kl_sum = 0
    for start in range(0, length, width):
        args = tuple(tensor[start:start + width] for tensor in tensors)
        if use_checkpoint:
            loss, weight, kl = checkpoint(function, *args, use_reentrant=False)
        else:
            loss, weight, kl = function(*args)
        loss_sum = loss_sum + loss
        weight_sum = weight_sum + weight
        kl_sum = kl_sum + kl
    return loss_sum, weight_sum, kl_sum
