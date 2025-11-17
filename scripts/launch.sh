#!/bin/bash
NUM_GPUS=3
# NCCL_DEBUG=INFO torchrun --nproc_per_node=$NUM_GPUS train.py
torchrun --nproc_per_node=$NUM_GPUS train.py
