#!/usr/bin/env python3
"""
lora.py: a hand-rolled LoRA fine-tune of a small LLM, measured end to end.

What fine-tuning is, in one line: run the model on (prompt, answer) pairs,
measure how wrong its next-token predictions are on the ANSWER tokens
(cross-entropy loss), and nudge weights to make them less wrong.

What LoRA changes: instead of updating every weight matrix W (d_out x d_in),
freeze W and learn a low-rank correction  W' = W + (alpha/r) * B @ A,
with A: r x d_in and B: d_out x r, r = 8. B starts at zero, so the model starts
exactly where it was. Only A and B get gradients and Adam state.

Task (synthetic, seeded): "privilege triage" of made-up email snippets.
Rule: mentions counsel / attorney / legal advice / privileged -> PRIVILEGED.
Two templates per class are held out of training, to check whether the model
learned the rule or memorized templates.

Run:  python lora.py            (writes lora_results.json)
"""
import glob
import json
import math
import os
import random
import threading
import time

import torch
import torch.nn as nn
from torch.profiler import ProfilerActivity, profile
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
HERE = os.path.dirname(os.path.abspath(__file__))
R, ALPHA, LR, BATCH, EPOCHS, SEED = 8, 16, 2e-4, 8, 2, 0
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
ABORT_C = 85.0

# ------------------------------------------------------------ thermal guard
