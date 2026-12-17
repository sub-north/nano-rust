# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Synthetic simplification preserving present falsey values."""


def get_setting(config: dict, key: str, default=None):
    return config.get(key, default)
