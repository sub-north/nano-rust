# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Synthetic before-version: resolve ordinary dictionary settings."""


def get_setting(config: dict, key: str, default=None):
    if key in config:
        selected = config[key]
        return selected
    else:
        selected = default
        return selected
