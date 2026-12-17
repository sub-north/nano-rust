# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Scenes whose checks reach beside the tree they run in."""
import os
from unittest import mock


def beside_the_tree(case):
    """For a test whose checks keep something beside their tree, in the temporary directory where the
    scene lies: a counter, a note of what they saw, a module on the owner's PYTHONPATH, another tree
    they change. A confined check gets a temporary directory of its own and finds none of it, so
    these checks run as the account for the length of the test. What a confined check reaches has
    its own tests (test_check_integrity)."""
    switched = mock.patch.dict(os.environ, {"NANOLIZE_CHECK_SANDBOX": "none"})
    switched.start()
    case.addCleanup(switched.stop)
