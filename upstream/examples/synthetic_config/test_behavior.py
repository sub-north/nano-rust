# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The original contract stays unchanged during both demonstration edits."""

import unittest

from app import get_setting


class SettingBehaviorTests(unittest.TestCase):
    def test_present_values_are_retained(self):
        for value in (0, False, "", None, [], {}, "configured", 42):
            with self.subTest(value=value):
                self.assertIs(get_setting({"setting": value}, "setting", "fallback"), value)

    def test_absent_key_uses_exact_default(self):
        fallback = object()
        self.assertIs(get_setting({}, "setting", fallback), fallback)

    def test_implicit_default_is_none(self):
        self.assertIsNone(get_setting({}, "missing"))


if __name__ == "__main__":
    unittest.main()
