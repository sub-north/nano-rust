// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package nanolizeslow

import "time"

var base = time.Now()

// steady is a clock that only goes on, in nanoseconds.
func steady() int64 { return int64(time.Since(base)) }
