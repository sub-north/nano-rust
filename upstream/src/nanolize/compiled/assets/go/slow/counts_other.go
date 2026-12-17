// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//go:build !unix

package nanolizeslow

// shared has no file here: the counts stay the process's own.
func shared() *[counted]int64 { return nil }
