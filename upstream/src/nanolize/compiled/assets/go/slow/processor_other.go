// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//go:build !unix

package nanolizeslow

// processor has no clock of the process here: the time that passed stands for it.
func processor() int64 { return steady() }
