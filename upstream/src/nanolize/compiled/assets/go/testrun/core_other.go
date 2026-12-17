// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//go:build !unix

package main

// noCoreFiles has nothing to turn off where a system writes no core files of its own.
func noCoreFiles() {}
