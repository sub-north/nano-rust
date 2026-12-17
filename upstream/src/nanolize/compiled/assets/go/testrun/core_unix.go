// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//go:build unix

package main

import "syscall"

// noCoreFiles keeps this process and every process it starts from writing a core file: a case
// that a signal ends (an abort, a fault) would leave one in its working directory, which is the
// tree, where a file that was not there before reads as a check that changed its inputs.
func noCoreFiles() {
	syscall.Setrlimit(syscall.RLIMIT_CORE, &syscall.Rlimit{Cur: 0, Max: 0})
}
