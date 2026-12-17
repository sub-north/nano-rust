// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//go:build unix && !linux

package nanolizeslow

import "syscall"

// processor is the processor time the process has used, in nanoseconds.
func processor() int64 {
	var used syscall.Rusage
	if syscall.Getrusage(syscall.RUSAGE_SELF, &used) != nil {
		return steady()
	}
	return (int64(used.Utime.Sec)+int64(used.Stime.Sec))*1e9 + (int64(used.Utime.Usec)+int64(used.Stime.Usec))*1e3
}
