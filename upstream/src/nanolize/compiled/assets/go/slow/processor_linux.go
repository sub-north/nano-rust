// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//go:build linux

package nanolizeslow

import (
	"syscall"
	"unsafe"
)

// processor is the processor time the process has used, in nanoseconds. The calling thread's
// clock is asked first, for what the asking does: in a process with a limit of processor time
// (ulimit -t) or a timer of it, the system keeps the process's time by ticks and its clock
// stands between two of them (a fifth of a millisecond of work reads as none). Asked for the
// thread's time, the system counts what that thread used up to now, into the process's too.
func processor() int64 {
	var spent syscall.Timespec
	syscall.Syscall(syscall.SYS_CLOCK_GETTIME, 3, uintptr(unsafe.Pointer(&spent)), 0)
	if _, _, failed := syscall.Syscall(syscall.SYS_CLOCK_GETTIME, 2, uintptr(unsafe.Pointer(&spent)), 0); failed != 0 {
		return steady()
	}
	return int64(spent.Sec)*1e9 + int64(spent.Nsec)
}
