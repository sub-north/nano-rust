// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//go:build unix

package nanolizeslow

import (
	"syscall"
	"unsafe"
)

// shared is the file NANOLIZE_SLOW_COUNTS names, emptied, as memory of the process; nil where
// no file is named or it cannot be had.
func shared() *[counted]int64 {
	path, named := syscall.Getenv("NANOLIZE_SLOW_COUNTS")
	if !named || path == "" {
		return nil
	}
	file, err := syscall.Open(path, syscall.O_RDWR|syscall.O_CREAT|syscall.O_TRUNC, 0o644)
	if err != nil {
		return nil
	}
	defer syscall.Close(file)
	size := int(unsafe.Sizeof(*counts))
	if syscall.Ftruncate(file, int64(size)) != nil {
		return nil
	}
	memory, err := syscall.Mmap(file, 0, size, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_SHARED)
	if err != nil {
		return nil
	}
	return (*[counted]int64)(unsafe.Pointer(&memory[0]))
}
