// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package nanolizeslow

// What the guards decided, counted. A reader names a file in NANOLIZE_SLOW_COUNTS when it starts
// the program, and the counts are kept in that file: the numbers below in this order, each a
// 64-bit integer in the machine's byte order. The file is the memory the counts are kept in (a
// shared mapping), so keeping them costs the same with a file and without one, and the file is
// current whenever it is read, also after the process was killed. A process empties the file
// when it starts: it holds the counts of the process that started last. What the package's own
// measuring at the start entered is not counted. The counts are exact where one goroutine at a
// time is in the slowed code.
const (
	countCalls   = iota // outermost calls of the slowed code
	countBelow          // calls that were entered below an outermost one
	countSeen           // nanoseconds the outermost calls took as they were counted (after the bound by processor time)
	countSpend          // nanoseconds the guards set out to spend again: for each call, the factor times its time and its marking
	countHeld           // outermost calls whose time was cut to the processor time the process used meanwhile
	countRead           // readings of the processor time at an entry
	countMarking        // nanoseconds: what the marking of one outermost call was measured to take
	countFactor         // the program's factor, in millionths
	counted
)

var counts = new([counted]int64)
