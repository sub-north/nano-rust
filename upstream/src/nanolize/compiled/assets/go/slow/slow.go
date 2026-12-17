// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Package nanolizeslow is the verifier's slowdown of a leaf's Go files. Every function of a slowed
// file begins with
//
//	defer nanolizeslow.Leave(nanolizeslow.Enter())
//
// and the package is given to the build beside the tree's own packages, as an overlay: nothing
// of the tree is written. The first function of the slowed files that is entered takes the time
// (a steady clock); one that is entered below it does nothing else. When the first is left, the
// time that passed is spent again `factor` times, by working. So the slowed code takes
// 1 + factor times its time wherever it is called from, however small it is: what the marking
// of an outermost call takes that its own two readings of the clock do not see is measured once
// when the program starts and counted as part of the call's time. With a factor of 0 every
// function is marked, the clocks are read as with any factor, and nothing is spent (what the two
// unslowed arms of a comparison are built with: a function with the mark is no longer built
// into its caller, whatever the factor). Where more than a millisecond passed, the time is no more than the processor time
// the process used meanwhile: a function that only waits is not slowed. The processor time at
// the entry is read at most every tenth of a millisecond and counted on from there. The time is
// spent by work, and work is counted by the processor's clock too: where the process is taken
// off the processor while it spends, that time does not count as spent (a spending of less than
// a twentieth of a millisecond is counted by the steady clock alone, which costs less than the
// processor's; what its loop goes on beyond its end, a reading of the clock at most, is taken
// off the next one, so that many short calls together spend what they owe).
//
// There is one count for the process: a function another goroutine enters while one is inside
// counts as below it.
//
// What the guards decided is counted (counts.go), for a reader that wants to know what the
// slowdown did and not what a clock made of it. The two clocks are in files of their own
// (clock.go, processor_*.go): the tests of these rules put clocks of their own in their place.
package nanolizeslow

import (
	"sync/atomic"
	"time"
)

const (
	bounded = int64(time.Millisecond)      // a call that took longer is held against the processor time
	reading = int64(time.Millisecond / 10) // the processor time is read no more often than this
	worked  = int64(time.Millisecond / 20) // a spending of this much or more is counted by the processor's clock
	carried = int64(time.Microsecond)      // at most this much of a short spending's overrun is taken off the next
	turns   = 1000                         // marked calls in one round of measuring what the marking takes
)

var (
	depth   int32
	entered int64 // the steady time of the outermost entry
	usedAt  int64 // the processor time at its last reading
	readAt  int64 // the steady time of that reading

	spending float64 // the factor, once the marking is measured; nothing is spent before
	marking  int64   // what marking an outermost call takes that its two readings of the clock do not see
	over     int64   // what the short spendings so far went on beyond what was due
	seen     int64   // what the last outermost call's two readings saw
)

//go:noinline
func marked() { defer Leave(Enter()) }

// Before any code of the tree runs: what a marked call with nothing in it takes as a whole, less
// what its own two readings of the clock see. The least of eight rounds of each: what else the
// machine does only ever adds to one. Then the program's factor holds.
func init() {
	whole, between := int64(1)<<62, int64(1)<<62
	for round := 0; round < 8; round++ {
		begun, saw := steady(), int64(0)
		for turn := 0; turn < turns; turn++ {
			marked()
			saw += seen
		}
		if took := steady() - begun; took < whole {
			whole = took
		}
		if saw < between {
			between = saw
		}
	}
	if whole > between {
		marking = (whole - between) / turns
	}
	// The counts begin here: what the measuring entered is not the program's.
	if kept := shared(); kept != nil {
		counts = kept
	}
	*counts = [counted]int64{}
	counts[countMarking], counts[countFactor] = marking, int64(factor*1e6+0.5)
	spending = factor
}

// Enter is called where a function of a slowed file begins; what it returns is given to Leave.
func Enter() bool {
	if atomic.AddInt32(&depth, 1) != 1 {
		counts[countBelow]++
		return false
	}
	at := steady()
	if at-readAt > reading || readAt == 0 {
		usedAt, readAt = processor(), at
		counts[countRead]++
	}
	entered = at
	return true
}

// Leave is called when that function is left, also by a panic.
func Leave(outermost bool) {
	if !outermost {
		atomic.AddInt32(&depth, -1)
		return
	}
	left := steady()
	passed := left - entered
	if passed > bounded {
		// The processor time since the entry: read now, against what it was at the last reading
		// counted on to the entry.
		used := processor() - (usedAt + (entered - readAt))
		if used < 0 {
			used = 0
		}
		if used < passed {
			passed = used
			counts[countHeld]++
		}
	}
	seen = passed
	spend := int64(float64(passed+marking) * spending)
	counts[countCalls]++
	counts[countSeen] += passed
	counts[countSpend] += spend
	if spend >= worked {
		// By the processor's clock: a stretch in which the process did not run was not spent working.
		for began, owed := processor(), spend; owed > 0; owed = spend - (processor() - began) {
			for end := steady() + owed; steady() < end; {
			}
		}
	} else if spend > over {
		until, read := left+spend-over, steady()
		for read < until {
			read = steady()
		}
		if over = read - until; over > carried {
			over = carried
		}
	} else if spend > 0 {
		over -= spend
	}
	atomic.AddInt32(&depth, -1)
}
