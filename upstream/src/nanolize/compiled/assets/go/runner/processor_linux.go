//go:build linux

package nanolize

import (
	"syscall"
	"unsafe"
)

// processorSeconds is the processor time this process has used, from the clock of the process
// (CLOCK_PROCESS_CPUTIME_ID): it does not count the time in which the process was not allowed to run.
// The calling thread's clock is asked first, for what the asking does: in a process with a limit
// of processor time (ulimit -t) or a timer of it, the system keeps the process's time by ticks and
// its clock stands between two of them (a call of a fifth of a millisecond reads as none). Asked
// for the thread's time, the system counts what that thread used up to now, into the process's too.
func processorSeconds() float64 {
	var spent syscall.Timespec
	syscall.Syscall(syscall.SYS_CLOCK_GETTIME, 3, uintptr(unsafe.Pointer(&spent)), 0)
	if _, _, failed := syscall.Syscall(syscall.SYS_CLOCK_GETTIME, 2, uintptr(unsafe.Pointer(&spent)), 0); failed != 0 {
		return 0
	}
	return float64(spent.Sec) + float64(spent.Nsec)/1e9
}
