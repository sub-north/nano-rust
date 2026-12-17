//go:build linux

package nanolize

import (
	"runtime"
	"syscall"
)

// ownGroup is how a case's process is started: the head of a process group of its own, and ended
// by the system when this program ends. A run that is ended by its process group (how a job ends a
// check) does not reach a case's group; without this a case that never ends would go on with
// nobody left to end it. (What the case itself left running is ended by this program at the
// case's end, as before; where the program is ended first, it is not reached.)
func ownGroup() *syscall.SysProcAttr {
	// The signal is tied to the thread that starts the case: the goroutine that starts every
	// case keeps its thread from here on, to the program's end. Only a program that starts cases does this: a benchmark's workloads and
	// a scenario's own function run on a goroutine that is free to move.
	runtime.LockOSThread()
	return &syscall.SysProcAttr{Setpgid: true, Pdeathsig: syscall.SIGKILL}
}
