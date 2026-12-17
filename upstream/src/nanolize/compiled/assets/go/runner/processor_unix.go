//go:build unix && !linux

package nanolize

import "syscall"

// processorSeconds is the processor time this process has used, as the system accounts it (user and system).
func processorSeconds() float64 {
	var used syscall.Rusage
	if syscall.Getrusage(syscall.RUSAGE_SELF, &used) != nil {
		return 0
	}
	return float64(used.Utime.Sec+used.Stime.Sec) + float64(used.Utime.Usec+used.Stime.Usec)/1e6
}
