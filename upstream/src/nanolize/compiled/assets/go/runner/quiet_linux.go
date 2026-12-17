//go:build linux

package nanolize

import "syscall"

// quiet drops what the process writes to its standard output and error, at the descriptors
// (what the code prints, what a library below it prints, a handle someone kept), until the
// function it returns is called: a workload's progress display is no evidence here.
func quiet() func() {
	null, err := syscall.Open("/dev/null", syscall.O_WRONLY, 0)
	if err != nil {
		return func() {}
	}
	out, _ := syscall.Dup(1)
	errors, _ := syscall.Dup(2)
	syscall.Dup3(null, 1, 0)
	syscall.Dup3(null, 2, 0)
	syscall.Close(null)
	return func() {
		syscall.Dup3(out, 1, 0)
		syscall.Dup3(errors, 2, 0)
		syscall.Close(out)
		syscall.Close(errors)
	}
}
