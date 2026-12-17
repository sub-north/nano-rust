//go:build unix && !linux

package nanolize

import "syscall"

// ownGroup is how a case's process is started: the head of a process group of its own. (Only
// Linux ends it with the program by itself.)
func ownGroup() *syscall.SysProcAttr { return &syscall.SysProcAttr{Setpgid: true} }
