//go:build unix

package nanolize

import (
	"io"
	"os"
	"os/exec"
	"syscall"
	"time"
)

// how one scenario's process ended: what it handed back through the pipe, what it wrote, how it
// failed, and whether it was ended for its time.
type caseEnd struct {
	answer, stdout, stderr []byte
	failure                error
	late                   bool
}

func unnamed() *os.File {
	file, err := os.CreateTemp("", "nanolize-case-")
	if err != nil {
		return nil
	}
	os.Remove(file.Name())
	return file
}

func readBack(file *os.File) []byte {
	if file == nil {
		return nil
	}
	defer file.Close()
	size, _ := file.Seek(0, io.SeekEnd)
	if size > maxRead {
		size = maxRead
	}
	data := make([]byte, size)
	file.ReadAt(data, 0)
	return data
}

// inGroup starts this program again for one scenario, as the head of a process group of its
// own, and waits for that process alone; what the group still holds then is ended. The output
// goes to files without a name, so a process the case left behind cannot keep this program
// waiting on it, and the answer comes through a pipe (the child's descriptor 3).
func inGroup(program, reported string, limit float64) caseEnd {
	var result caseEnd
	reading, writing, err := os.Pipe()
	if err != nil {
		result.failure = err
		return result
	}
	out, errors := unnamed(), unnamed()
	child := exec.Command(program, "--case", reported)
	if out != nil && errors != nil {
		child.Stdout, child.Stderr = out, errors
	}
	child.ExtraFiles = []*os.File{writing}
	child.Env = append(os.Environ(), returnedTo+"=3")
	child.SysProcAttr = ownGroup()
	if err := child.Start(); err != nil {
		writing.Close()
		reading.Close()
		result.failure = err
		return result
	}
	writing.Close()
	done := make(chan error, 1)
	go func() { done <- child.Wait() }()
	if limit > 0 {
		select {
		case result.failure = <-done:
		case <-time.After(time.Duration(limit * float64(time.Second))):
			result.late = true
			syscall.Kill(-child.Process.Pid, syscall.SIGKILL)
			result.failure = <-done
		}
	} else {
		result.failure = <-done
	}
	syscall.Kill(-child.Process.Pid, syscall.SIGKILL) // whatever the case left running
	// The answer is read after the group is gone: nothing holds the pipe's other end any more.
	result.answer, _ = io.ReadAll(io.LimitReader(reading, maxRead))
	reading.Close()
	result.stdout, result.stderr = readBack(out), readBack(errors)
	return result
}
