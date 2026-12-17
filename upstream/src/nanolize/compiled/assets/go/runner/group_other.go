//go:build !unix

package nanolize

import (
	"bytes"
	"io"
	"os"
	"os/exec"
)

type caseEnd struct {
	answer, stdout, stderr []byte
	failure                error
	late                   bool
}

// inGroup starts this program again for one scenario. Where a system has no process groups the
// case is one process, waited for to its end.
func inGroup(program, reported string, limit float64) caseEnd {
	var result caseEnd
	var out, errors bytes.Buffer
	reading, writing, err := os.Pipe()
	if err != nil {
		result.failure = err
		return result
	}
	child := exec.Command(program, "--case", reported)
	child.Stdout, child.Stderr = &out, &errors
	child.ExtraFiles = []*os.File{writing}
	child.Env = append(os.Environ(), returnedTo+"=3")
	result.failure = child.Start()
	writing.Close()
	if result.failure == nil {
		result.answer, _ = io.ReadAll(reading)
		result.failure = child.Wait()
	}
	reading.Close()
	result.stdout, result.stderr = out.Bytes(), errors.Bytes()
	return result
}
