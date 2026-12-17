//go:build !linux

package nanolize

import "os"

// quiet drops what the process writes through os.Stdout and os.Stderr until the function it
// returns is called (where the descriptors themselves cannot be turned away portably).
func quiet() func() {
	null, err := os.OpenFile(os.DevNull, os.O_WRONLY, 0)
	if err != nil {
		return func() {}
	}
	out, errors := os.Stdout, os.Stderr
	os.Stdout, os.Stderr = null, null
	return func() {
		os.Stdout, os.Stderr = out, errors
		null.Close()
	}
}
