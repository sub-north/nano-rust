//go:build !unix

package nanolize

// noCoreFiles has nothing to turn off where a system writes no core files of its own.
func noCoreFiles() {}
