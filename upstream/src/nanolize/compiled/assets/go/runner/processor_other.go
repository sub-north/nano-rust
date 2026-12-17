//go:build !unix

package nanolize

import "time"

var began = time.Now()

// processorSeconds has no clock of the process here: the time that passed stands for it.
func processorSeconds() float64 { return time.Since(began).Seconds() }
