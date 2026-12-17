// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The verifier's runner of designed Go test files.
//
//	<program> --report <junit.xml> [--only a,b] [--case name] [--case-seconds S]
//
// A designed test file is Go's own; the verifier compiles each into a test binary beside this
// program and names it in <program>.json with the tests it read in the file's text. Those names
// are the cases: nothing a binary prints makes one. Each case is one start of its binary, in a
// process group of its own that is ended when the case ends or takes longer than --case-seconds,
// so a case that dies (also by the knockout, which ends the process with status 86) ends
// itself and not the run, and nothing a case started outlives it. A case passed when its
// process ended with success and Go's own line said that the test passed: a TestMain that ends
// the process without running anything passes nothing. The JUnit file is written after every
// case: classname is the designed file, name the test, and a failure says how the case ended
// (type exit, signal or timeout). A case's working directory is the directory this program was
// started in (the tree). With --case it runs that one test with the binary's own output and
// ends as the case ended.
package main

import (
	"encoding/json"
	"encoding/xml"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"syscall"
	"time"
)

const (
	knocked  = 86                       // the status of a case that entered knocked-out code
	running  = "NANOLIZE_CASE"          // set for a case's process: the verifier's init arms the knockout where it is
	maxShown = 4000                     // characters of a failed case's output that the report keeps (its end)
	maxRead  = 1 << 20                  // bytes read of a case's output (its end)
)

type binary struct {
	File   string   `json:"file"`   // the designed file, relative to the tree
	Binary string   `json:"binary"` // its test binary, relative to this program's directory
	Cases  []string `json:"cases"`  // the tests the verifier read in the file's text
}

type testcase struct {
	XMLName   xml.Name `xml:"testcase"`
	Classname string   `xml:"classname,attr"`
	Name      string   `xml:"name,attr"`
	Time      string   `xml:"time,attr"`
	Failure   *failure `xml:"failure,omitempty"`
	Skipped   *skipped `xml:"skipped,omitempty"`
}

type failure struct {
	Type    string `xml:"type,attr"`
	Message string `xml:"message,attr"`
	Text    string `xml:",chardata"`
}

type skipped struct {
	Message string `xml:"message,attr"`
}

type testsuite struct {
	XMLName  xml.Name   `xml:"testsuite"`
	Name     string     `xml:"name,attr"`
	Tests    int        `xml:"tests,attr"`
	Failures int        `xml:"failures,attr"`
	Errors   int        `xml:"errors,attr"`
	Skipped  int        `xml:"skipped,attr"`
	Cases    []testcase `xml:"testcase"`
}

func fail(why any) {
	fmt.Fprintln(os.Stderr, "nanolize:", why)
	os.Exit(1)
}

// printable is text as an XML file may hold it: the characters XML 1.0 has no place for are
// written out, so that a case that printed one still has a report.
func printable(text string) string {
	var out strings.Builder
	for _, char := range strings.ToValidUTF8(text, "�") {
		if char == '\t' || char == '\n' || char == '\r' || (char >= 0x20 && char != 0xFFFE && char != 0xFFFF) {
			out.WriteRune(char)
		} else {
			fmt.Fprintf(&out, "\\x%02x", char)
		}
	}
	return out.String()
}

func write(report string, suite testsuite) {
	suite.Tests = len(suite.Cases)
	data, err := xml.MarshalIndent(suite, "", "  ")
	if err != nil {
		fail(err)
	}
	temporary := report + ".tmp"
	if err := os.WriteFile(temporary, append([]byte(xml.Header), data...), 0o644); err != nil {
		fail(err)
	}
	if err := os.Rename(temporary, report); err != nil {
		fail(err)
	}
}

// ended is how one start of a binary for one test ended: what it wrote (the end of it), its
// status, the signal that ended it, and whether it was ended for its time.
type ended struct {
	output  string
	status  int
	signal  int
	late    bool
	started error
}

// run starts the binary for one test in a process group of its own and waits for the test's
// process alone; what the group still holds then is ended. The output goes to a file without a
// name, which a process the case left behind cannot keep this program waiting on.
func run(path, name string, limit float64, own bool) ended {
	child := exec.Command(path, "-test.run", "^"+regexp.QuoteMeta(name)+"$", "-test.count=1", "-test.v", "-test.paniconexit0")
	child.Env = append(os.Environ(), running+"=1")
	child.SysProcAttr = ownGroup()
	var kept *os.File
	if own {
		child.Stdout, child.Stderr = os.Stdout, os.Stderr
	} else {
		file, err := os.CreateTemp("", "nanolize-case-")
		if err != nil {
			return ended{started: err}
		}
		os.Remove(file.Name())
		defer file.Close()
		kept, child.Stdout, child.Stderr = file, file, file
	}
	if err := child.Start(); err != nil {
		return ended{started: err}
	}
	done := make(chan error, 1)
	go func() { done <- child.Wait() }()
	var result ended
	var failure error
	if limit > 0 {
		select {
		case failure = <-done:
		case <-time.After(time.Duration(limit * float64(time.Second))):
			result.late = true
			syscall.Kill(-child.Process.Pid, syscall.SIGKILL)
			failure = <-done
		}
	} else {
		failure = <-done
	}
	syscall.Kill(-child.Process.Pid, syscall.SIGKILL) // whatever the case left running
	if exit, ok := failure.(*exec.ExitError); ok {
		state := exit.Sys().(syscall.WaitStatus)
		if state.Signaled() {
			result.signal = int(state.Signal())
		} else {
			result.status = state.ExitStatus()
		}
	} else if failure != nil {
		result.started = failure
	}
	if kept != nil {
		size, _ := kept.Seek(0, io.SeekEnd)
		from := int64(0)
		if size > maxRead {
			from = size - maxRead
		}
		data := make([]byte, size-from)
		kept.ReadAt(data, from)
		result.output = string(data)
	}
	return result
}

func main() {
	noCoreFiles() // a case's process takes the limit over
	var report, one string
	var only map[string]bool
	limit := 0.0
	arguments := os.Args[1:]
	for index := 0; index+1 < len(arguments); index += 2 {
		switch arguments[index] {
		case "--report":
			report = arguments[index+1]
		case "--case":
			one = arguments[index+1]
		case "--only":
			only = map[string]bool{}
			for _, item := range strings.Split(arguments[index+1], ",") {
				if item != "" {
					only[item] = true
				}
			}
		case "--case-seconds":
			seconds, err := strconv.ParseFloat(arguments[index+1], 64)
			if err != nil || seconds < 0 {
				fail("--case-seconds is no number of seconds")
			}
			limit = seconds
		case "--calls", "--sample-seconds", "--max-call-seconds": // a benchmark's: nothing here
		default:
			fail("unknown option " + arguments[index])
		}
	}
	if len(arguments)%2 != 0 || (report == "" && one == "") {
		fail("--report <path> is required")
	}
	program, err := os.Executable()
	if err != nil {
		fail(err)
	}
	listed, err := os.ReadFile(program + ".json")
	if err != nil {
		fail(err)
	}
	var binaries []binary
	if err := json.Unmarshal(listed, &binaries); err != nil {
		fail(err)
	}
	said := func(how, name string) *regexp.Regexp {
		return regexp.MustCompile(`(?m)^--- ` + how + `: ` + regexp.QuoteMeta(name) + ` \(`)
	}
	suite := testsuite{Name: "nanolize"}
	for _, item := range binaries {
		path := filepath.Join(filepath.Dir(program), item.Binary)
		for _, name := range item.Cases {
			if one != "" {
				if name != one {
					continue
				}
				result := run(path, name, limit, true)
				if result.started != nil || result.status != 0 || result.signal != 0 || result.late {
					os.Exit(1)
				}
				os.Exit(0)
			}
			if only != nil && !only[name] {
				continue
			}
			started := time.Now()
			result := run(path, name, limit, false)
			record := testcase{Classname: item.File, Name: name, Time: fmt.Sprintf("%.3f", time.Since(started).Seconds())}
			kind, message := "", ""
			switch {
			case result.late:
				kind, message = "timeout", fmt.Sprintf("took longer than %g seconds", limit)
			case result.started != nil:
				kind, message = "runner", result.started.Error()
			case result.signal != 0:
				kind, message = "signal", "signal "+strconv.Itoa(result.signal)
			case result.status == knocked:
				kind, message = "exit", "entered knocked-out code"
			case result.status != 0:
				kind, message = "exit", "status "+strconv.Itoa(result.status)
			case said("SKIP", name).MatchString(result.output):
				record.Skipped = &skipped{Message: "skipped"}
				suite.Skipped++
			case !said("PASS", name).MatchString(result.output):
				// The process ended with success and the test never said that it passed.
				kind, message = "exit", "the test did not run to its end"
			}
			if kind != "" {
				output := result.output
				if len(output) > maxShown {
					output = output[len(output)-maxShown:]
				}
				record.Failure = &failure{Type: kind, Message: message, Text: printable(output)}
				suite.Failures++
			}
			suite.Cases = append(suite.Cases, record)
			write(report, suite) // after every case: a run that is stopped leaves what it reached
		}
	}
	if one != "" {
		fail("no test " + one)
	}
	write(report, suite)
	if len(suite.Cases) == 0 {
		fail("no test was run: the designed files name none, or --only names none of them")
	}
	if suite.Failures > 0 {
		os.Exit(1)
	}
}
