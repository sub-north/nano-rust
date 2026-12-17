// Package nanolize is the verifier's side of designed Go benchmark and scenario files.
//
// A designed file is a package of its own (any name but main) that imports this package and
// registers its cases from an init function:
//
//	nanolize.Bench("parse", func() { ... })           // a workload: it asserts nothing
//	nanolize.Scenario("urn", func() string { ... })   // gives inputs, returns a text
//
// The verifier builds the designed files of one kind with this package into one program and
// starts it as
//
//	<program> --report <path> [--calls <json>] [--only a,b] [--case name]
//	          [--sample-seconds <f>] [--max-call-seconds <f>] [--case-seconds <f>]
//
// A benchmark program writes the report of nanolize's Python benchmark runner (one call that is
// not timed, then the timed calls, two clocks). A scenario program runs each case in a process
// of its own and writes the report of the Python scenario runner: what the case printed and how
// it ended. A scenario's process is the head of a process group that is ended when the case
// ends or takes longer than --case-seconds, so nothing a case started outlives it. The program
// writes the report (and its temporary file beside it) and nothing else.
// Nothing here is a file of the tree that is measured; it runs in the same process as that
// code, like a test runner: what it writes is evidence, not proof.
package nanolize

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"strconv"
	"strings"
	"syscall"
	"time"
	"unicode/utf8"
)

const (
	benchPrefix    = "bench_"
	scenarioPrefix = "scenario_"
	minCalls       = 5      // timed calls of a function in one run, at least: a median needs them
	long           = 0.5    // seconds: a call that takes longer is a long one
	longCalls      = 3      // timed calls of a long call in one run, at least
	tries          = 3      // calls from which the number of calls is fixed; one for a long call
	maxCalls       = 1000   // and at most, however short one call is
	maxText        = 16 * 1024 // characters kept of one text; the rest is recorded by its length and digest
	maxName        = 180    // characters of a name: a reader takes a report's names up to 200 with their prefix
	maxRead        = 64 << 20 // bytes read back of what one scenario wrote to one stream
	armed          = "NANOLIZE_ARMED" // set while a case runs: a knocked-out function panics when it is entered then
	returnedTo     = "NANOLIZE_RETURNED_FD" // the descriptor a scenario's process writes how its call ended to
)

type benchCase struct {
	name string
	run  func()
}

type scenarioCase struct {
	name string
	run  func() string
}

var (
	benches   []benchCase
	scenarios []scenarioCase
	name      = regexp.MustCompile(`^[A-Za-z_][A-Za-z0-9_]*$`)
	// Where the dump of the goroutines begins in what a Go program writes when it dies of a panic:
	// it holds addresses and goroutine numbers, which two runs of the same code write differently.
	dump = regexp.MustCompile(`(?m)^(\[signal |goroutine \d+ \[)`)
	// The address in a panic's value (a pointer that was panicked with): another one in every run.
	address = regexp.MustCompile(`0x[0-9a-fA-F]{8,}`)
)

// Bench registers one workload under name; the report calls it bench_<name>. What run builds
// before its loop is timed with it: build what should not be timed in the init function.
func Bench(name string, run func()) { benches = append(benches, benchCase{name, run}) }

// Scenario registers one scenario under name; the report calls it scenario_<name>.
func Scenario(name string, run func() string) {
	scenarios = append(scenarios, scenarioCase{name, run})
}

type options struct {
	report         string
	calls          map[string]int
	only           map[string]bool
	one            string
	sampleSeconds  float64
	maxCallSeconds float64
	caseSeconds    float64
}

func parse(arguments []string) (options, error) {
	found := options{sampleSeconds: 0.2, maxCallSeconds: -1}
	for index := 0; index < len(arguments); index++ {
		option := arguments[index]
		if index+1 >= len(arguments) {
			return found, fmt.Errorf("%s needs a value", option)
		}
		index++
		value := arguments[index]
		switch option {
		case "--report":
			found.report = value
		case "--calls":
			if err := json.Unmarshal([]byte(value), &found.calls); err != nil {
				return found, fmt.Errorf("--calls is no object of numbers: %v", err)
			}
		case "--only":
			found.only = map[string]bool{}
			for _, item := range strings.Split(value, ",") {
				if item != "" {
					found.only[item] = true
				}
			}
		case "--case":
			found.one = value
		case "--sample-seconds", "--max-call-seconds", "--case-seconds":
			number, err := strconv.ParseFloat(value, 64)
			if err != nil || math.IsNaN(number) || number < 0 {
				return found, fmt.Errorf("%s is no number of seconds", option)
			}
			switch option {
			case "--sample-seconds":
				found.sampleSeconds = number
			case "--max-call-seconds":
				found.maxCallSeconds = number
			default:
				found.caseSeconds = number
			}
		default:
			return found, fmt.Errorf("unknown option %s", option)
		}
	}
	if found.report == "" && found.one == "" {
		return found, fmt.Errorf("--report <path> is required")
	}
	return found, nil
}

// Main runs the program of one kind ("benchmark" or "scenario") and ends the process.
func Main(kind string) {
	noCoreFiles() // before anything of the tree runs; a case's process takes the limit over
	found, err := parse(os.Args[1:])
	if err != nil {
		fmt.Fprintln(os.Stderr, "nanolize:", err)
		os.Exit(1)
	}
	switch kind {
	case "benchmark":
		if found.one != "" || found.report == "" {
			// The workloads of a benchmark share the program's process: there is no case to run alone.
			fmt.Fprintln(os.Stderr, "nanolize: a benchmark program takes --report and --only, not --case")
			os.Exit(1)
		}
		os.Exit(benchmark(found))
	case "scenario":
		if found.one != "" {
			scenarioChild(found.one)
		}
		os.Exit(scenario(found))
	}
	fmt.Fprintln(os.Stderr, "nanolize: unknown kind", kind)
	os.Exit(1)
}

func write(report string, value map[string]any) {
	data, err := json.Marshal(value)
	if err != nil {
		fmt.Fprintln(os.Stderr, "nanolize:", err)
		os.Exit(1)
	}
	temporary := report + ".tmp"
	if err := os.WriteFile(temporary, data, 0o644); err != nil {
		fmt.Fprintln(os.Stderr, "nanolize:", err)
		os.Exit(1)
	}
	if err := os.Rename(temporary, report); err != nil {
		fmt.Fprintln(os.Stderr, "nanolize:", err)
		os.Exit(1)
	}
}

// unusable says why the registered names cannot be reported: a name that is no identifier, or
// one that two files registered. The report then says that nothing was loaded.
func unusable(names []string) string {
	seen := map[string]bool{}
	for _, item := range names {
		if !name.MatchString(item) || len(item) > maxName {
			return fmt.Sprintf("the name %q is no identifier of at most %d characters", item, maxName)
		}
		if seen[item] {
			return fmt.Sprintf("the name %q is registered twice", item)
		}
		seen[item] = true
	}
	return ""
}

func refused(report, why string) int {
	fmt.Fprintln(os.Stderr, "nanolize:", why)
	write(report, map[string]any{"schema_version": 1, "loaded": false, "cases": []any{},
		"error": map[string]any{"type": "NameError", "importing": false}})
	return 1
}

// ---- benchmark ------------------------------------------------------------------------------

// once is one call of run: the seconds that passed and the processor seconds the process used.
func once(run func()) (float64, float64) {
	used, started := processorSeconds(), time.Now()
	run()
	passed := time.Since(started).Seconds()
	return passed, processorSeconds() - used
}

func timed(run func(), given int, found options) map[string]any {
	first, _ := once(run)
	if found.maxCallSeconds >= 0 && first > found.maxCallSeconds {
		// A first call pays for what only a first call pays for: the limit is held against a second.
		if again, _ := once(run); again > found.maxCallSeconds {
			return map[string]any{"too_slow": again}
		}
	}
	calls := given
	if calls <= 0 {
		count := tries
		if first >= long {
			count = 1
		}
		single := math.Inf(1)
		for index := 0; index < count; index++ {
			if passed, _ := once(run); passed < single {
				single = passed
			}
		}
		wanted := int(math.Min(float64(maxCalls), math.Ceil(found.sampleSeconds/math.Max(single, 1e-9))))
		least := minCalls
		if single >= long {
			least = longCalls
		}
		calls = wanted
		if calls < least {
			calls = least
		}
	}
	if calls > maxCalls {
		calls = maxCalls
	}
	runtime.GC()
	seconds, processor := make([]float64, 0, calls), make([]float64, 0, calls)
	for index := 0; index < calls; index++ {
		passed, used := once(run)
		seconds, processor = append(seconds, passed), append(processor, math.Max(used, 0))
	}
	return map[string]any{"calls": calls, "seconds": seconds, "processor_seconds": processor, "first_seconds": first}
}

func benchmark(found options) int {
	names := make([]string, len(benches))
	for index, item := range benches {
		names[index] = item.name
	}
	if why := unusable(names); why != "" {
		return refused(found.report, why)
	}
	cases := []any{}
	written := map[string]any{"schema_version": 1, "loaded": true, "cases": cases}
	write(found.report, written)
	failed := false
	for _, item := range benches {
		reported := benchPrefix + item.name
		if found.only != nil && !found.only[reported] {
			continue
		}
		record := map[string]any{"name": reported}
		func() {
			restore := quiet()
			defer func() {
				restore()
				if raised := recover(); raised != nil {
					// A workload that panics did not run: recorded with nothing but that, said on standard error.
					fmt.Fprintf(os.Stderr, "nanolize: %s panicked: %v\n", reported, raised)
					record = map[string]any{"name": reported, "error": map[string]any{"type": "panic", "importing": false}}
					failed = true
				}
			}()
			for key, value := range timed(item.run, found.calls[reported], found) {
				record[key] = value
			}
		}()
		cases = append(cases, record)
		written["cases"] = cases
		write(found.report, written) // after every function: a run that is stopped leaves what it reached
	}
	written["complete"] = true
	write(found.report, written)
	if failed {
		return 1
	}
	return 0
}

// ---- scenario -------------------------------------------------------------------------------

// scenarioChild runs one scenario in this process and ends it. How the call ended goes to the
// descriptor the parent gave (a pipe): "R" and the text the function returned, or "P" and the
// message of a panic of the goroutine that runs the scenario (the process then ends with status
// 3). A process that ends without either did not finish its call, whatever its status. What the
// scenario printed goes where the parent reads it. The knockout is armed for the call alone, so
// initialisation ran without it.
func scenarioChild(wanted string) {
	var answer *os.File
	if number, err := strconv.Atoi(os.Getenv(returnedTo)); err == nil && number > 2 {
		answer = os.NewFile(uintptr(number), "nanolize-returned")
	}
	os.Unsetenv(returnedTo)
	say := func(kind, value string) {
		if answer != nil {
			answer.WriteString(kind + value)
			answer.Close()
		}
	}
	for _, item := range scenarios {
		if scenarioPrefix+item.name != wanted {
			continue
		}
		defer func() {
			if raised := recover(); raised != nil {
				os.Stdout.Sync()
				say("P", fmt.Sprint(raised))
				os.Exit(3)
			}
		}()
		os.Setenv(armed, "1")
		returned := item.run()
		os.Unsetenv(armed)
		say("R", returned)
		os.Exit(0)
	}
	fmt.Fprintln(os.Stderr, "nanolize: no scenario", wanted)
	os.Exit(1)
}

// text is what a stream held, as it is recorded: a byte that is no UTF-8 is written out (\xNN), so
// that two outputs that differ in such a byte are two texts.
func text(data []byte) string {
	if utf8.Valid(data) {
		return string(data)
	}
	var out strings.Builder
	for len(data) > 0 {
		char, size := utf8.DecodeRune(data)
		if char == utf8.RuneError && size == 1 {
			fmt.Fprintf(&out, "\\x%02x", data[0])
		} else {
			out.Write(data[:size])
		}
		data = data[size:]
	}
	return out.String()
}

// bounded is value, or its first maxText characters with the length and digest of the whole.
func bounded(value string) any {
	if utf8.RuneCountInString(value) <= maxText {
		return value
	}
	runes := []rune(value)
	digest := sha256.Sum256([]byte(value))
	return map[string]any{"start": string(runes[:maxText]), "length": len(runes), "sha256": hex.EncodeToString(digest[:])}
}

func scenario(found options) int {
	names := make([]string, len(scenarios))
	for index, item := range scenarios {
		names[index] = item.name
	}
	if why := unusable(names); why != "" {
		return refused(found.report, why)
	}
	// The tree is the directory the program runs in; its path, as given and as resolved, is no
	// part of what a scenario shows (longest first, so that the one inside the other goes first).
	places := []string{}
	if root, err := os.Getwd(); err == nil {
		places = append(places, root)
		if real, err := filepath.EvalSymlinks(root); err == nil && real != root {
			places = append(places, real)
		}
	}
	if len(places) == 2 && len(places[1]) > len(places[0]) {
		places[0], places[1] = places[1], places[0]
	}
	clean := func(value string) any {
		for _, place := range places {
			value = strings.ReplaceAll(value, place, "<root>")
		}
		return bounded(value)
	}
	program, err := os.Executable()
	if err != nil {
		program = os.Args[0]
	}
	cases := []any{}
	written := map[string]any{"schema_version": 1, "loaded": true, "cases": cases}
	write(found.report, written)
	for _, item := range scenarios {
		reported := scenarioPrefix + item.name
		if found.only != nil && !found.only[reported] {
			continue
		}
		ended := inGroup(program, reported, found.caseSeconds)
		answer, failure := ended.answer, ended.failure
		observed := map[string]any{"warnings": []any{}}
		printed := ended.stderr
		if failure == nil && !ended.late && len(answer) > 0 && answer[0] == 'R' {
			observed["returned"] = clean(text(answer[1:]))
		} else {
			// It did not return: a panic says what it said, anything else how the process ended (a call
			// that ends the process with success did not finish either; a knocked-out function ends it
			// with a status of its own).
			kind, message := "exit", "status 0"
			if failure != nil {
				message = failure.Error()
			}
			if exit, ok := failure.(*exec.ExitError); ok {
				status := exit.Sys().(syscall.WaitStatus)
				if status.Signaled() {
					kind, message = "signal", "signal "+strconv.Itoa(int(status.Signal()))
				} else {
					message = "status " + strconv.Itoa(status.ExitStatus())
				}
			}
			if len(answer) > 0 && answer[0] == 'P' {
				kind, message = "panic", address.ReplaceAllString(text(answer[1:]), "0x...")
			}
			if ended.late {
				kind, message = "timeout", fmt.Sprintf("took longer than %g seconds", found.caseSeconds)
			}
			// What Go writes after the message of a panic it dies of is no part of what the case showed.
			if at := dump.FindIndex(printed); at != nil {
				printed = append([]byte(strings.TrimRight(string(printed[:at[0]]), "\n")), '\n')
			}
			observed["raised"] = map[string]any{"type": kind, "message": clean(message)}
		}
		observed["stdout"], observed["stderr"] = clean(text(ended.stdout)), clean(text(printed))
		cases = append(cases, map[string]any{"name": reported, "observed": observed, "importing": false})
		written["cases"] = cases
		write(found.report, written) // after every case: a run that is stopped leaves what it reached
	}
	written["complete"] = true
	write(found.report, written)
	return 0
}
