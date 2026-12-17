// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The verifier's knockout of Go files: every function of the listed files ends the process when
// it is entered while a case runs (the environment variable NANOLIZE_ARMED is set, which the
// verifier's side sets once initialisation is over). It ends the process and does not panic: a
// recover of the project would take a panic for an error of its own and go on. The status is
// 86, with a line on standard error, as the knockout of every compiled language ends a case.
//
//	knock -inplace <file.go> ...           rewrites the files (of an export, never of a worktree)
//	knock -overlay <directory> <file.go> ... leaves the files as they are: the knocked copies go to
//	                                       the directory with an overlay.json for `go build -overlay`
//	knock -overlay <directory> -slow <import path> <file.go> ...
//	                                       the same places get the slowdown's statement instead: a
//	                                       deferred call into the verifier's package at that import
//	                                       path, which takes the time of the outermost call into the
//	                                       files and spends it again
//
// The source is parsed with Go's own parser only to find where each body starts; the text is
// kept as it is and one statement is put in front of each body, with one import after the
// package clause. Left as they are, and said: a file that uses cgo (its functions are not all
// Go's), a file the parser does not read, a file that is knocked already, and a function marked
// //go:nosplit (the guard calls into the runtime). Prints what it did as one JSON object.
package main

import (
	"encoding/json"
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

const guard = ` if nanolizeos.Getenv("NANOLIZE_ARMED") != "" { nanolizeos.Stderr.WriteString("nanolize: knocked out\n"); nanolizeos.Exit(86) };`

const added = "; import nanolizeos \"os\""

const slowGuard = ` defer nanolizeslow.Leave(nanolizeslow.Enter());`

const slowAdded = "; import nanolizeslow "

type done struct {
	File      string `json:"file"`
	Functions int    `json:"functions"`
	Left      int    `json:"left_functions,omitempty"`
	Reason    string `json:"reason,omitempty"` // why the whole file was left
	Target    string `json:"target,omitempty"`
}

func nosplit(function *ast.FuncDecl) bool {
	if function.Doc == nil {
		return false
	}
	for _, comment := range function.Doc.List {
		if strings.HasPrefix(comment.Text, "//go:nosplit") {
			return true
		}
	}
	return false
}

// knocked is the text of one file with the guard in every function body, how many bodies got
// one and how many were left, or why the file is left whole.
func knocked(name string, source []byte, slow string) (string, int, int, string) {
	if strings.Contains(string(source), added) || strings.Contains(string(source), slowAdded) {
		return "", 0, 0, "it is knocked already"
	}
	set := token.NewFileSet()
	file, err := parser.ParseFile(set, name, source, parser.ParseComments)
	if err != nil {
		return "", 0, 0, "the Go parser does not read it"
	}
	for _, spec := range file.Imports {
		if spec.Path.Value == `"C"` {
			return "", 0, 0, "cgo"
		}
	}
	var places []int
	left := 0
	ast.Inspect(file, func(node ast.Node) bool {
		switch found := node.(type) {
		case *ast.FuncDecl:
			if found.Body == nil {
				return true
			}
			if nosplit(found) {
				left++
				return true
			}
			places = append(places, set.Position(found.Body.Lbrace).Offset+1)
		case *ast.FuncLit:
			places = append(places, set.Position(found.Body.Lbrace).Offset+1)
		}
		return true
	})
	if len(places) == 0 {
		return string(source), 0, left, ""
	}
	sort.Sort(sort.Reverse(sort.IntSlice(places)))
	text, statement, imported := string(source), guard, added
	if slow != "" {
		statement, imported = slowGuard, slowAdded+`"`+slow+`"`
	}
	for _, at := range places {
		text = text[:at] + statement + text[at:]
	}
	clause := set.Position(file.Name.End()).Offset
	return text[:clause] + imported + text[clause:], len(places), left, ""
}

func main() {
	if len(os.Args) < 3 || (os.Args[1] != "-inplace" && os.Args[1] != "-overlay") {
		fmt.Fprintln(os.Stderr, "usage: knock -inplace <file.go> ... | knock -overlay <directory> <file.go> ...")
		os.Exit(2)
	}
	files, directory, slow := os.Args[2:], "", ""
	if os.Args[1] == "-overlay" {
		directory, files = os.Args[2], os.Args[3:]
		if len(files) > 1 && files[0] == "-slow" {
			slow, files = files[1], files[2:]
		}
		if err := os.MkdirAll(directory, 0o755); err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
	}
	replace := map[string]string{}
	var all []done
	for index, name := range files {
		record := done{File: name}
		source, err := os.ReadFile(name)
		if err != nil {
			record.Reason = "it cannot be read"
			all = append(all, record)
			continue
		}
		text, functions, left, reason := knocked(name, source, slow)
		record.Functions, record.Left, record.Reason = functions, left, reason
		if reason == "" && functions > 0 {
			target := name
			if directory != "" {
				target = filepath.Join(directory, fmt.Sprintf("%d_%s", index, filepath.Base(name)))
				absolute, err := filepath.Abs(name)
				if err != nil {
					fmt.Fprintln(os.Stderr, err)
					os.Exit(1)
				}
				replace[absolute] = target
				record.Target = target
			}
			if err := os.WriteFile(target, []byte(text), 0o644); err != nil {
				fmt.Fprintln(os.Stderr, err)
				os.Exit(1)
			}
		}
		all = append(all, record)
	}
	result := map[string]any{"files": all}
	if directory != "" {
		overlay := filepath.Join(directory, "overlay.json")
		data, _ := json.Marshal(map[string]any{"Replace": replace})
		if err := os.WriteFile(overlay, data, 0o644); err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		result["overlay"] = overlay
	}
	data, _ := json.Marshal(result)
	fmt.Println(string(data))
}
