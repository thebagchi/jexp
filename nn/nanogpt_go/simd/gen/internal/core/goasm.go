package core

import (
	"context"
	"encoding/hex"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
)

// AssembleFile assembles a Go file whose functions are P0, P1, ...; functions that the
// assembler rejects are removed and get no code.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func AssembleFile(ctx context.Context, sfile, include string, n int) ([][]byte, error) {
	root, err := RunOutput(ctx, GoCommand, "env", "GOROOT")
	if err != nil {
		return nil, err
	}

	args := []string{
		"-p",
		"main",
		"-I",
		filepath.Join(strings.TrimSpace(root), "pkg/include"),
		"-I",
		include,
		"-o",
		strings.TrimSuffix(sfile, ".s") + ".o",
		sfile,
	}

	for range MaxRetries {
		stderr, err := RunTool(
			ctx,
			GoCommand,
			append([]string{GoTool, GoAsm, "-e"}, args...)...,
		)
		if err == nil {
			return GoCode(ctx, n, args...)
		}

		if err := RemoveRejected(sfile, stderr); err != nil {
			return nil, err
		}
	}

	return make([][]byte, n), nil
}

// RemoveRejected removes the body of each function that an error names.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func RemoveRejected(sfile, stderr string) error {
	text, err := ReadFile(sfile)
	if err != nil {
		return err
	}

	var (
		lines = strings.Split(string(text), "\n")
		sym   = regexp.MustCompile(`main\.P(\d+)\b`)
		line  = regexp.MustCompile(`calls\.s:(\d+)(?:\)|: )`)
	)

	for l := range strings.SplitSeq(stderr, "\n") {
		if m := line.FindStringSubmatch(l); m != nil {
			n, _ := strconv.Atoi(m[1])
			if n-1 < len(lines) && strings.HasPrefix(lines[n-1], "\t") {
				lines[n-1] = "\t// rejected"
			}
		} else if m := sym.FindStringSubmatch(l); m != nil {
			head := "TEXT ·P" + m[1] + "(SB)"
			for i, t := range lines {
				if strings.HasPrefix(t, head) && i+1 < len(lines) {
					lines[i+1] = "\t// rejected"
				}
			}
		}
	}

	return WriteFile(sfile, []byte(strings.Join(lines, "\n")))
}

// GoCode gives the machine code of each function P0, P1, ... that the Go assembler
// gives for the arguments: it reads the hex dump of the -S listing, since the
// disassembler of Go fails on some codes that BYTE lines write.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func GoCode(ctx context.Context, n int, args ...string) ([][]byte, error) {
	dump, err := RunOutput(ctx, GoCommand, append([]string{GoTool, GoAsm, "-S"}, args...)...)
	if err != nil {
		return nil, err
	}

	var (
		out  = make([][]byte, n)
		at   = -1
		head = regexp.MustCompile(`^main\.P(\d+) STEXT`)
		re   = regexp.MustCompile(`^\t0x[0-9a-f]{4} ((?:[0-9a-f]{2} )+)`)
	)

	for line := range strings.SplitSeq(dump, "\n") {
		if m := head.FindStringSubmatch(line); m != nil {
			at, _ = strconv.Atoi(m[1])

			continue
		}

		m := re.FindStringSubmatch(line)
		if m == nil || at < 0 || at >= n {
			continue
		}

		code, err := hex.DecodeString(strings.ReplaceAll(m[1], " ", ""))
		if err == nil {
			out[at] = append(out[at], code...)
		}
	}

	return out, nil
}
