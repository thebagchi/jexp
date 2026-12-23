package core

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// TestWriteAlgoHeaders writes arch_<goarch>.h for a kernel that calls a macro of one of
// two headers: only that header is included, and its hash changes with its text.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func TestWriteAlgoHeaders(t *testing.T) {
	t.Parallel()

	var (
		root = t.TempDir()
		out  = filepath.Join(root, "arch")
		algo = filepath.Join(root, "algo", "internal")
		arm  = filepath.Join(out, "arm", "internal")
	)

	for _, dir := range []string{algo, arm, filepath.Join(out, "intel", "internal")} {
		if err := MakeDir(dir); err != nil {
			t.Fatal(err)
		}
	}

	var (
		neon  = filepath.Join(arm, "neon.h")
		sha3  = filepath.Join(arm, "sha3.h")
		kern  = filepath.Join(algo, "k_arm64.s")
		files = map[string]string{
			neon: "#define NEON_VADDQ_F32(r, a, b) VFADD a, b, r\n",
			sha3: "#define SHA3_VEOR3Q_U8(r, a, b, c) WORD $0\n",
			kern: "\tNEON_VADDQ_F32(V0, V1, V2)\n",
		}
	)

	for name, text := range files {
		if err := WriteFile(name, []byte(text)); err != nil {
			t.Fatal(err)
		}
	}

	first := AlgoHeaderOf(t, out, algo)
	if !strings.Contains(first, `#include "../../arch/arm/internal/neon.h"`) ||
		strings.Contains(first, "sha3.h") {
		t.Fatalf("arch_arm64.h:\n%s", first)
	}

	if err := WriteFile(neon, []byte(files[neon]+"\n")); err != nil {
		t.Fatal(err)
	}

	if AlgoHeaderOf(t, out, algo) == first {
		t.Fatal("the hash did not change with the header")
	}
}

// AlgoHeaderOf runs WriteAlgoHeaders and gives arch_arm64.h.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func AlgoHeaderOf(t *testing.T, out, algo string) string {
	t.Helper()

	if err := WriteAlgoHeaders(out); err != nil {
		t.Fatal(err)
	}

	data, err := os.ReadFile(filepath.Join(algo, "arch_arm64.h"))
	if err != nil {
		t.Fatal(err)
	}

	return string(data)
}
