package internal

import (
	"bytes"
	"errors"
	"slices"
	"testing"
)

// Before is a file in the old format: tabs, ';' between the instructions of a macro, a
// one-line macro with ';' and a comment, an instruction line with ';', no blank line
// before a macro, and spaces at a line end. After is its format.
//
// Revisions:
//   - 2026-12-23 23:53: initial creation
const (
	Before = "#include \"textflag.h\"\n" +
		"#define ONE(d) VMOVI $0, d.B16 // one instruction\n" +
		"#define TWO(d, a) MOVD a, d; ADD $1, d // d = a + 1\n" +
		"#define SUMS(BLOCK) \\\n" +
		"\tMOVD\ta+0(FP), R0; \\\n" +
		"\tLSR\t$(BLOCK), R6, R6; \\\n" +
		"\tF_ZERO(V24)  \n" +
		"TEXT ·F(SB), NOSPLIT, $0-8\n" +
		"\tMOVD\tR1, R2; MOVD\tR3, R4 // copy\n" +
		"\tRET\n"
	After = "#include \"textflag.h\"\n" +
		"#define ONE(d) VMOVI $0, d.B16 // one instruction\n" +
		"\n" +
		"// d = a + 1\n" +
		"#define TWO(d, a) \\\n" +
		"        MOVD a, d \\\n" +
		"        ADD $1, d\n" +
		"\n" +
		"#define SUMS(BLOCK)              \\\n" +
		"        MOVD    a+0(FP), R0      \\\n" +
		"        LSR     $(BLOCK), R6, R6 \\\n" +
		"        F_ZERO(V24)\n" +
		"TEXT ·F(SB), NOSPLIT, $0-8\n" +
		"        MOVD    R1, R2\n" +
		"        MOVD    R3, R4 // copy\n" +
		"        RET\n"
)

// TestFormat formats Before, checks the text against After, and checks that a second
// format changes nothing.
//
// Revisions:
//   - 2026-12-23 23:53: initial creation
func TestFormat(t *testing.T) {
	t.Parallel()

	got, err := Format([]byte(Before), DefaultTab)
	if err != nil {
		t.Fatal(err)
	}

	if string(got) != After {
		t.Fatalf("got\n%s\nwant\n%s", got, After)
	}

	again, err := Format(got, DefaultTab)
	if err != nil || !bytes.Equal(again, got) {
		t.Fatalf("second format: %v\n%s", err, again)
	}
}

// TestFormatErrors checks the error of a ';' in a line with /* */ or a string.
//
// Revisions:
//   - 2026-12-23 23:53: initial creation
func TestFormatErrors(t *testing.T) {
	t.Parallel()

	for _, src := range []string{
		"\tMOVD R1, R2; /* copy */ MOVD R3, R4\n",
		"#define A \\\n\tMOVD R1, R2; /* copy */ \\\n\tRET\n",
		"DATA s<>+0(SB)/4, $\"a;b\"\n",
	} {
		if _, err := Format([]byte(src), DefaultTab); !errors.Is(err, ErrSeparator) {
			t.Errorf("Format(%q): %v, want ErrSeparator", src, err)
		}
	}
}

// TestIsAsm checks the extensions of the assembly files and of their headers.
//
// Revisions:
//   - 2026-12-23 23:53: initial creation
func TestIsAsm(t *testing.T) {
	t.Parallel()

	cases := map[string]bool{
		"quant_arm64.s":   true,
		"dir/lanes.h":     true,
		"quant.go":        false,
		"README.md":       false,
		"simd/arch/arm.s": true,
	}

	for path, want := range cases {
		if got := IsAsm(path); got != want {
			t.Errorf("IsAsm(%q) = %v, want %v", path, got, want)
		}
	}
}

// TestExpandTabs checks the spaces of the tabs at the start, in the middle and after
// characters of the width of a tab.
//
// Revisions:
//   - 2026-12-23 23:53: initial creation
func TestExpandTabs(t *testing.T) {
	t.Parallel()

	cases := map[string]string{
		"":                 "",
		"\tRET":            "        RET",
		"\tMOVD\tR1, R2":   "        MOVD    R1, R2",
		"\tFMOVS.P\t4(R3)": "        FMOVS.P 4(R3)",
		"12345678\tX":      "12345678        X",
		"a\tb\t":           "a       b       ",
	}

	for line, want := range cases {
		if got := ExpandTabs(line, DefaultTab); got != want {
			t.Errorf("ExpandTabs(%q) = %q, want %q", line, got, want)
		}
	}

	if got := ExpandTabs("\tMOVD\tR1", 4); got != "    MOVD    R1" {
		t.Errorf("tab 4: %q", got)
	}
}

// TestSplitLine checks the lines of a line with and without ';', with a comment, and of a
// line that is only ';'.
//
// Revisions:
//   - 2026-12-23 23:53: initial creation
func TestSplitLine(t *testing.T) {
	t.Parallel()

	cases := []struct {
		line, sep string
		want      []string
	}{
		{"    RET", "", []string{"    RET"}},
		{"    A; B", "", []string{"    A", "    B"}},
		{"    A; B;", " \\", []string{"    A \\", "    B"}},
		{"  A;B // c; d", "", []string{"  A", "  B // c; d"}},
		{"    ;", "", []string{""}},
	}

	for _, c := range cases {
		got, err := SplitLine(c.line, c.sep)
		if err != nil || !slices.Equal(got, c.want) {
			t.Errorf("SplitLine(%q, %q) = %q, %v; want %q", c.line, c.sep, got, err,
				c.want)
		}
	}
}

// TestSplitDefine checks the lines of one-line macros with and without ';' and a comment.
//
// Revisions:
//   - 2026-12-23 23:53: initial creation
func TestSplitDefine(t *testing.T) {
	t.Parallel()

	cases := []struct {
		line string
		want []string
	}{
		{"#define N 8", []string{"#define N 8"}},
		{"#define F(d) A d // x; y", []string{"#define F(d) A d // x; y"}},
		{"#define G A; B", []string{"#define G \\", "        A \\", "        B"}},
		{"#define H(a, b) A a; B b // h", []string{
			"// h", "#define H(a, b) \\", "        A a \\", "        B b",
		}},
	}

	for _, c := range cases {
		got, err := SplitDefine(c.line)
		if err != nil || !slices.Equal(got, c.want) {
			t.Errorf("SplitDefine(%q) = %q, %v; want %q", c.line, got, err, c.want)
		}
	}
}

// TestSpaceMacros checks the blank line before a macro after code, and none after a blank
// line or between the comment lines above a macro.
//
// Revisions:
//   - 2026-12-23 23:53: initial creation
func TestSpaceMacros(t *testing.T) {
	t.Parallel()

	var (
		lines = []string{
			"RET", "#define A \\", "  B",
			"", "// group", "// c", "#define D \\", "  E",
		}
		want = []string{
			"RET", "", "#define A \\", "  B",
			"", "// group", "// c", "#define D \\", "  E",
		}
	)

	if got := SpaceMacros(lines); !slices.Equal(got, want) {
		t.Errorf("got %q, want %q", got, want)
	}
}

// TestAlignMacros checks the column of the '\' of each macro, after the longest line, also
// when the last line is the longest.
//
// Revisions:
//   - 2026-12-23 23:53: initial creation
func TestAlignMacros(t *testing.T) {
	t.Parallel()

	var (
		lines = []string{
			"#define A \\", "  MOVD R1, R2   \\", "  B", "#define C \\", "  X", "x",
		}
		want = []string{
			"#define A     \\", "  MOVD R1, R2 \\", "  B", "#define C \\", "  X", "x",
		}
	)

	if got := AlignMacros(lines); !slices.Equal(got, want) {
		t.Errorf("got %q, want %q", got, want)
	}

	long := []string{"#define L \\", "  A \\", "  LONGEST LINE"}
	if got := AlignMacros(long); got[1] != "  A            \\" {
		t.Errorf("last line longest: %q", got)
	}
}
