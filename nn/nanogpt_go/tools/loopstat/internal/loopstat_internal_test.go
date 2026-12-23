package internal

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// SpinText is the function Spin of package gpt/internal in go tool pprof -disasm output
// of a profile on a Jetson Orin Nano (arm64), and CheckText a small function with a loop
// and a bounds check.
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
const (
	SpinText = `Total: 2m0.43s
ROUTINE ======================== github.com/thebagchi/jexp/nn/nanogpt_go/gpt/internal.Spin
     5.71s     22.42s (flat, cum) 18.62% of Total
         .          .     15169c: ORR $1, ZR, R3
         .          .     1516a0: JMP 2(PC)                               ;team.go:241
     330ms      330ms     1516a4: ADD $1, R3, R3                          ;x.Spin team.go:241
     370ms      370ms     1516a8: MOVD R3, 40(RSP)
     270ms      290ms     1516ac: MOVD 88(RSP), R26                       ;x.Spin team.go:242
     300ms      300ms     1516b0: MOVD (R26), R0
     610ms     12.97s     1516b4: CALL (R0)
     360ms      370ms     1516b8: TBNZ $0, R0, 18(PC)
     2.35s      2.35s     1516bc: MOVD 40(RSP), R3                        ;x.Spin team.go:246
     730ms      730ms     1516c0: TST $63, R3
         .          .     1516c4: BNE -8(PC)                              ;team.go:246
      10ms       10ms     1516c8: MOVD 48(RSP), R0                        ;x.Spin team.go:246
     310ms      310ms     1516cc: MOVD 56(RSP), R1
         .          .     1516d0: MOVD 64(RSP), R2                        ;team.go:246
      10ms      4.17s     1516d4: CALL time.Since(SB)                     ;x.Spin team.go:246
      10ms       10ms     1516d8: MOVD $16960, R3
         .          .     1516dc: MOVK $(15<<16), R3                      ;team.go:246
      10ms       10ms     1516e0: CMP R3, R0                              ;x.Spin team.go:246
         .          .     1516e4: BGT 3(PC)                               ;team.go:246
      20ms       30ms     1516e8: MOVD 40(RSP), R3                        ;x.Spin team.go:241
      20ms       20ms     1516ec: JMP -18(PC)                             ;x.Spin team.go:246
         .          .     1516f0: MOVD ZR, R0                             ;team.go:247
         .          .     1516fc: RET
`
	CheckText = `Total: 1s
ROUTINE ======================== example.com/a/b.Sum
     1s     1s (flat, cum) 100% of Total
         .          .     1000: MOVD ZR, R3
     100ms      100ms     1004: CMP R1, R3                  ;sum.go:3
         .          .     1008: BGE 7(PC)
     100ms      100ms     100c: CMP R5, R3                  ;sum.go:4
         .          .     1010: BHS 6(PC)
     600ms      600ms     1014: MOVD (R0)(R3<<3), R4        ;sum.go:4
     100ms      100ms     1018: MOVD R4, 8(R6)
     100ms      100ms     101c: ADD $1, R3, R3
         .          .     1020: JMP -7(PC)
         .          .     1024: RET
         .          .     1028: CALL runtime.panicBounds(SB)
`
)

// ParseText parses text or fails the test.
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
func ParseText(t *testing.T, text string) Disasm {
	t.Helper()

	d, err := ParseDisasm(strings.NewReader(text))
	if err != nil {
		t.Fatal(err)
	}

	return d
}

// TestParseDisasm parses the pprof disasm text and checks the total, the function and
// one instruction.
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
func TestParseDisasm(t *testing.T) {
	t.Parallel()

	d := ParseText(t, SpinText)

	if d.Total != 2*time.Minute+430*time.Millisecond || len(d.Funcs) != 1 {
		t.Fatalf("total %v, %d functions", d.Total, len(d.Funcs))
	}

	var (
		f  = d.Funcs[0]
		in = f.Insts[8]
	)

	if f.Flat != 5710*time.Millisecond || len(f.Insts) != 23 {
		t.Fatalf("flat %v, %d instructions", f.Flat, len(f.Insts))
	}

	if in.Addr != 0x1516bc || in.Flat != 2350*time.Millisecond ||
		in.Text != "MOVD 40(RSP), R3" || in.Source != "team.go:246" {
		t.Fatalf("instruction 8: %+v", in)
	}
}

// TestParseTime checks the pprof time units and an error for a unit that is not a time.
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
func TestParseTime(t *testing.T) {
	t.Parallel()

	cases := map[string]time.Duration{
		".":        0,
		"10ms":     10 * time.Millisecond,
		"1.20s":    1200 * time.Millisecond,
		"2.50mins": 150 * time.Second,
		"1hrs":     time.Hour,
		"20us":     20 * time.Microsecond,
	}

	for s, want := range cases {
		if got, err := ParseTime(s); err != nil || got != want {
			t.Errorf("ParseTime(%q) = %v, %v; want %v", s, got, err, want)
		}
	}

	if _, err := ParseTime("12MB"); err == nil {
		t.Error("ParseTime(12MB): no error")
	}
}

// TestSplitInst checks the split of an instruction into its operation and arguments.
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
func TestSplitInst(t *testing.T) {
	t.Parallel()

	op, args := SplitInst("LDP -8(RSP), (R29, R30)")
	if op != "LDP" || len(args) != 2 || args[1] != "(R29, R30)" {
		t.Fatalf("%q %q", op, args)
	}

	if op, args = SplitInst("RET"); op != "RET" || args != nil {
		t.Fatalf("%q %q", op, args)
	}
}

// TestKindOf checks the kind (load, store, vector, float, branch, call, check) of
// instructions.
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
func TestKindOf(t *testing.T) {
	t.Parallel()

	var (
		p     = NewPatterns()
		cases = map[string]Kind{
			"VLD1.P 32(R5), [V0.B16, V1.B16]": KindVector | KindLoad,
			"VST1 [V28.S4], (R7)":             KindVector | KindStore,
			"LDP -8(RSP), (R29, R30)":         KindInt | KindLoad,
			"STP (R0, R1), 200(RSP)":          KindInt | KindStore,
			"MOVD (R0)(R3<<3), R4":            KindInt | KindLoad,
			"MOVD $runtime.x(SB), R0":         KindInt,
			"FMOVS F0, (R3)(R8<<2)":           KindFloat | KindStore,
			"FADDS F0, F1, F0":                KindFloat,
			"SDOT V0.B16, V4.B16, V12.S4":     KindVector,
			"BNE -51(PC)":                     KindBranch,
			"TBNZ $0, R0, 18(PC)":             KindBranch,
			"JNE 0x4a1b2c":                    KindBranch,
			"CALL runtime.panicBounds(SB)":    KindCall,
			"CALL (R0)":                       KindCall,
			"?":                               KindUnknown,
			"MOVUPS 0x10(AX)(BX*4), X0":       KindVector | KindLoad,
			"LEAQ 0x1(R12), R11":              KindInt,
			"ADD $1, R3, R3":                  KindInt,
			"VUSHR $4, V4.B16, V5.B16":        KindVector,
			"MOVD 8(RSP), R0":                 KindInt | KindLoad,
			"MOVD R3, 40(RSP)":                KindInt | KindStore,
			"VLD1.P (R2)(R6), [V0.S4, V1.S4]": KindVector | KindLoad,
			"VST1.P [V0.S4, V1.S4], 48(R0)":   KindVector | KindStore,
			"VFMLA V0.S[0], V2.S4, V8.S4":     KindVector,
			"RET":                             KindInt,
			"MOVSS X0, 0(CX)(R11*4)":          KindVector | KindStore,
			"CBNZ R3, -7(PC)":                 KindBranch,
			"MOVD 16(R28), R16":               KindInt | KindLoad,
			"FMOVQ (R5), F0":                  KindFloat | KindLoad,
			"VLD1R.P 4(R14), [V2.S4]":         KindVector | KindLoad,
			"JMP github.com/a/b.Spin(SB)":     KindCall,
			"MOVD.W R30, -80(RSP)":            KindInt | KindStore,
			"MOVK $(15<<16), R3":              KindInt,
			"VDUP R15, V30.B16":               KindVector,
			"SCVTF V12.S4, V12.S4":            KindVector,
			"VEOR V24.B16, V25.B16, V26.B16":  KindVector,
			"FMUL V2.S4, V20.S4, V20.S4":      KindVector,
			"VFADDP V25.S4, V24.S4, V28.S4":   KindVector,
			"CMP R5, R3":                      KindInt,
			"TST $63, R3":                     KindInt,
			"ORR $1, ZR, R3":                  KindInt,
			"MOVD.P 80(RSP), R30":             KindInt | KindLoad,
			"SUBS $1, R6, R6":                 KindInt,
			"LSR $5, R6, R6":                  KindInt,
			"MADD R5, R4, R3, R3":             KindInt,
			"FMOVS ZR, F1":                    KindFloat,
			"CBZW R3, 4(PC)":                  KindBranch,
			"ADCB CL, 0x20(BX)":               KindInt | KindStore,
			"NOPL":                            KindInt,
			"MOVL $0x2dc2c4c0, AX":            KindInt,
			"VFMLA V20.S4, V12.S4, V24.S4":    KindVector,
			"VLD1.P 16(R1), [V4.B16]":         KindVector | KindLoad,
			"CMPQ R10, R11":                   KindInt,
			"MOVD R0, 8(RSP)":                 KindInt | KindStore,
			"ADD R3<<2, R7, R3":               KindInt,
			"SUB $8, RSP, R29":                KindInt,
			"BLS 38(PC)":                      KindBranch,
			"JA 0x5553ff":                     KindBranch,
			"MOVB (R9), R27":                  KindInt | KindLoad,
			"FMOVS (R11)(R10<<2), F1":         KindFloat | KindLoad,
			"MOVD R4, 152(RSP)":               KindInt | KindStore,
			"VAND V30.B16, V4.B16, V4.B16":    KindVector,
			"VSUB V31.B16, V4.B16, V4.B16":    KindVector,
			"MOVD ZR, R8":                     KindInt,
			"FMOVQ F0, 104(RSP)":              KindFloat | KindStore,
			"STP (R2, R3), 216(RSP)":          KindInt | KindStore,
			"LDP 368(RSP), (R11, R12)":        KindInt | KindLoad,
			"CBNZ R12, 3(PC)":                 KindBranch,
			"MOVD (R26), R0":                  KindInt | KindLoad,
			"VLD1.P (R5)(R8), [V2.S4, V3.S4]": KindVector | KindLoad,
		}
	)

	for text, want := range cases {
		if got := p.KindOf(text); got != want {
			t.Errorf("KindOf(%q) = %s, want %s", text, got, want)
		}
	}
}

// TestTarget checks the target address of branches and that other instructions have none.
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
func TestTarget(t *testing.T) {
	t.Parallel()

	p := NewPatterns()

	cases := []struct {
		addr uint64
		text string
		want uint64
		ok   bool
	}{
		{0x144e8c, "BNE -51(PC)", 0x144dc0, true},
		{0x1516b8, "TBNZ $0, R0, 18(PC)", 0x151700, true},
		{0x555410, "JA 0x5553ff", 0x5553ff, true},
		{0x1000, "CALL runtime.panicBounds(SB)", 0, false},
		{0x1000, "ADD $1, R3, R3", 0, false},
		{0x1000, "RET", 0, false},
	}

	for _, c := range cases {
		if got, ok := p.Target(c.addr, c.text); got != c.want || ok != c.ok {
			t.Errorf("Target(%x, %q) = %x, %v; want %x, %v", c.addr, c.text, got, ok,
				c.want, c.ok)
		}
	}
}

// TestFindLoops checks the outer and the inner loop of a function with their depth.
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
func TestFindLoops(t *testing.T) {
	t.Parallel()

	var (
		p     = NewPatterns()
		f     = ParseText(t, SpinText).Funcs[0]
		loops = p.FindLoops(f)
	)

	if len(loops) != 2 {
		t.Fatalf("%d loops: %+v", len(loops), loops)
	}

	outer, inner := loops[0], loops[1]

	if f.Insts[outer.First].Addr != 0x1516a4 || f.Insts[outer.Last].Addr != 0x1516ec ||
		outer.Depth != 0 || outer.Inner {
		t.Errorf("outer loop %+v", outer)
	}

	if f.Insts[inner.Last].Addr != 0x1516c4 || inner.Depth != 1 || !inner.Inner {
		t.Errorf("inner loop %+v", inner)
	}
}

// TestCount checks the instruction counts and the time of the inner loop.
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
func TestCount(t *testing.T) {
	t.Parallel()

	var (
		p     = NewPatterns()
		f     = ParseText(t, SpinText).Funcs[0]
		inner = p.FindLoops(f)[1]
		c     = p.Count(f, inner)
	)

	want := Counts{
		Insts: 9, Loads: 3, Stores: 1, Vector: 0, Float: 0, Int: 6, Branches: 2, Calls: 1,
		Checks: 0, Unknown: 0, Words: 0,
	}
	if c != want {
		t.Errorf("counts %+v, want %+v", c, want)
	}

	if inner.Flat(f) != 5320*time.Millisecond {
		t.Errorf("flat %v", inner.Flat(f))
	}
}

// TestBoundsCheck checks that a loop with a bounds check counts the check.
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
func TestBoundsCheck(t *testing.T) {
	t.Parallel()

	var (
		p     = NewPatterns()
		f     = ParseText(t, CheckText).Funcs[0]
		loops = p.FindLoops(f)
	)

	if len(loops) != 1 {
		t.Fatalf("%d loops", len(loops))
	}

	want := Counts{
		Insts: 8, Loads: 1, Stores: 1, Vector: 0, Float: 0, Int: 5, Branches: 3, Calls: 0,
		Checks: 1, Unknown: 0, Words: 0,
	}
	if c := p.Count(f, loops[0]); c != want {
		t.Errorf("counts %+v, want %+v", c, want)
	}
}

// TestDecodeWord decodes one word of each dot-product form and compares the text with
// GNU objdump (arm64), and checks that other words stay unknown.
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
func TestDecodeWord(t *testing.T) {
	t.Parallel()

	cases := map[uint32]string{
		0x4e80948c: "SDOT V0.B16, V4.B16, V12.S4",
		0x0e9b97bf: "SDOT V27.B8, V29.B8, V31.S2",
		0x0fbbe3bf: "SDOT V27.B4[1], V29.B8, V31.S2",
		0x4fbbebbf: "SDOT V27.B4[3], V29.B16, V31.S4",
		0x6e9b97bf: "UDOT V27.B16, V29.B16, V31.S4",
		0x2fbbe3bf: "UDOT V27.B4[1], V29.B8, V31.S2",
		0x4e9b9fbf: "USDOT V27.B16, V29.B16, V31.S4",
		0x4fbbf3bf: "USDOT V27.B4[1], V29.B16, V31.S4",
		0x4f3bf3bf: "SUDOT V27.B4[1], V29.B16, V31.S4",
		0x4e9ba7bf: "SMMLA V27.B16, V29.B16, V31.S4",
		0x6e9ba7bf: "UMMLA V27.B16, V29.B16, V31.S4",
		0x4e9bafbf: "USMMLA V27.B16, V29.B16, V31.S4",
	}

	for w, want := range cases {
		if got, ok := DecodeWord(w); !ok || got != want {
			t.Errorf("DecodeWord(%08x) = %q, %v; want %q", w, got, ok, want)
		}
	}

	if _, ok := DecodeWord(0xf85f83fd); ok {
		t.Error("DecodeWord(ldur): decoded")
	}
}

// TestDecodeInsts checks that the objdump words replace the text of the instructions
// that pprof cannot show, and only of those.
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
func TestDecodeInsts(t *testing.T) {
	t.Parallel()

	var (
		words = ParseObjdump([]byte("  quant_arm64.s:317\t0x144e1c\t\t4e80948c\t\t?\n" +
			"  quant_arm64.s:317\t0x144e20\t\tf85f83fd\t\t?\n"))
		insts = []Inst{
			{Addr: 0x144e1c, Flat: 0, Text: UnknownText, Source: "", Word: false},
			{Addr: 0x144e20, Flat: 0, Text: UnknownText, Source: "", Word: false},
		}
	)

	DecodeInsts(insts, words)

	if insts[0].Text != "SDOT V0.B16, V4.B16, V12.S4" || !insts[0].Word {
		t.Errorf("instruction 0: %+v", insts[0])
	}

	if insts[1].Text != UnknownText || insts[1].Word {
		t.Errorf("instruction 1: %+v", insts[1])
	}
}

// TestRun runs the tool on a disasm file and checks the output, then the error without
// input.
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
func TestRun(t *testing.T) {
	t.Parallel()

	file := filepath.Join(t.TempDir(), "disasm.txt")
	if err := os.WriteFile(file, []byte(SpinText+CheckText[len("Total: 1s\n"):]),
		0o600); err != nil {
		t.Fatal(err)
	}

	var (
		buf bytes.Buffer
		opt = DefaultOptions()
	)

	opt.Disasm, opt.Min = file, 0

	if code := Run(&buf, opt); code != ExitOK {
		t.Fatalf("exit code %d", code)
	}

	out := buf.String()

	for _, want := range []string{
		"gpt/internal.Spin  5.71s  4.7%",
		"loop 1516a4-1516ec  19 instructions",
		"loop 1516a4-1516c4  9 instructions  5.32s  93.2% of the function inner",
		"hot 1516bc  2.35s 44.2%  MOVD 40(RSP), R3  (after TBNZ $0, R0, 18(PC))",
		"b.Sum  1s  0.8%",
		"branches 3 (bounds checks 1)",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("no %q in\n%s", want, out)
		}
	}

	opt.Disasm = ""
	if code := Run(&buf, opt); code != ExitError {
		t.Errorf("no input: exit code %d", code)
	}
}
