package asl

import (
	"fmt"
	"regexp"
	"slices"
	"strconv"
	"strings"

	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/gen/internal/arm"
)

// ArmImmRe matches the expression of a constant that a wrapper can use: names, numbers,
// shifts and sums.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
var (
	ArmImmRe = regexp.MustCompile(`^[\w()<>*+\- ]+$`)
)

// The sizes that the decode of an instruction gives: the bits of a byte, the elements of
// a pair, and the rotations of FCADD and FCMLA by a quarter turn and three.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	ArmByteBits   = 8
	ArmPairElems  = 2
	ArmRotQuarter = 90
	ArmRotThree   = 270
)

// The fields of the decode that name the registers of a list, and the lane of the source
// of INS.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	ArmFieldRegs     = "regs"
	ArmFieldRpt      = "rpt"
	ArmFieldSelem    = "selem"
	ArmFieldSrcIndex = "src_index"
)

// ArmRounding gives the FPRounding of the conversions and the round-to-integral
// instructions that name it, by the letter after FCVT or FRINT: N to nearest even, M down,
// P up, Z to zero, A to nearest away; the others round as FPCR says (to nearest even).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ArmRounding(mn string) string {
	letter := ""

	switch {
	case strings.HasPrefix(mn, "FCVT") && len(mn) > len("FCVT"):
		letter = mn[len("FCVT") : len("FCVT")+1]
	case strings.HasPrefix(mn, "FRINT32"), strings.HasPrefix(mn, "FRINT64"):
		letter = mn[len("FRINT32"):]
	case strings.HasPrefix(mn, "FRINT") && len(mn) > len("FRINT"):
		letter = mn[len("FRINT"):]
	}

	modes := map[string]string{
		"N": "FPRounding_TIEEVEN", "M": "FPRounding_NEGINF", "P": "FPRounding_POSINF",
		"Z": "FPRounding_ZERO", "A": "FPRounding_TIEAWAY",
	}

	if m, ok := modes[letter]; ok {
		return m
	}

	return "FPRounding_TIEEVEN"
}

// Flag gives "1" for true and "0" for false: a truth value of the decode.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Flag(b bool) string { //nolint:revive // b is a truth value of the decode, not a flag
	if b {
		return "1"
	}

	return "0"
}

// SIMDOps gives the operands of the form that are SIMD registers or elements.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (w *ArmWrapper) SIMDOps() []arm.Op {
	var out []arm.Op

	for _, op := range w.f.Ops() {
		switch op.Kind() {
		case arm.Vec, arm.Scalar, arm.Elem, arm.Indexed, arm.VecList:
			out = append(out, op)
		}
	}

	return out
}

// ElemBits gives the bits of an element of an operand: of its arrangement, or of its size.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ElemBits(op arm.Op) int {
	if op.Arr() != "" {
		return arm.SizeBits(op.Arr()[len(op.Arr())-1:])
	}

	return arm.SizeBits(op.Size())
}

// OpElemBits gives the bits of an element of an operand. The Arm data gives some lanes
// the wrong size (vqdmulhs_lane_s32 as Sd, Sn, Vm.H[lane]): a lane takes the size of the
// elements of the other operands when they all have one size.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (w *ArmWrapper) OpElemBits(op arm.Op) int {
	own := ElemBits(op)
	if op.Kind() != arm.Elem && op.Kind() != arm.Indexed || len(op.Arr()) > 1 {
		return own
	}

	other := 0

	for _, o := range w.SIMDOps() {
		if o.Kind() == arm.Elem || o.Kind() == arm.Indexed {
			continue
		}

		switch e := ElemBits(o); {
		case other == 0:
			other = e
		case e != other:
			return own
		}
	}

	if other == 0 {
		return own
	}

	return other
}

// Sizes gives esize, the smallest element of the SIMD operands, the largest, the bits of
// the operand with the smallest element (0 when no such operand tells), and whether the
// elements differ.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (w *ArmWrapper) Sizes() (int, int, int, bool) {
	var (
		small, large, bits = 0, 0, 0
		fromVec            = false
	)

	for _, op := range w.SIMDOps() {
		e := w.OpElemBits(op)
		if e == 0 {
			continue
		}

		vec := op.Kind() == arm.Vec || op.Kind() == arm.VecList

		switch {
		case small == 0 || e < small:
			small, bits, fromVec = e, arm.OpBits(op), vec
		case e == small && ArmBetterBits(bits, fromVec, vec, arm.OpBits(op)):
			bits, fromVec = arm.OpBits(op), vec
		}

		large = max(large, e)
	}

	return small, large, bits, small != large
}

// ArmBetterBits tells whether an operand of opBits bits (a vector when vec) tells the
// datasize better than the bits so far (of a vector when fromVec): the bits of a vector
// are better than those of a scalar of the same element (ADDV Hd, Vn.4H adds 64 bits).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ArmBetterBits(bits int, fromVec, vec bool, opBits int) bool {
	return bits == 0 || vec && !fromVec && opBits > 0
}

// CTypeBits gives the bits of the vector of the result or of the first vector parameter:
// the datasize of an access to one lane.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (w *ArmWrapper) CTypeBits() int {
	if b := arm.RegBits(w.f.In().Ret()); b > 0 {
		return b
	}

	for _, a := range w.f.In().Args() {
		if b := arm.RegBits(a.Ctype()); b > 0 && !strings.Contains(a.Ctype(), "*") {
			return b
		}
	}

	return 0
}

// ImmExpr gives the Go expression of the constant operand of the form, or "".
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (w *ArmWrapper) ImmExpr() string {
	for _, op := range w.f.Ops() {
		if op.Kind() != arm.Imm {
			continue
		}

		e := strings.TrimPrefix(strings.TrimSpace(op.Expr()), "#")
		if ArmImmRe.MatchString(e) {
			return arm.NameRe.ReplaceAllStringFunc(e, GoName)
		}
	}

	return ""
}

// LaneExpr gives the Go expression of the lane of the first element operand, or "".
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (w *ArmWrapper) LaneExpr(skip int) string {
	for _, op := range w.f.Ops() {
		if op.Index() == "" || op.Kind() == arm.Imm {
			continue
		}

		if skip > 0 {
			skip--

			continue
		}

		if _, err := strconv.Atoi(op.Index()); err == nil {
			return op.Index()
		}

		return GoName(op.Index())
	}

	return ""
}

// ElemArgBits gives the bits of the vector parameter whose register is an element
// operand: the source of a lane.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (w *ArmWrapper) ElemArgBits() int {
	bits := arm.QBits

	// The source of the lane is the last element operand: INS Vd.S[i1], Vn.S[i2] reads Vn.
	for _, op := range w.f.Ops() {
		if op.Index() == "" || op.Kind() == arm.Imm || len(op.Members()) == 0 {
			continue
		}

		s := w.SlotOfKey(op.Members()[0])

		for _, a := range w.f.In().Args() {
			if w.SlotOfArg(a.Name()) == s && arm.RegBits(a.Ctype()) > 0 {
				bits = arm.RegBits(a.Ctype())
			}
		}
	}

	return bits
}

// Decode sets the field of the decode that the operation reads, or tells why one is not
// known.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (w *ArmWrapper) Decode() {
	esize, datasize, elements := w.DecodeSizes()

	for name := range w.fields {
		v, ok := w.Field(name, esize, datasize, elements)
		if !ok {
			w.why = "decode " + name + " of " + w.op

			return
		}

		w.dec[name] = v
	}
}

// DecodeSizes gives esize, datasize and elements of the decode.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (w *ArmWrapper) DecodeSizes() (int, int, int) {
	small, large, bits, mixed := w.Sizes()

	var (
		second   = strings.HasSuffix(w.f.Mnem(), "2") && w.Has("part")
		esize    = small
		datasize = bits
		elements = 0
	)

	if datasize == 0 {
		datasize = w.CTypeBits()
	}

	if second && mixed && datasize == arm.QBits {
		datasize = arm.DBits
	}

	esize, datasize = w.OpSizes(esize, datasize, large)

	if esize > 0 {
		elements = datasize / esize
	}

	// The pairwise adds of long elements (SADDLP) make a result of half the elements.
	if w.op == "NeonOp00079" {
		elements /= ArmPairElems
	}

	return esize, datasize, elements
}

// OpSizes gives esize and datasize for the operations whose decode does not take them
// from the smallest element: the widening and the matrix operations take the largest
// element and the bits of the result, UMOV and SMOV the bits of the general register.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (w *ArmWrapper) OpSizes(esize, datasize, large int) (int, int) {
	switch w.op {
	case "NeonOp00127", "NeonOp00109", "NeonOp00132", "NeonOp00133", "NeonOp00137":
		return large, arm.OpBits(w.f.Ops()[0])
	case ArmOpUMov, ArmOpSMov:
		if w.f.Slots()[w.f.Result()].Wide() {
			return esize, arm.DBits
		}

		return esize, arm.SBits
	}

	return esize, datasize
}

// Has tells whether the operation reads the field.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (w *ArmWrapper) Has(name string) bool {
	_, ok := w.fields[name]

	return ok
}

// RegField gives the register of the field: the registers of the instruction are d, n,
// m and a by their place in the operands, whatever the Arm data names them (CMGT Vd, Vm,
// Vn reads Vm as n), the address is n, and the first list of a load or store is t.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (w *ArmWrapper) RegField(letter string) (string, bool) {
	next := 0

	for _, op := range w.f.Ops() {
		if op.Kind() == arm.Imm || len(op.Members()) == 0 {
			continue
		}

		s := w.SlotOfKey(op.Members()[0])
		if w.RegLetter(op, &next) == letter && s >= 0 {
			return strconv.Itoa(w.reg[s]), true
		}
	}

	return "", false
}

// RegLetter gives the field of a register operand: n for the address, t for the list of a
// load or store, else the next of d, n, m and a (next counts them), or "" after a.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (w *ArmWrapper) RegLetter(op arm.Op, next *int) string {
	order := []string{"d", "n", "m", "a"}

	switch {
	case op.Kind() == arm.Mem:
		return "n"
	case w.IsLoadStore() && op.Kind() == arm.VecList:
		return "t"
	case *next < len(order):
		*next++

		return order[*next-1]
	}

	return ""
}

// IsLoadStore tells whether the instruction is a load or a store.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (w *ArmWrapper) IsLoadStore() bool {
	return strings.HasPrefix(w.f.Mnem(), "LD") || strings.HasPrefix(w.f.Mnem(), "ST")
}

// SlotOfKey gives the slot of a register key, or -1.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (w *ArmWrapper) SlotOfKey(key string) int {
	for i, s := range w.f.Slots() {
		if slices.Contains(s.Members(), key) {
			return i
		}
	}

	return -1
}

// Field gives the value of one field of the decode.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (w *ArmWrapper) Field(name string, esize, datasize, elements int) (string, bool) {
	switch name {
	case "d", "n", "a", "t":
		return w.RegField(name)
	case "m":
		if r, ok := w.RegField(name); ok {
			return r, true
		}

		if w.Has("wback") {
			return "31", true
		}

		return w.PairSource(datasize)
	case "esize":
		return strconv.Itoa(esize), esize > 0
	case "datasize":
		return strconv.Itoa(datasize), datasize > 0
	case "elements":
		return strconv.Itoa(elements), elements > 0
	}

	if v, ok := w.MnemField(name); ok {
		return v, true
	}

	return w.ShapeField(name, esize, datasize, elements)
}

// PairSource gives the register m of a scalar pairwise form, which reads its two
// elements from Vn: register 31 gets the upper element, so that the pair of the vector
// form, operand2:operand1, is the two elements.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (w *ArmWrapper) PairSource(datasize int) (string, bool) {
	n, ok := w.RegField("n")
	if !ok || !w.Has("pair") && w.op != "NeonOp00078" {
		return "", false
	}

	w.lines = append(w.lines, fmt.Sprintf("s.SetV(31, LSR(s.V(%s), %d))", n, datasize))

	return "31", true
}

// MnemField gives a field that the mnemonic sets.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (w *ArmWrapper) MnemField(name string) (string, bool) {
	mn := w.f.Mnem()

	for _, flags := range []map[string]bool{
		ArmArithFlags(mn), ArmKindFlags(mn), ArmOperandFlags(mn),
	} {
		if f, ok := flags[name]; ok {
			return Flag(f), true
		}
	}

	if name == "unsigned" {
		return Flag(w.Unsigned()), true
	}

	return w.EnumField(name)
}

// ArmArithFlags gives the truth values of the decode that tell the arithmetic of a
// mnemonic: the upper half, subtract, pairwise, minimum, accumulate, saturate, negate and
// round.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ArmArithFlags(mn string) map[string]bool {
	return map[string]bool{
		"part":       strings.HasSuffix(mn, "2"),
		"sub_op":     strings.Contains(mn, "SUB") || strings.Contains(mn, "MLS"),
		"pair":       strings.HasSuffix(mn, "P"),
		"minimum":    strings.Contains(mn, "MIN"),
		"min":        strings.Contains(mn, "MIN"),
		"accumulate": strings.Contains(mn, "ABA") || strings.HasSuffix(mn, "SRA"),
		"acc":        strings.Contains(mn, "ADALP"),
		"saturating": strings.Contains(mn, "Q"),
		"neg":        strings.Contains(mn, "NEG"),
		"round": strings.Contains(mn, "RSH") || strings.Contains(mn, "RSRA") ||
			strings.HasPrefix(mn, "RADD") || strings.HasPrefix(mn, "RSUB"),
	}
}

// ArmKindFlags gives the truth values of the decode that pick one of the kinds of an
// operation by the mnemonic: the compares, the bitwise operations, the table lookups,
// the exact roundings, the crypto and CRC32, and the loads and stores.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ArmKindFlags(mn string) map[string]bool {
	return map[string]bool{
		"cmp_eq":    mn == "CMGE" || mn == "CMHS",
		"and_test":  mn == "CMTST",
		"abs":       mn == "FABD" || strings.HasPrefix(mn, "FAC"),
		"poly":      mn == "PMUL",
		"invert":    mn == "BIC" || mn == "ORN",
		"is_tbl":    mn == "TBL",
		"exact":     strings.HasPrefix(mn, "FRINT") && strings.HasSuffix(mn, "X"),
		"decrypt":   mn == "AESD" || mn == "AESIMC",
		"signed":    mn == "SDOT",
		"sel":       mn == "BFMLALT",
		"crc32c":    strings.HasPrefix(mn, "CRC32C"),
		"part1":     mn == "SHA256H",
		"wback":     false,
		"postindex": false,
		"replicate": strings.HasSuffix(mn, "R"),
	}
}

// ArmOperandFlags gives the truth values of the decode that tell how an operation reads
// its operands: negated, or unsigned.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ArmOperandFlags(mn string) map[string]bool {
	return map[string]bool{
		"op1_neg":      mn == "FMSUB" || mn == "FNMADD",
		"opa_neg":      mn == "FNMADD" || mn == "FNMSUB",
		"dst_unsigned": mn == "SQSHLU" || mn == "UQSHL",
		"src_unsigned": mn == "UQSHL",
		"op1_unsigned": mn == "USMMLA" || mn == "USDOT" || mn == "UMMLA",
		"op2_unsigned": mn == "SUDOT" || mn == "UMMLA",
	}
}

// Unsigned tells whether the instruction reads its elements as unsigned.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (w *ArmWrapper) Unsigned() bool {
	mn := w.f.Mnem()

	return strings.HasPrefix(mn, "U") || mn == "CMHS" || mn == "CMHI" ||
		strings.HasPrefix(mn, "FCVT") && strings.HasSuffix(mn, "U")
}

// EnumField gives a field that is an enumeration or a mode that the mnemonic picks.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (w *ArmWrapper) EnumField(name string) (string, bool) {
	mn := w.f.Mnem()

	switch name {
	case "rounding":
		return w.RoundingField(), true
	case "comparison", "cmp":
		return ArmCompareField(mn)
	case "countop":
		return "CountOp_" + mn, true
	case "memop":
		return ArmMemOpField(mn), true
	case "op":
		return w.OpField()
	case "intsize":
		return mn[len("FRINT") : len("FRINT")+2], strings.HasPrefix(mn, "FRINT")
	case "size":
		sizes := map[byte]string{'B': "8", 'H': "16", 'W': "32", 'X': "64"}
		v, ok := sizes[mn[len(mn)-1]]

		return v, ok
	case "offset", "tag_checked":
		return "0", true
	}

	return "", false
}

// RoundingField gives the field rounding: whether the instruction rounds (RSHL, QRDMULH),
// or the FPRounding that the mnemonic names.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (w *ArmWrapper) RoundingField() string {
	mn := w.f.Mnem()

	if w.fields["rounding"].t == GoBool {
		return Flag(strings.Contains(mn, "RSHL") || strings.Contains(mn, "QRD"))
	}

	return ArmRounding(mn)
}

// ArmCompareField gives the CompareOp of the condition at the end of the mnemonic.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ArmCompareField(mn string) (string, bool) {
	for _, c := range []string{"EQ", "GE", "GT", "LE", "LT"} {
		if strings.HasSuffix(mn, c) {
			return "CompareOp_" + c, true
		}
	}

	return "", false
}

// ArmMemOpField gives the MemOp of a load or a store.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ArmMemOpField(mn string) string {
	if strings.HasPrefix(mn, "ST") {
		return "MemOp_STORE"
	}

	return "MemOp_LOAD"
}

// OpField gives the field op: the logical operation, the bitwise select, or the reduction.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (w *ArmWrapper) OpField() (string, bool) {
	ops := map[string]string{
		OpAnd:     "LogicalOp_AND",
		"BIC":     "LogicalOp_AND",
		"ORR":     "LogicalOp_ORR",
		"ORN":     "LogicalOp_ORR",
		EOR:       "VBitOp_VEOR",
		"BSL":     "VBitOp_VBSL",
		"BIT":     "VBitOp_VBIT",
		"BIF":     "VBitOp_VBIF",
		"ADDV":    "ReduceOp_ADD",
		"FMAXV":   "ReduceOp_FMAX",
		"FMINV":   "ReduceOp_FMIN",
		"FMAXNMV": "ReduceOp_FMAXNUM",
		"FMINNMV": "ReduceOp_FMINNUM",
	}

	v, ok := ops[w.f.Mnem()]

	return v, ok
}

// ShapeField gives a field that the shape or the constants of the form give.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (w *ArmWrapper) ShapeField(name string, esize, datasize, elements int) (string, bool) {
	switch name {
	case "shift", "fracbits", "imm6", "position":
		return w.ImmField(name, esize)
	case "rot":
		return w.Rot()
	case "index", "i", "dst_index", ArmFieldSrcIndex:
		return w.IndexField(name)
	case "idxdsize":
		return strconv.Itoa(w.ElemArgBits()), true
	case "pairs":
		return strconv.Itoa(elements / ArmPairElems), elements > 0
	case "containers", "elements_per_container":
		return w.ContainerField(name, esize, datasize)
	case ArmFieldRegs, ArmFieldRpt, ArmFieldSelem:
		return w.ListField(name)
	}

	return "", false
}

// ImmField gives a field of the constant of the form: the shift (the element of SHLL),
// the fraction bits (0 without a constant), imm6, and the bit position of a byte.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (w *ArmWrapper) ImmField(name string, esize int) (string, bool) {
	imm := w.ImmExpr()

	switch name {
	case "shift":
		if strings.HasPrefix(w.f.Mnem(), "SHLL") {
			return strconv.Itoa(esize), true
		}
	case "fracbits":
		if imm == "" {
			return "0", true
		}
	case "position":
		return "(" + imm + ")*8", imm != ""
	}

	return imm, imm != ""
}

// IndexField gives the lane of an element operand: src_index the second one, the others
// the first. DUP of a general register and the loads that fill every lane read lane 0,
// and so does the source of INS of a general register.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (w *ArmWrapper) IndexField(name string) (string, bool) {
	if name == ArmFieldSrcIndex {
		if w.ReadsVector() && w.LaneExpr(1) == "" {
			return "0", true
		}

		return w.LaneExpr(1), w.LaneExpr(1) != ""
	}

	if w.LaneExpr(0) == "" && (w.op == ArmOpDup || w.op == ArmOpSingle) {
		return "0", true
	}

	return w.LaneExpr(0), w.LaneExpr(0) != ""
}

// ContainerField gives the containers of REV64, REV32 and REV16 in the datasize, or the
// elements of one container.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (w *ArmWrapper) ContainerField(name string, esize, datasize int) (string, bool) {
	c := map[string]int{"REV64": arm.DBits, "REV32": arm.SBits, "REV16": arm.HBits}[w.f.Mnem()]
	if name == "containers" {
		return strconv.Itoa(datasize / max(c, 1)), c > 0
	}

	return strconv.Itoa(c / max(esize, 1)), c > 0
}

// Rot gives the field rot of FCADD (90 is 0, 270 is 1) and FCMLA (0, 90, 180, 270 are 0
// to 3).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (w *ArmWrapper) Rot() (string, bool) {
	deg, err := strconv.Atoi(w.ImmExpr())
	if err != nil {
		return "", false
	}

	if w.f.Mnem() == "FCADD" {
		return Flag(deg == ArmRotThree), true
	}

	return strconv.Itoa(deg / ArmRotQuarter), true
}

// ListField gives regs of TBL and TBX, and rpt and selem of the loads and stores of
// several structures: LDn reads n elements to n registers, LD1 of k registers reads k
// times.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (w *ArmWrapper) ListField(name string) (string, bool) {
	count := 0

	for _, op := range w.f.Ops() {
		if op.Kind() == arm.VecList {
			count = len(op.Members())
		}
	}

	mn := strings.TrimSuffix(w.f.Mnem(), "R")
	n, _ := strconv.Atoi(mn[len(mn)-1:])

	switch {
	case name == ArmFieldRegs:
		return strconv.Itoa(count), count > 0
	case n == 1 && name == ArmFieldRpt:
		return strconv.Itoa(count), count > 0
	case name == ArmFieldRpt:
		return "1", true
	case n == 1:
		return "1", true
	}

	return strconv.Itoa(n), n > 0
}
