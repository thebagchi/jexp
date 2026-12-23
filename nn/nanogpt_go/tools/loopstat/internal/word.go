package internal

import (
	"fmt"
	"strings"
)

// The forms of the operands of an arm64 dot product or matrix instruction: three vector
// registers, the last one with a lane (by element), or the 128-bit matrix form.
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
const (
	FormVector Form = iota
	FormElement
	FormMatrix
)

// The fields of an arm64 instruction word: Rd bits 0-4, Rn 5-9, Rm 16-20, Q bit 30 (128
// bits), L bit 21 and H bit 11 (the lane of the by-element form).
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
const (
	RegMask  = 31
	RnShift  = 5
	RmShift  = 16
	QBit     = 1 << 30
	LShift   = 21
	HShift   = 11
	BitMask  = 1
	WordBits = 32
)

// The masks and the values of the words that DecodeWord knows (Arm A64 encodings): the
// vector form of the dot products, the by-element form (with L, M and H of the lane), and
// the matrix products.
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
const (
	MaskVector  = 0xbfe0fc00
	MaskElement = 0xbfc0f400
	MaskMatrix  = 0xffe0fc00
	SDOTVector  = 0x0e809400
	UDOTVector  = 0x2e809400
	USDOTVector = 0x0e809c00
	SDOTLane    = 0x0f80e000
	UDOTLane    = 0x2f80e000
	SUDOTLane   = 0x0f00f000
	USDOTLane   = 0x0f80f000
	SMMLAWord   = 0x4e80a400
	UMMLAWord   = 0x6e80a400
	USMMLAWord  = 0x4e80ac00
)

// Form is the form of the operands of a decoded instruction.
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
type Form int

// Word is an arm64 instruction that the disassembler of Go cannot decode: a word w is the
// instruction when w&Mask == Value.
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
type Word struct {
	Name  string
	Mask  uint32
	Value uint32
	Form  Form
}

// Words gives the instructions that DecodeWord knows: the int8 dot products (dotprod,
// i8mm) and the int8 matrix products (i8mm).
//
//	ws := Words()
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
func Words() []Word {
	return []Word{
		{Name: "SDOT", Mask: MaskVector, Value: SDOTVector, Form: FormVector},
		{Name: "UDOT", Mask: MaskVector, Value: UDOTVector, Form: FormVector},
		{Name: "USDOT", Mask: MaskVector, Value: USDOTVector, Form: FormVector},
		{Name: "SDOT", Mask: MaskElement, Value: SDOTLane, Form: FormElement},
		{Name: "UDOT", Mask: MaskElement, Value: UDOTLane, Form: FormElement},
		{Name: "SUDOT", Mask: MaskElement, Value: SUDOTLane, Form: FormElement},
		{Name: "USDOT", Mask: MaskElement, Value: USDOTLane, Form: FormElement},
		{Name: "SMMLA", Mask: MaskMatrix, Value: SMMLAWord, Form: FormMatrix},
		{Name: "UMMLA", Mask: MaskMatrix, Value: UMMLAWord, Form: FormMatrix},
		{Name: "USMMLA", Mask: MaskMatrix, Value: USMMLAWord, Form: FormMatrix},
	}
}

// DecodeWord gives the text of an arm64 instruction word in the syntax of the Go
// assembler (the sources first, the destination last), and false when it does not know
// the word.
//
//	DecodeWord(0x4e80948c) // "SDOT V0.B16, V4.B16, V12.S4", true
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
func DecodeWord(w uint32) (string, bool) {
	for _, d := range Words() {
		if w&d.Mask == d.Value {
			return d.Text(w), true
		}
	}

	return "", false
}

// Text gives the text of the word w, which has the form of d.
//
//	d.Text(0x4e80948c) // "SDOT V0.B16, V4.B16, V12.S4"
//
// Revisions:
//   - 2026-12-23 00:19: initial creation
func (d Word) Text(w uint32) string {
	var (
		rd, rn, rm = w & RegMask, w >> RnShift & RegMask, w >> RmShift & RegMask
		src, dst   = "B8", "S2"
	)

	if w&QBit != 0 || d.Form == FormMatrix {
		src, dst = "B16", "S4"
	}

	m := fmt.Sprintf("V%d.%s", rm, src)

	if d.Form == FormElement {
		lane := w>>HShift&BitMask<<1 | w>>LShift&BitMask
		m = fmt.Sprintf("V%d.B4[%d]", rm, lane)
	}

	return strings.Join([]string{
		d.Name + " " + m,
		fmt.Sprintf("V%d.%s", rn, src),
		fmt.Sprintf("V%d.%s", rd, dst),
	}, ", ")
}
