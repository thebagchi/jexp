//go:build amd64 && !purego

// The SSE text kernels of text_amd64.go: 16 bytes or 4 int32 values a step. The byte
// classes are in text.h.

#include "textflag.h"
#include "lanes_sse_amd64.h"

// The constants of text.h.
#define K_CASE X6
#define K_A X7
#define K_25 X8
#define K_0 X9
#define K_9 X10
#define K_4 X11

#include "text.h"

// The text, the blank mask, the result and a scratch register.
#define TEXT_IN X0
#define BLANK X1
#define CLASS X2
#define T X3

// SPLAT copies the byte value v to all lanes of d.
#define SPLAT(v, d)                                                                   \
	MOVL $((v)*0x01010101), AX                                                       \
	MOVL AX, d                                                                       \
	SSE2_MM_SHUFFLE_EPI32(d, d, 0)

// ADD_MASK adds the mask of a, at bit position shift, to the 64-bit mask r.
#define ADD_MASK(r, a, shift)                                                         \
	B_MASK(AX, a)                                                                    \
	SHLQ $(shift), AX                                                                \
	ORQ  AX, r

// CLASS_STEP does 16 bytes: the letters go to R8, the digits to R9, the white space to
// R10, the spaces to R11 and the bytes from 128 on to R12.
#define CLASS_STEP(shift)                                                             \
	MOVUPS shift(SI), TEXT_IN                                                         \
	CLASS_LETTER(CLASS, TEXT_IN, T)                                                  \
	ADD_MASK(R8, CLASS, shift)                                                       \
	CLASS_NUMBER(CLASS, TEXT_IN, T)                                                  \
	ADD_MASK(R9, CLASS, shift)                                                       \
	CLASS_BLANK(BLANK, TEXT_IN)                                                      \
	ADD_MASK(R11, BLANK, shift)                                                      \
	CLASS_SPACE(CLASS, TEXT_IN, BLANK, T)                                            \
	ADD_MASK(R10, CLASS, shift)                                                      \
	ADD_MASK(R12, TEXT_IN, shift)

// ClassifySSEAsm: the masks of 64 bytes of text for each value of masks.
TEXT ·ClassifySSEAsm(SB), NOSPLIT, $0-40
	MOVQ	masks_base+0(FP), DI
	MOVQ	masks_len+8(FP), CX
	MOVQ	text_base+24(FP), SI
	TESTQ	CX, CX
	JZ	done
	SPLAT(CASE_BIT, K_CASE)
	SPLAT(LETTER_FIRST, K_A)
	SPLAT(LETTER_LAST, K_25)
	SPLAT(DIGIT_FIRST, K_0)
	SPLAT(DIGIT_LAST, K_9)
	SPLAT(TAB_LAST, K_4)

loop:
	XORL	R8, R8
	XORL	R9, R9
	XORL	R10, R10
	XORL	R11, R11
	XORL	R12, R12
	CLASS_STEP(0)
	CLASS_STEP(16)
	CLASS_STEP(32)
	CLASS_STEP(48)
	MOVQ	R8, (DI)
	MOVQ	R9, 8(DI)
	MOVQ	R10, 16(DI)
	MOVQ	R11, 24(DI)
	MOVQ	R12, 32(DI)
	ADDQ	$64, SI
	ADDQ	$40, DI
	DECQ	CX
	JNZ	loop

done:
	RET

// MinIndexSSEAsm: the position of the lowest value of x; len(x) is a multiple of 4 and
// not 0. The first loop finds the value, the second loop its first position.
TEXT ·MinIndexSSEAsm(SB), NOSPLIT, $0-32
	MOVQ	x_base+0(FP), SI
	MOVQ	x_len+8(FP), CX
	MOVUPS	(SI), X0
	MOVQ	$4, DX

min:
	CMPQ	DX, CX
	JGE	reduce
	MOVUPS	(SI)(DX*4), X1
	I_MIN(X2, X0, X1)
	MOVUPS	X2, X0
	ADDQ	$4, DX
	JMP	min

reduce:
	SSE2_MM_SHUFFLE_EPI32(X1, X0, 0x4e)
	I_MIN(X2, X0, X1)
	SSE2_MM_SHUFFLE_EPI32(X1, X2, 0xb1)
	I_MIN(X0, X2, X1)
	XORL	DX, DX

find:
	MOVUPS	(SI)(DX*4), X1
	I_EQ(X2, X1, X0)
	B_MASK(AX, X2)
	ADDQ	$4, DX
	TESTL	AX, AX
	JZ	find

	BSFL	AX, AX
	SHRL	$2, AX
	LEAQ	-4(DX)(AX*1), AX
	MOVQ	AX, ret+24(FP)
	RET
