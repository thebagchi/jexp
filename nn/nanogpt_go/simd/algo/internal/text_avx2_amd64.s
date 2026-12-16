//go:build amd64 && !purego

// The AVX2 text kernels of text_amd64.go: 32 bytes or 8 int32 values a step. The byte
// classes are in text.h.

#include "textflag.h"
#include "lanes_avx2_amd64.h"

// The constants of text.h.
#define K_CASE Y6
#define K_A Y7
#define K_25 Y8
#define K_0 Y9
#define K_9 Y10
#define K_4 Y11

#include "text.h"

// The text, the blank mask, the result and a scratch register.
#define TEXT_IN Y0
#define BLANK Y1
#define CLASS Y2
#define T Y3

// SPLAT copies the byte value v to all lanes of d.
#define SPLAT(v, d)                                                                   \
	MOVL $(v), AX                                                                    \
	VMOVD AX, X0                                                                     \
	AVX2_MM256_BROADCASTB_EPI8(d, X0)

// ADD_MASK adds the mask of a, at bit position shift, to the 64-bit mask r.
#define ADD_MASK(r, a, shift)                                                         \
	B_MASK(AX, a)                                                                    \
	SHLQ $(shift), AX                                                                \
	ORQ  AX, r

// CLASS_STEP does 32 bytes: the letters go to R8, the digits to R9, the white space to
// R10, the spaces to R11 and the bytes from 128 on to R12.
#define CLASS_STEP(shift)                                                             \
	VMOVUPS shift(SI), TEXT_IN                                                         \
	CLASS_LETTER(CLASS, TEXT_IN, T)                                                  \
	ADD_MASK(R8, CLASS, shift)                                                       \
	CLASS_NUMBER(CLASS, TEXT_IN, T)                                                  \
	ADD_MASK(R9, CLASS, shift)                                                       \
	CLASS_BLANK(BLANK, TEXT_IN)                                                      \
	ADD_MASK(R11, BLANK, shift)                                                      \
	CLASS_SPACE(CLASS, TEXT_IN, BLANK, T)                                            \
	ADD_MASK(R10, CLASS, shift)                                                      \
	ADD_MASK(R12, TEXT_IN, shift)

// ClassifyAVX2Asm: the masks of 64 bytes of text for each value of masks.
TEXT ·ClassifyAVX2Asm(SB), NOSPLIT, $0-40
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
	CLASS_STEP(32)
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
	VZEROUPPER
	RET

// MinIndexAVX2Asm: the position of the lowest value of x; len(x) is a multiple of 8 and
// not 0. The first loop finds the value, the second loop its first position.
TEXT ·MinIndexAVX2Asm(SB), NOSPLIT, $0-32
	MOVQ	x_base+0(FP), SI
	MOVQ	x_len+8(FP), CX
	VMOVUPS	(SI), Y0
	MOVQ	$8, DX

min:
	CMPQ	DX, CX
	JGE	reduce
	VMOVUPS	(SI)(DX*4), Y1
	I_MIN(Y2, Y0, Y1)
	VMOVUPS	Y2, Y0
	ADDQ	$8, DX
	JMP	min

reduce:
	VPERM2I128 $1, Y0, Y0, Y1
	I_MIN(Y0, Y0, Y1)
	VPSHUFD	$0x4e, Y0, Y1
	I_MIN(Y0, Y0, Y1)
	VPSHUFD	$0xb1, Y0, Y1
	I_MIN(Y0, Y0, Y1)
	XORL	DX, DX

find:
	VMOVUPS	(SI)(DX*4), Y1
	I_EQ(Y2, Y1, Y0)
	B_MASK(AX, Y2)
	ADDQ	$8, DX
	TESTL	AX, AX
	JZ	find

	BSFL	AX, AX
	SHRL	$2, AX
	LEAQ	-8(DX)(AX*1), AX
	MOVQ	AX, ret+24(FP)
	VZEROUPPER
	RET
