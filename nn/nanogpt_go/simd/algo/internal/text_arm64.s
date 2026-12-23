//go:build arm64 && !purego

// The NEON text kernels of text_arm64.go: 64 bytes or 4 int32 values a step. The byte
// classes are in text.h.

#include "textflag.h"
#include "lanes_arm64.h"

// The constants of text.h, and the bit of each byte in a mask byte (1, 2, 4, ... 128).
#define K_CASE V16
#define K_A V17
#define K_25 V18
#define K_0 V19
#define K_9 V20
#define K_4 V21
#define K_BITS V22

#include "text.h"

// SPLAT copies the byte value v to all lanes of d.
#define SPLAT(v, d)            \
        MOVD $(v), R4          \
        NEON_VDUPQ_N_U8(d, R4)

// MASK64 sets the 64-bit register r to one bit for each byte of a, b, c, d (~0 or 0). NEON
// has no MOVMSK: each byte keeps its own bit, and 3 pairwise additions join 8 bytes into
// one. It changes a, b, c and d.
#define MASK64(r, a, b, c, d)        \
        NEON_VANDQ_U8(a, a, K_BITS)  \
        NEON_VANDQ_U8(b, b, K_BITS)  \
        NEON_VANDQ_U8(c, c, K_BITS)  \
        NEON_VANDQ_U8(d, d, K_BITS)  \
        NEON_VPADDQ_U8(a, a, b)      \
        NEON_VPADDQ_U8(c, c, d)      \
        NEON_VPADDQ_U8(a, a, c)      \
        NEON_VPADDQ_U8(a, a, a)      \
        NEON_VGETQ_LANE_U64(r, a, 0)

// ClassifyNEONAsm: the masks of 64 bytes of text for each value of masks. V0..V3 are the
// text, V4..V7 a class, V8..V11 the spaces, V12 is a scratch register.
TEXT ·ClassifyNEONAsm(SB), NOSPLIT, $0-40
        MOVD    masks_base+0(FP), R0
        MOVD    masks_len+8(FP), R1
        MOVD    text_base+24(FP), R2
        CBZ     R1, done
        SPLAT(CASE_BIT, K_CASE)
        SPLAT(LETTER_FIRST, K_A)
        SPLAT(LETTER_LAST, K_25)
        SPLAT(DIGIT_FIRST, K_0)
        SPLAT(DIGIT_LAST, K_9)
        SPLAT(TAB_LAST, K_4)
        MOVD    $0x8040201008040201, R4
        NEON_VDUPQ_N_U64(K_BITS, R4)

loop:
        VLD1.P  64(R2), [V0.B16, V1.B16, V2.B16, V3.B16]
        CLASS_LETTER(V4, V0, V12)
        CLASS_LETTER(V5, V1, V12)
        CLASS_LETTER(V6, V2, V12)
        CLASS_LETTER(V7, V3, V12)
        MASK64(R5, V4, V5, V6, V7)
        CLASS_NUMBER(V4, V0, V12)
        CLASS_NUMBER(V5, V1, V12)
        CLASS_NUMBER(V6, V2, V12)
        CLASS_NUMBER(V7, V3, V12)
        MASK64(R6, V4, V5, V6, V7)
        CLASS_BLANK(V8, V0)
        CLASS_BLANK(V9, V1)
        CLASS_BLANK(V10, V2)
        CLASS_BLANK(V11, V3)
        CLASS_SPACE(V4, V0, V8, V12)
        CLASS_SPACE(V5, V1, V9, V12)
        CLASS_SPACE(V6, V2, V10, V12)
        CLASS_SPACE(V7, V3, V11, V12)
        MASK64(R7, V4, V5, V6, V7)
        MASK64(R8, V8, V9, V10, V11)
        NEON_VCLTZQ_S8(V4, V0)
        NEON_VCLTZQ_S8(V5, V1)
        NEON_VCLTZQ_S8(V6, V2)
        NEON_VCLTZQ_S8(V7, V3)
        MASK64(R9, V4, V5, V6, V7)
        STP.P   (R5, R6), 16(R0)
        STP.P   (R7, R8), 16(R0)
        MOVD.P  R9, 8(R0)
        SUBS    $1, R1, R1
        BNE     loop

done:
        RET

// MinIndexNEONAsm: the position of the lowest value of x; len(x) is a multiple of 4 and
// not 0. The first loop finds the value, the second loop its first position.
TEXT ·MinIndexNEONAsm(SB), NOSPLIT, $0-32
        MOVD    x_base+0(FP), R0
        MOVD    x_len+8(FP), R1
        MOVD    R0, R2
        VLD1.P  16(R2), [V0.S4]
        SUBS    $4, R1, R1
        BEQ     reduce

min:
        VLD1.P  16(R2), [V1.S4]
        I_MIN(V0, V0, V1)
        SUBS    $4, R1, R1
        BNE     min

reduce:
        NEON_VMINVQ_S32(V0, V0)
        VDUP    V0.S[0], V0.S4
        MOVD    R0, R2

find:
        VLD1.P  16(R2), [V1.S4]
        I_EQ(V2, V1, V0)
        NEON_VSHRN_N_U16(V2, V2, 4)
        VMOV    V2.D[0], R3
        CBZ     R3, find

        // Each value has 16 bits in R3.
        RBIT    R3, R3
        CLZ     R3, R3
        LSR     $4, R3, R3
        SUB     R0, R2, R2
        SUB     $16, R2, R2
        ADD     R2>>2, R3, R3
        MOVD    R3, ret+24(FP)
        RET
