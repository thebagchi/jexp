//go:build amd64 && !purego

// The AVX2 kernels of quant_amd64.go: dot4 with 4 rows of a quantized matrix (quant.go).
// The weights of a block become float32 (VPMOVSXBD or VPMOVZXBD, VCVTDQ2PS); the block sum
// of each row is multiplied with the scale of the block and added to the row sum.
//
// The registers: DI the arguments (QDotArgs), SI q of row 0, BX the bytes of a row of q,
// R12 3*BX, R8 the scale of row 0, R13 the bytes of a row of scales, R10 3*R13, R9 x,
// CX the blocks, DX sums. Y0..Y3 are the sums of the 4 rows.

#include "textflag.h"
#include "go_asm.h"
#include "arch_amd64.h"

// The 8 bit masks of the 8 values of one byte of Q1, one in each 32-bit lane.
DATA q1bits<>+0(SB)/4, $1
DATA q1bits<>+4(SB)/4, $2
DATA q1bits<>+8(SB)/4, $4
DATA q1bits<>+12(SB)/4, $8
DATA q1bits<>+16(SB)/4, $16
DATA q1bits<>+20(SB)/4, $32
DATA q1bits<>+24(SB)/4, $64
DATA q1bits<>+28(SB)/4, $128
GLOBL q1bits<>(SB), RODATA|NOPTR, $32

// QSTART reads the arguments and sets the row sums to zero; CX gets len(x) / block.
#define QSTART(BLOCKSHIFT)                \
        MOVQ    a+0(FP), DI               \
        MOVQ    QDotArgs_q(DI), SI        \
        MOVQ    QDotArgs_rowBytes(DI), BX \
        MOVQ    QDotArgs_scales(DI), R8   \
        MOVQ    QDotArgs_x(DI), R9        \
        MOVQ    QDotArgs_x+8(DI), CX      \
        MOVQ    QDotArgs_sums(DI), DX     \
        LEAQ    (BX)(BX*2), R12           \
        SHRQ    $(BLOCKSHIFT), CX         \
        LEAQ    (CX*4), R13               \
        LEAQ    (R13)(R13*2), R10         \
        AVX_MM256_SETZERO_PS(Y0)          \
        AVX_MM256_SETZERO_PS(Y1)          \
        AVX_MM256_SETZERO_PS(Y2)          \
        AVX_MM256_SETZERO_PS(Y3)

// QEND adds the 8 lanes of each row sum and writes the 4 sums.
#define QEND                                \
        AVX_MM256_HADD_PS(Y8, Y0, Y1)       \
        AVX_MM256_HADD_PS(Y9, Y2, Y3)       \
        AVX_MM256_HADD_PS(Y8, Y8, Y9)       \
        AVX_MM256_EXTRACTF128_PS(X9, Y8, 1) \
        SSE_MM_ADD_PS_VEX(X8, X8, X9)       \
        SSE_MM_STOREU_PS_VEX((DX), X8)      \
        VZEROUPPER

// SCALE adds the block sum Y8 times the scale at SADDR to the row sum ACC.
#define SCALE(SADDR, ACC)                  \
        AVX_MM256_BROADCAST_SS(Y11, SADDR) \
        FMA_MM256_FMADD_PS(Y8, Y11, ACC)

// Q8ROW is one Q8 block of one row: 32 int8 at Q0..Q3 (8 each) times x in Y4..Y7.
#define Q8ROW(Q0, Q1, Q2, Q3, SADDR, ACC) \
        AVX2_MM256_CVTEPI8_EPI32(Y9, Q0)  \
        AVX_MM256_CVTEPI32_PS(Y9, Y9)     \
        AVX_MM256_MUL_PS(Y8, Y9, Y4)      \
        AVX2_MM256_CVTEPI8_EPI32(Y10, Q1) \
        AVX_MM256_CVTEPI32_PS(Y10, Y10)   \
        FMA_MM256_FMADD_PS(Y10, Y5, Y8)   \
        AVX2_MM256_CVTEPI8_EPI32(Y9, Q2)  \
        AVX_MM256_CVTEPI32_PS(Y9, Y9)     \
        FMA_MM256_FMADD_PS(Y9, Y6, Y8)    \
        AVX2_MM256_CVTEPI8_EPI32(Y10, Q3) \
        AVX_MM256_CVTEPI32_PS(Y10, Y10)   \
        FMA_MM256_FMADD_PS(Y10, Y7, Y8)   \
        SCALE(SADDR, ACC)

// Q4HALF adds the 16 values of 8 bytes at Q to Y8: the low 4 bits times XLO, the high 4
// bits times XHI. Y12 has 15 in each lane, Y13 has 8.
#define Q4HALF(Q, XLO, XHI)                 \
        AVX2_MM256_CVTEPU8_EPI32(Y9, Q)     \
        AVX2_MM256_AND_SI256(Y10, Y9, Y12)  \
        AVX2_MM256_SRLI_EPI32(Y9, Y9, 4)    \
        AVX2_MM256_SUB_EPI32(Y10, Y10, Y13) \
        AVX2_MM256_SUB_EPI32(Y9, Y9, Y13)   \
        AVX_MM256_CVTEPI32_PS(Y10, Y10)     \
        AVX_MM256_CVTEPI32_PS(Y9, Y9)       \
        FMA_MM256_FMADD_PS(Y10, XLO, Y8)    \
        FMA_MM256_FMADD_PS(Y9, XHI, Y8)

// Q4ROW is one Q4 block of one row: 16 bytes at QA (bytes 0..7) and QB (bytes 8..15).
#define Q4ROW(QA, QB, SADDR, ACC) \
        AVX_MM256_SETZERO_PS(Y8)  \
        Q4HALF(QA, Y4, Y6)        \
        Q4HALF(QB, Y5, Y7)        \
        SCALE(SADDR, ACC)

// Q1BYTE adds the x values of the bits of the byte at Q that are 1 to POS; x in Y4.
#define Q1BYTE(Q, POS)                      \
        AVX2_MM256_BROADCASTB_EPI8(Y9, Q)   \
        AVX2_MM256_AND_SI256(Y9, Y9, Y12)   \
        AVX2_MM256_CMPEQ_EPI32(Y9, Y9, Y12) \
        AVX_MM256_AND_PS(Y9, Y9, Y4)        \
        AVX_MM256_ADD_PS(POS, POS, Y9)

// Q1ROW adds the block of a row to its sum: d * (2*POS - Y5), Y5 the sum of x.
#define Q1ROW(POS, SADDR, ACC)         \
        AVX_MM256_ADD_PS(Y8, POS, POS) \
        AVX_MM256_SUB_PS(Y8, Y8, Y5)   \
        SCALE(SADDR, ACC)

// func Dot4Q8AVX2Asm(a *QDotArgs)
TEXT ·Dot4Q8AVX2Asm(SB), NOSPLIT, $0-8
        QSTART(5)

q8loop:
        AVX_MM256_LOADU_PS(Y4, (R9))
        AVX_MM256_LOADU_PS(Y5, 32(R9))
        AVX_MM256_LOADU_PS(Y6, 64(R9))
        AVX_MM256_LOADU_PS(Y7, 96(R9))
        Q8ROW((SI), 8(SI), 16(SI), 24(SI), (R8), Y0)
        Q8ROW((SI)(BX*1), 8(SI)(BX*1), 16(SI)(BX*1), 24(SI)(BX*1), (R8)(R13*1), Y1)
        Q8ROW((SI)(BX*2), 8(SI)(BX*2), 16(SI)(BX*2), 24(SI)(BX*2), (R8)(R13*2), Y2)
        Q8ROW((SI)(R12*1), 8(SI)(R12*1), 16(SI)(R12*1), 24(SI)(R12*1), (R8)(R10*1), Y3)
        ADDQ    $32, SI
        ADDQ    $4, R8
        ADDQ    $128, R9
        DECQ    CX
        JNZ     q8loop

        QEND
        RET

// func Dot4Q4AVX2Asm(a *QDotArgs)
TEXT ·Dot4Q4AVX2Asm(SB), NOSPLIT, $0-8
        QSTART(5)
        MOVL    $15, AX
        AVX_MM256_SET1_EPI32(X12, Y12, AX)
        MOVL    $8, AX
        AVX_MM256_SET1_EPI32(X13, Y13, AX)

q4loop:
        AVX_MM256_LOADU_PS(Y4, (R9))
        AVX_MM256_LOADU_PS(Y5, 32(R9))
        AVX_MM256_LOADU_PS(Y6, 64(R9))
        AVX_MM256_LOADU_PS(Y7, 96(R9))
        Q4ROW((SI), 8(SI), (R8), Y0)
        Q4ROW((SI)(BX*1), 8(SI)(BX*1), (R8)(R13*1), Y1)
        Q4ROW((SI)(BX*2), 8(SI)(BX*2), (R8)(R13*2), Y2)
        Q4ROW((SI)(R12*1), 8(SI)(R12*1), (R8)(R10*1), Y3)
        ADDQ    $16, SI
        ADDQ    $4, R8
        ADDQ    $128, R9
        DECQ    CX
        JNZ     q4loop

        QEND
        RET

// func Dot4Q1AVX2Asm(a *QDotArgs)
// For each block: Y5 the sum of x, Y6, Y7, Y14, Y15 the sums of x where the bit is 1 (4
// rows); then the row sum gets d * (2*pos - sum).
TEXT ·Dot4Q1AVX2Asm(SB), NOSPLIT, $0-8
        QSTART(7)
        AVX_MM256_LOADU_PS(Y12, q1bits<>(SB))

q1block:
        AVX_MM256_SETZERO_PS(Y5)
        AVX_MM256_SETZERO_PS(Y6)
        AVX_MM256_SETZERO_PS(Y7)
        AVX_MM256_SETZERO_PS(Y14)
        AVX_MM256_SETZERO_PS(Y15)
        MOVQ    $16, AX

q1byte:
        AVX_MM256_LOADU_PS(Y4, (R9))
        AVX_MM256_ADD_PS(Y5, Y5, Y4)
        Q1BYTE((SI), Y6)
        Q1BYTE((SI)(BX*1), Y7)
        Q1BYTE((SI)(BX*2), Y14)
        Q1BYTE((SI)(R12*1), Y15)
        ADDQ    $1, SI
        ADDQ    $32, R9
        DECQ    AX
        JNZ     q1byte

        Q1ROW(Y6, (R8), Y0)
        Q1ROW(Y7, (R8)(R13*1), Y1)
        Q1ROW(Y14, (R8)(R13*2), Y2)
        Q1ROW(Y15, (R8)(R10*1), Y3)
        ADDQ    $4, R8
        DECQ    CX
        JNZ     q1block

        QEND
        RET
