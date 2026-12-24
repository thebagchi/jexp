//go:build arm64 && !purego

// The NEON kernel of qvector_arm64.go: the Q8 blocks of a QVector, one block of 32 values
// a step, with the bits of EncodeQ8 and SumQ8.

#include "textflag.h"
#include "lanes_arm64.h"

// ABSBITS(d, a) sets d to the bits of |a| (the sign bit cleared with the mask in V31).
#define ABSBITS(d, a) NEON_VANDQ_U32(d, a, V31)

// TOQ8(d, a) sets the int32 lanes of register number d to the values of register number a
// times 1/d (lane 0 of V25), rounded as EncodeQ8 (math.Round: half away from zero, FCVTAS).
#define TOQ8(d, a)                 \
        NEON_VMULQ_N_F32(a, a, 25) \
        NEON_VCVTAQ_S32_F32(d, a)

// EncodeBlocksNEONAsm writes the Q8 blocks of x (32 values each) into q, scales and sums
// until all len(scales) blocks are done, or until a block with a scale d that is 0 or
// subnormal: the caller does that block in Go (1/d is Inf or larger than in a normal
// block). It gives the number of blocks done. The maximum of |x| is the maximum of the
// bits (AND, UMAX), as EncodeQ8; d = max / 127 and 1/d are float32 divisions; the
// values are x * (1/d), rounded half away from zero (FCVTAS). |q| <= 127, thus UZP1
// (the low half of each lane) gives the int16 values and then the bytes; SADDLV of the
// sums of the int16 values gives the sum of the block.
//
// func EncodeBlocksNEONAsm(q []byte, scales []float32, sums []int32, x []float32) int
TEXT ·EncodeBlocksNEONAsm(SB), NOSPLIT, $0-104
        MOVD    q_base+0(FP), R1
        MOVD    scales_base+24(FP), R2
        MOVD    scales_len+32(FP), R4
        MOVD    sums_base+48(FP), R3
        MOVD    x_base+72(FP), R0
        MOVD    ZR, R5
        CBZ     R4, done
        MOVW    $0x7fffffff, R6
        VDUP    R6, V31.S4
        FMOVS   $127.0, F30
        FMOVS   $1.0, F29

loop:
        ADD     $64, R0, R7
        VLD1    (R0), [V0.S4, V1.S4, V2.S4, V3.S4]
        VLD1    (R7), [V4.S4, V5.S4, V6.S4, V7.S4]
        ABSBITS(V16, V0)
        ABSBITS(V17, V1)
        ABSBITS(V18, V2)
        ABSBITS(V19, V3)
        ABSBITS(V20, V4)
        ABSBITS(V21, V5)
        ABSBITS(V22, V6)
        ABSBITS(V23, V7)
        NEON_VMAXQ_U32(V16, V16, V17)
        NEON_VMAXQ_U32(V18, V18, V19)
        NEON_VMAXQ_U32(V20, V20, V21)
        NEON_VMAXQ_U32(V22, V22, V23)
        NEON_VMAXQ_U32(V16, V16, V18)
        NEON_VMAXQ_U32(V20, V20, V22)
        NEON_VMAXQ_U32(V16, V16, V20)
        NEON_VMAXVQ_U32(V16, V16)
        FDIVS   F30, F16, F24
        FMOVS   F24, R8
        ANDW    $0x7f800000, R8, R9
        CBZW    R9, done
        FDIVS   F24, F29, F25
        TOQ8(8, 0)
        TOQ8(9, 1)
        TOQ8(10, 2)
        TOQ8(11, 3)
        TOQ8(12, 4)
        TOQ8(13, 5)
        TOQ8(14, 6)
        TOQ8(15, 7)
        NEON_VUZP1Q_S16(V16, V8, V9)
        NEON_VUZP1Q_S16(V17, V10, V11)
        NEON_VUZP1Q_S16(V18, V12, V13)
        NEON_VUZP1Q_S16(V19, V14, V15)
        NEON_VADDQ_S16(V20, V16, V17)
        NEON_VADDQ_S16(V21, V18, V19)
        NEON_VADDQ_S16(V20, V20, V21)
        NEON_VADDLVQ_S16(20, 20)
        NEON_VUZP1Q_S8(V22, V16, V17)
        NEON_VUZP1Q_S8(V23, V18, V19)
        VST1.P  [V22.B16, V23.B16], 32(R1)
        FMOVS.P F24, 4(R2)
        FMOVS.P F20, 4(R3)
        ADD     $128, R0
        ADD     $1, R5
        CMP     R4, R5
        BLT     loop

done:
        MOVD    R5, ret+96(FP)
        RET
