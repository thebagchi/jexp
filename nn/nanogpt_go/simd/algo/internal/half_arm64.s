//go:build arm64 && !purego

// The float16 kernels of half_arm64.go. The Go wrappers check the bounds and give n as a
// multiple of 8. Row k of a 4-row block is at base + k*stride*2 bytes. The Go assembler
// has no fcvtl and fcvtn, so these NEON_ macros take register numbers.

#include "textflag.h"
#include "arch_arm64.h"

// func Dot4HalfNEONAsm(x []uint16, stride int, w []float32, sums *[4]float32)
// sums[k] = x row k . w; 8 values a step, 2 accumulators for each row.
TEXT ·Dot4HalfNEONAsm(SB), NOSPLIT, $0-64
        MOVD    x_base+0(FP), R0
        MOVD    stride+24(FP), R9
        LSL     $1, R9, R9
        ADD     R9, R0, R1
        ADD     R9, R1, R2
        ADD     R9, R2, R3
        MOVD    w_base+32(FP), R4
        MOVD    w_len+40(FP), R5
        MOVD    sums+56(FP), R6
        NEON_VEORQ_U8(V0, V0, V0)
        NEON_VEORQ_U8(V1, V1, V1)
        NEON_VEORQ_U8(V2, V2, V2)
        NEON_VEORQ_U8(V3, V3, V3)
        NEON_VEORQ_U8(V4, V4, V4)
        NEON_VEORQ_U8(V5, V5, V5)
        NEON_VEORQ_U8(V6, V6, V6)
        NEON_VEORQ_U8(V7, V7, V7)
        LSR     $3, R5, R5
        CBZ     R5, sum

loop:
        VLD1.P  32(R4), [V16.S4, V17.S4]
        VLD1.P  16(R0), [V18.H8]
        VLD1.P  16(R1), [V19.H8]
        VLD1.P  16(R2), [V20.H8]
        VLD1.P  16(R3), [V21.H8]
        NEON_VCVT_F32_F16(22, 18)
        NEON_VCVT_HIGH_F32_F16(23, 18)
        NEON_VCVT_F32_F16(24, 19)
        NEON_VCVT_HIGH_F32_F16(25, 19)
        NEON_VCVT_F32_F16(26, 20)
        NEON_VCVT_HIGH_F32_F16(27, 20)
        NEON_VCVT_F32_F16(28, 21)
        NEON_VCVT_HIGH_F32_F16(29, 21)
        NEON_VFMAQ_F32(V0, V22, V16)
        NEON_VFMAQ_F32(V4, V23, V17)
        NEON_VFMAQ_F32(V1, V24, V16)
        NEON_VFMAQ_F32(V5, V25, V17)
        NEON_VFMAQ_F32(V2, V26, V16)
        NEON_VFMAQ_F32(V6, V27, V17)
        NEON_VFMAQ_F32(V3, V28, V16)
        NEON_VFMAQ_F32(V7, V29, V17)
        SUBS    $1, R5, R5
        BNE     loop

sum:
        NEON_VADDQ_F32(V0, V0, V4)
        NEON_VADDQ_F32(V1, V1, V5)
        NEON_VADDQ_F32(V2, V2, V6)
        NEON_VADDQ_F32(V3, V3, V7)
        NEON_VPADDQ_F32(V8, V0, V1)
        NEON_VPADDQ_F32(V9, V2, V3)
        NEON_VPADDQ_F32(V10, V8, V9)
        VST1    [V10.S4], (R6)
        RET

// func Axpy4HalfNEONAsm(dst []float32, w []uint16, stride int, c *[4]float32)
// dst += sum over k of c[k] * w row k; 8 values a step.
TEXT ·Axpy4HalfNEONAsm(SB), NOSPLIT, $0-64
        MOVD    dst_base+0(FP), R0
        MOVD    dst_len+8(FP), R5
        MOVD    w_base+24(FP), R1
        MOVD    stride+48(FP), R9
        LSL     $1, R9, R9
        ADD     R9, R1, R2
        ADD     R9, R2, R3
        ADD     R9, R3, R4
        MOVD    c+56(FP), R6
        VLD1    (R6), [V28.S4]
        NEON_VDUPQ_LANEQ_F32(V24, V28, 0)
        NEON_VDUPQ_LANEQ_F32(V25, V28, 1)
        NEON_VDUPQ_LANEQ_F32(V26, V28, 2)
        NEON_VDUPQ_LANEQ_F32(V27, V28, 3)
        LSR     $3, R5, R5
        CBZ     R5, done

loop:
        VLD1    (R0), [V0.S4, V1.S4]
        VLD1.P  16(R1), [V18.H8]
        VLD1.P  16(R2), [V19.H8]
        VLD1.P  16(R3), [V20.H8]
        VLD1.P  16(R4), [V21.H8]
        NEON_VCVT_F32_F16(2, 18)
        NEON_VCVT_HIGH_F32_F16(3, 18)
        NEON_VCVT_F32_F16(4, 19)
        NEON_VCVT_HIGH_F32_F16(5, 19)
        NEON_VCVT_F32_F16(6, 20)
        NEON_VCVT_HIGH_F32_F16(7, 20)
        NEON_VCVT_F32_F16(16, 21)
        NEON_VCVT_HIGH_F32_F16(17, 21)
        NEON_VFMAQ_F32(V0, V2, V24)
        NEON_VFMAQ_F32(V1, V3, V24)
        NEON_VFMAQ_F32(V0, V4, V25)
        NEON_VFMAQ_F32(V1, V5, V25)
        NEON_VFMAQ_F32(V0, V6, V26)
        NEON_VFMAQ_F32(V1, V7, V26)
        NEON_VFMAQ_F32(V0, V16, V27)
        NEON_VFMAQ_F32(V1, V17, V27)
        VST1.P  [V0.S4, V1.S4], 32(R0)
        SUBS    $1, R5, R5
        BNE     loop

done:
        RET

// func EncodeHalfNEONAsm(dst []uint16, src []float32)
// dst = src as float16 bits; 8 values a step.
TEXT ·EncodeHalfNEONAsm(SB), NOSPLIT, $0-48
        MOVD    dst_base+0(FP), R0
        MOVD    src_base+24(FP), R1
        MOVD    src_len+32(FP), R5
        LSR     $3, R5, R5
        CBZ     R5, done

loop:
        VLD1.P  32(R1), [V0.S4, V1.S4]
        NEON_VCVT_F16_F32(2, 0)
        NEON_VCVT_HIGH_F16_F32(2, 1)
        VST1.P  [V2.H8], 16(R0)
        SUBS    $1, R5, R5
        BNE     loop

done:
        RET
