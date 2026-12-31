//go:build arm64 && !purego

// The float16 kernels of half_arm64.go, and the bfloat16 decoder. The Go wrappers check
// the bounds and give n as a multiple of 8 (64 for AxpyRowsHalfNEONAsm, 16 for the
// decoders). Row j is at base + j*stride*2 bytes. The Go
// assembler has no fcvtl and fcvtn, so these NEON_ macros take register numbers. The
// zeros are VMOVI (see lanes_arm64.h).

#include "textflag.h"
#include "arch_arm64.h"

// func DotRowsHalfNEONAsm(scores []float32, x []uint16, stride int, q []float32)
// scores[j] = x row j . q; len(scores) a multiple of 4, len(q) a multiple of 8. A group
// of 4 rows does 8 values a step, with 2 accumulators for each row, then 4 scores.
TEXT ·DotRowsHalfNEONAsm(SB), NOSPLIT, $0-80
        MOVD    scores_base+0(FP), R7
        MOVD    scores_len+8(FP), R8
        MOVD    x_base+24(FP), R12
        MOVD    stride+48(FP), R9
        LSL     $1, R9, R9
        LSL     $2, R9, R13
        MOVD    q_base+56(FP), R10
        MOVD    q_len+64(FP), R11
        LSR     $3, R11, R11
        LSR     $2, R8, R8
        CBZ     R8, done
        CBZ     R11, done

group:
        MOVD    R12, R0
        ADD     R9, R0, R1
        ADD     R9, R1, R2
        ADD     R9, R2, R3
        MOVD    R10, R4
        MOVD    R11, R5
        VMOVI   $0, V0.B16
        VMOVI   $0, V1.B16
        VMOVI   $0, V2.B16
        VMOVI   $0, V3.B16
        VMOVI   $0, V4.B16
        VMOVI   $0, V5.B16
        VMOVI   $0, V6.B16
        VMOVI   $0, V7.B16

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
        NEON_VADDQ_F32(V0, V0, V4)
        NEON_VADDQ_F32(V1, V1, V5)
        NEON_VADDQ_F32(V2, V2, V6)
        NEON_VADDQ_F32(V3, V3, V7)
        NEON_VPADDQ_F32(V8, V0, V1)
        NEON_VPADDQ_F32(V9, V2, V3)
        NEON_VPADDQ_F32(V10, V8, V9)
        VST1.P  [V10.S4], 16(R7)
        ADD     R13, R12, R12
        SUBS    $1, R8, R8
        BNE     group

done:
        RET

// func AxpyRowsHalfNEONAsm(o []float32, x []uint16, stride int, p []float32)
// o += p[j] * x row j for each j; len(o) a multiple of 64, len(p) at least 1. A chunk of
// 64 values of o stays in V0..V15 for all rows; a row adds 64 values (128 bytes), thus
// one pass over the rows reads a row of a GPT-2 head (64 values) in one piece. PRFM loads
// the row 8 rows ahead (R13 = 8 strides): the rows of the KV cache come from the memory.
TEXT ·AxpyRowsHalfNEONAsm(SB), NOSPLIT, $0-80
        MOVD    o_base+0(FP), R0
        MOVD    o_len+8(FP), R5
        MOVD    x_base+24(FP), R1
        MOVD    stride+48(FP), R9
        LSL     $1, R9, R9
        MOVD    p_base+56(FP), R10
        MOVD    p_len+64(FP), R11
        LSL     $3, R9, R13
        LSR     $6, R5, R5
        CBZ     R5, done
        CBZ     R11, done

chunk:
        ADD     $64, R0, R6
        ADD     $128, R0, R7
        ADD     $192, R0, R8
        VLD1    (R0), [V0.S4, V1.S4, V2.S4, V3.S4]
        VLD1    (R6), [V4.S4, V5.S4, V6.S4, V7.S4]
        VLD1    (R7), [V8.S4, V9.S4, V10.S4, V11.S4]
        VLD1    (R8), [V12.S4, V13.S4, V14.S4, V15.S4]
        MOVD    R1, R2
        MOVD    R10, R3
        MOVD    R11, R4

row:
        ADD     R13, R2, R14
        PRFM    (R14), PLDL1KEEP
        PRFM    64(R14), PLDL1KEEP
        VLD1R.P 4(R3), [V16.S4]
        ADD     $64, R2, R12
        VLD1    (R2), [V17.H8, V18.H8, V19.H8, V20.H8]
        VLD1    (R12), [V21.H8, V22.H8, V23.H8, V24.H8]
        ADD     R9, R2, R2
        NEON_VCVT_F32_F16(25, 17)
        NEON_VCVT_HIGH_F32_F16(26, 17)
        NEON_VCVT_F32_F16(27, 18)
        NEON_VCVT_HIGH_F32_F16(28, 18)
        NEON_VCVT_F32_F16(29, 19)
        NEON_VCVT_HIGH_F32_F16(30, 19)
        NEON_VFMAQ_F32(V0, V25, V16)
        NEON_VFMAQ_F32(V1, V26, V16)
        NEON_VFMAQ_F32(V2, V27, V16)
        NEON_VFMAQ_F32(V3, V28, V16)
        NEON_VFMAQ_F32(V4, V29, V16)
        NEON_VFMAQ_F32(V5, V30, V16)
        NEON_VCVT_F32_F16(25, 20)
        NEON_VCVT_HIGH_F32_F16(26, 20)
        NEON_VCVT_F32_F16(27, 21)
        NEON_VCVT_HIGH_F32_F16(28, 21)
        NEON_VCVT_F32_F16(29, 22)
        NEON_VCVT_HIGH_F32_F16(30, 22)
        NEON_VFMAQ_F32(V6, V25, V16)
        NEON_VFMAQ_F32(V7, V26, V16)
        NEON_VFMAQ_F32(V8, V27, V16)
        NEON_VFMAQ_F32(V9, V28, V16)
        NEON_VFMAQ_F32(V10, V29, V16)
        NEON_VFMAQ_F32(V11, V30, V16)
        NEON_VCVT_F32_F16(25, 23)
        NEON_VCVT_HIGH_F32_F16(26, 23)
        NEON_VCVT_F32_F16(27, 24)
        NEON_VCVT_HIGH_F32_F16(28, 24)
        NEON_VFMAQ_F32(V12, V25, V16)
        NEON_VFMAQ_F32(V13, V26, V16)
        NEON_VFMAQ_F32(V14, V27, V16)
        NEON_VFMAQ_F32(V15, V28, V16)
        SUBS    $1, R4, R4
        BNE     row
        VST1    [V0.S4, V1.S4, V2.S4, V3.S4], (R0)
        VST1    [V4.S4, V5.S4, V6.S4, V7.S4], (R6)
        VST1    [V8.S4, V9.S4, V10.S4, V11.S4], (R7)
        VST1    [V12.S4, V13.S4, V14.S4, V15.S4], (R8)
        ADD     $256, R0, R0
        ADD     $128, R1, R1
        SUBS    $1, R5, R5
        BNE     chunk

done:
        RET

// func EncodeHalfNEONAsm(dst []uint16, src []float32) bool
// dst = src as float16 bits; 8 values a step. The result tells if a value of src was NaN:
// FCVTN keeps the payload of a NaN, and the Go wrapper changes such a half (PlainNaNs).
// V5 and V6 are the FMAX of the values: FMAX gives a NaN if a value is NaN.
TEXT ·EncodeHalfNEONAsm(SB), NOSPLIT, $0-49
        MOVD    dst_base+0(FP), R0
        MOVD    src_base+24(FP), R1
        MOVD    src_len+32(FP), R5
        VMOVI   $0, V5.B16
        VMOVI   $0, V6.B16
        LSR     $3, R5, R5
        CBZ     R5, done

loop:
        VLD1.P  32(R1), [V0.S4, V1.S4]
        NEON_VMAXQ_F32(V5, V5, V0)
        NEON_VMAXQ_F32(V6, V6, V1)
        NEON_VCVT_F16_F32(2, 0)
        NEON_VCVT_HIGH_F16_F32(2, 1)
        VST1.P  [V2.H8], 16(R0)
        SUBS    $1, R5, R5
        BNE     loop

done:
        NEON_VMAXQ_F32(V5, V5, V6)
        NEON_VCEQQ_F32(V5, V5, V5)
        NEON_VGETQ_LANE_U64(R2, V5, 0)
        NEON_VGETQ_LANE_U64(R3, V5, 1)
        AND     R3, R2, R2
        CMN     $1, R2
        CSET    NE, R2
        MOVB    R2, ret+48(FP)
        RET

// func DecodeHalfNEONAsm(dst []float32, src []byte)
// dst = the float32 values of the halves in src (FCVTL quiets a NaN); 16 values a step.
TEXT ·DecodeHalfNEONAsm(SB), NOSPLIT, $0-48
        MOVD    dst_base+0(FP), R0
        MOVD    dst_len+8(FP), R5
        MOVD    src_base+24(FP), R1
        LSR     $4, R5, R5
        CBZ     R5, done

loop:
        VLD1.P  32(R1), [V0.H8, V1.H8]
        NEON_VCVT_F32_F16(2, 0)
        NEON_VCVT_HIGH_F32_F16(3, 0)
        NEON_VCVT_F32_F16(4, 1)
        NEON_VCVT_HIGH_F32_F16(5, 1)
        VST1.P  [V2.S4, V3.S4, V4.S4, V5.S4], 64(R0)
        SUBS    $1, R5, R5
        BNE     loop

done:
        RET

// func DecodeBF16NEONAsm(dst []float32, src []byte)
// dst = the float32 values of the bfloat16 values in src: ZIP1 and ZIP2 with zeros put
// each value in the high half of a 32-bit lane; 16 values a step.
TEXT ·DecodeBF16NEONAsm(SB), NOSPLIT, $0-48
        MOVD    dst_base+0(FP), R0
        MOVD    dst_len+8(FP), R5
        MOVD    src_base+24(FP), R1
        LSR     $4, R5, R5
        CBZ     R5, done
        VMOVI   $0, V6.B16

loop:
        VLD1.P  32(R1), [V0.H8, V1.H8]
        NEON_VZIP1Q_U16(V2, V6, V0)
        NEON_VZIP2Q_U16(V3, V6, V0)
        NEON_VZIP1Q_U16(V4, V6, V1)
        NEON_VZIP2Q_U16(V5, V6, V1)
        VST1.P  [V2.S4, V3.S4, V4.S4, V5.S4], 64(R0)
        SUBS    $1, R5, R5
        BNE     loop

done:
        RET

// func DecodeFloat32NEONAsm(dst []float32, src []byte)
// dst = the float32 values of the little-endian bytes in src: a copy, 32 values a step.
TEXT ·DecodeFloat32NEONAsm(SB), NOSPLIT, $0-48
        MOVD    dst_base+0(FP), R0
        MOVD    dst_len+8(FP), R5
        MOVD    src_base+24(FP), R1
        LSR     $5, R5, R5
        CBZ     R5, done

loop:
        VLD1.P  64(R1), [V0.S4, V1.S4, V2.S4, V3.S4]
        VLD1.P  64(R1), [V4.S4, V5.S4, V6.S4, V7.S4]
        VST1.P  [V0.S4, V1.S4, V2.S4, V3.S4], 64(R0)
        VST1.P  [V4.S4, V5.S4, V6.S4, V7.S4], 64(R0)
        SUBS    $1, R5, R5
        BNE     loop

done:
        RET

// func EncodeFloat32NEONAsm(dst []byte, src []float32)
// dst = the little-endian bytes of the float32 values in src: a copy, 32 values a step.
TEXT ·EncodeFloat32NEONAsm(SB), NOSPLIT, $0-48
        MOVD    dst_base+0(FP), R0
        MOVD    src_base+24(FP), R1
        MOVD    src_len+32(FP), R5
        LSR     $5, R5, R5
        CBZ     R5, done

loop:
        VLD1.P  64(R1), [V0.S4, V1.S4, V2.S4, V3.S4]
        VLD1.P  64(R1), [V4.S4, V5.S4, V6.S4, V7.S4]
        VST1.P  [V0.S4, V1.S4, V2.S4, V3.S4], 64(R0)
        VST1.P  [V4.S4, V5.S4, V6.S4, V7.S4], 64(R0)
        SUBS    $1, R5, R5
        BNE     loop

done:
        RET
