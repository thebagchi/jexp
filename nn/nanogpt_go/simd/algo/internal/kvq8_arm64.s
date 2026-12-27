//go:build arm64 && !purego

// The Q8 values kernel of kvq8_arm64.go. The Go wrapper checks the bounds and gives n =
// len(o) as a multiple of 64: row j is at q + j*n bytes, its scales at scales + j*n/8
// bytes.

#include "textflag.h"
#include "lanes_arm64.h"

// Q8G adds the 16 int8 values in S times the factor in lane L of V17 to the 4 sums
// A0..A3 (register numbers): SXTL to int16 in T0 T1, SADDL with the zeros of V31 to int32
// in T2 T0 T3 T1 (SADDL runs on both vector pipes of the Cortex-A78, SXTL on one: 1.06x),
// SCVTF. t0..t3 are the numbers of T0..T3.
#define Q8G(S, T0, T1, T2, T3, t0, t1, t2, t3, A0, L) \
        NEON_VMOVL_S8(T0, S)                          \
        NEON_VMOVL_HIGH_S8(T1, S)                     \
        NEON_VADDL_S16(t2, t0, 31)                    \
        NEON_VADDL_HIGH_S16(t0, t0, 31)               \
        NEON_VADDL_S16(t3, t1, 31)                    \
        NEON_VADDL_HIGH_S16(t1, t1, 31)               \
        NEON_VCVTQ_F32_S32(T2, T2)                    \
        NEON_VCVTQ_F32_S32(T0, T0)                    \
        NEON_VCVTQ_F32_S32(T3, T3)                    \
        NEON_VCVTQ_F32_S32(T1, T1)                    \
        NEON_VFMAQ_LANEQ_F32(A0, t2, 17, L)           \
        NEON_VFMAQ_LANEQ_F32(A0+1, t0, 17, L)         \
        NEON_VFMAQ_LANEQ_F32(A0+2, t3, 17, L)         \
        NEON_VFMAQ_LANEQ_F32(A0+3, t1, 17, L)

// func AxpyRowsQ8NEONAsm(o []float32, q []byte, scales []float32, p []float32)
// o += p[j] * row j for each j; len(o) a multiple of 64, len(p) at least 1. A chunk of 64
// values of o (2 blocks) stays in V0..V15 for all rows. For each row: p[j] in V16, the
// 2 factors p[j] * scale in V17, the 64 int8 values in V18..V21, zeros in V31; Q8G uses
// V22..V25 and V26..V29 in turn.
TEXT ·AxpyRowsQ8NEONAsm(SB), NOSPLIT, $0-96
        MOVD    o_base+0(FP), R0
        MOVD    o_len+8(FP), R5
        MOVD    q_base+24(FP), R1
        MOVD    scales_base+48(FP), R6
        MOVD    p_base+72(FP), R10
        MOVD    p_len+80(FP), R11
        MOVD    R5, R9
        LSL     $2, R5, R13
        LSR     $5, R13, R13
        LSR     $6, R5, R5
        CBZ     R5, done
        CBZ     R11, done

        VMOVI   $0, V31.B16

chunk:
        ADD     $64, R0, R7
        ADD     $128, R0, R8
        ADD     $192, R0, R12
        VLD1    (R0), [V0.S4, V1.S4, V2.S4, V3.S4]
        VLD1    (R7), [V4.S4, V5.S4, V6.S4, V7.S4]
        VLD1    (R8), [V8.S4, V9.S4, V10.S4, V11.S4]
        VLD1    (R12), [V12.S4, V13.S4, V14.S4, V15.S4]
        MOVD    R1, R2
        MOVD    R6, R14
        MOVD    R10, R3
        MOVD    R11, R4

row:
        VLD1R.P 4(R3), [V16.S4]
        VLD1    (R14), [V17.S2]
        ADD     R13, R14, R14
        VLD1    (R2), [V18.B16, V19.B16, V20.B16, V21.B16]
        ADD     R9, R2, R2
        F_MUL(V17, V17, V16)
        Q8G(V18, V22, V23, V24, V25, 22, 23, 24, 25, 0, 0)
        Q8G(V19, V26, V27, V28, V29, 26, 27, 28, 29, 4, 0)
        Q8G(V20, V22, V23, V24, V25, 22, 23, 24, 25, 8, 1)
        Q8G(V21, V26, V27, V28, V29, 26, 27, 28, 29, 12, 1)
        SUBS    $1, R4, R4
        BNE     row
        VST1    [V0.S4, V1.S4, V2.S4, V3.S4], (R0)
        VST1    [V4.S4, V5.S4, V6.S4, V7.S4], (R7)
        VST1    [V8.S4, V9.S4, V10.S4, V11.S4], (R8)
        VST1    [V12.S4, V13.S4, V14.S4, V15.S4], (R12)
        ADD     $256, R0, R0
        ADD     $64, R1, R1
        ADD     $8, R6, R6
        SUBS    $1, R5, R5
        BNE     chunk

done:
        RET
