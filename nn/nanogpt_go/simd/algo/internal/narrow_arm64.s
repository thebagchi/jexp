//go:build arm64 && !purego

// The narrow kernel of narrow_arm64.go. The Go wrapper checks the bounds and gives
// len(src) as a multiple of 32 (NarrowBlock). UZP1 of the halves takes the low 16 bits of
// 8 int32 values in one instruction, thus this kernel does not use the steps of narrow.h
// (as half_arm64.s).

#include "textflag.h"
#include "arch_arm64.h"

// func NarrowU16NEONAsm(dst []byte, src []int32) bool
// dst = the low 16 bits of src; 32 values a step. V20 is the OR of all values; the result
// is 1 if no value has a bit in its high 16 bits.
TEXT ·NarrowU16NEONAsm(SB), NOSPLIT, $0-49
        MOVD    dst_base+0(FP), R0
        MOVD    src_base+24(FP), R1
        MOVD    src_len+32(FP), R2
        VMOVI   $0, V20.B16
        LSR     $5, R2, R2
        CBZ     R2, done

loop:
        VLD1.P  64(R1), [V0.S4, V1.S4, V2.S4, V3.S4]
        VLD1.P  64(R1), [V4.S4, V5.S4, V6.S4, V7.S4]
        NEON_VUZP1Q_U16(V8, V0, V1)
        NEON_VUZP1Q_U16(V9, V2, V3)
        NEON_VUZP1Q_U16(V10, V4, V5)
        NEON_VUZP1Q_U16(V11, V6, V7)
        VST1.P  [V8.H8, V9.H8, V10.H8, V11.H8], 64(R0)
        NEON_VORRQ_U32(V16, V0, V1)
        NEON_VORRQ_U32(V17, V2, V3)
        NEON_VORRQ_U32(V18, V4, V5)
        NEON_VORRQ_U32(V19, V6, V7)
        NEON_VORRQ_U32(V16, V16, V17)
        NEON_VORRQ_U32(V18, V18, V19)
        NEON_VORRQ_U32(V20, V20, V16)
        NEON_VORRQ_U32(V20, V20, V18)
        SUBS    $1, R2, R2
        BNE     loop

done:
        NEON_VGETQ_LANE_U64(R3, V20, 0)
        NEON_VGETQ_LANE_U64(R4, V20, 1)
        ORR     R4, R3, R3
        MOVD    $0xffff0000ffff0000, R5
        TST     R5, R3
        CSET    EQ, R6
        MOVB    R6, ret+48(FP)
        RET
