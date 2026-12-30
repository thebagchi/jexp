// The narrow kernel of the amd64 sets (narrow_amd64.go), with the step of narrow.h:
// narrow_avx512_amd64.s, narrow_avx2_amd64.s and narrow_sse_amd64.s give the lane macros
// (lanes_*_amd64.h), the name of the kernel (NAME_NARROW) and the vector registers, then
// include this file. A loop step does NarrowBlock (32) values: 128 bytes of int32 values
// and 64 bytes of uint16 values (LANE_STEPS64).
//
// The registers: SI src, DI dst, CX the loop steps, AX the OR at the end.
#define NS SI
#define ND DI

#include "narrow.h"

// The narrow kernel: dst = the low 16 bits of src (little-endian), len(src) a multiple of
// NarrowBlock; the result is 1 if all values are 0..65535, else 0.
//
// func NAME_NARROW(dst []byte, src []int32) bool
TEXT NAME_NARROW(SB), NOSPLIT, $0-49
        MOVQ    dst_base+0(FP), ND
        MOVQ    src_base+24(FP), NS
        MOVQ    src_len+32(FP), CX
        F_ZERO(NACC)
        SHRQ    $5, CX
        JZ      nadone

naloop:
        LANE_STEPS64(NARROW_STEP)
        ADDQ    $128, NS
        ADDQ    $64, ND
        DECQ    CX
        JNZ     naloop

nadone:
        I_HOR(NACCX, NACC)
        I_LANE0(AX, NACCX)
        SHRL    $16, AX
        SETEQ   ret+48(FP)
        LANE_END
        RET
