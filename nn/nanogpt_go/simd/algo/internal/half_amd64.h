// The float16 kernels of the amd64 sets (half_amd64.go), with the steps of half.h:
// half_avx512_amd64.s, half_avx2_amd64.s and half_sse_amd64.s give the lane macros
// (lanes_*_amd64.h), the names of the kernels (NAME_HDOT, NAME_HAXPY, NAME_HENC, NAME_HDEC,
// NAME_BDEC, NAME_FDEC, NAME_FENC) and the vector registers, then include this file.
// decodef and encodef do HalfChunk (32) values a step (LANE_STEPS128R). A loop step of dotrh, encodeh, decodeh
// and decodeb does HalfBlock (16) values of each row: 64 bytes of float32 values and 32
// bytes of halves (LANE_STEPS64); a row of axpyrh does HalfChunk (32) values
// (LANE_STEPS128R).
//
// The registers: SI, R8, R9 and R10 the rows, DX the stride in bytes, DI q, o or src, BX
// scores, p or dst, CX the loop steps; R11, R12, R13 and AX as the kernels tell.

// The pointers of half.h, and the name of HV for F_STORE (the same name on amd64).
#define HX0 SI
#define HX1 R8
#define HX2 R9
#define HX3 R10
#define HW DI
#define HE BX
#define HVF HV

#include "half.h"

// HROWS sets HX1..HX3 from HX0 and the stride in bytes in DX.
#define HROWS                    \
        LEAQ    (HX0)(DX*1), HX1 \
        LEAQ    (HX1)(DX*1), HX2 \
        LEAQ    (HX2)(DX*1), HX3

// HNEXT moves the 4 rows to the next loop step.
#define HNEXT            \
        ADDQ    $32, HX0 \
        ADDQ    $32, HX1 \
        ADDQ    $32, HX2 \
        ADDQ    $32, HX3

// The dotrh kernel: scores[j] = row j . q; len(scores) a multiple of 4, len(q) a multiple
// of HalfBlock (at least one). R12 is row 0 of a group of 4, R13 q, AX the loop steps of a
// row, R11 the groups.
//
// func NAME_HDOT(scores []float32, x []uint16, stride int, q []float32)
TEXT NAME_HDOT(SB), NOSPLIT, $0-80
        MOVQ    scores_base+0(FP), BX
        MOVQ    scores_len+8(FP), R11
        MOVQ    x_base+24(FP), R12
        MOVQ    stride+48(FP), DX
        SHLQ    $1, DX
        MOVQ    q_base+56(FP), R13
        MOVQ    q_len+64(FP), AX
        SHRQ    $4, AX
        JZ      hddone
        SHRQ    $2, R11
        JZ      hddone

hdgroup:
        MOVQ    R12, HX0
        HROWS
        MOVQ    R13, HW
        MOVQ    AX, CX
        F_ZERO(HS0)
        F_ZERO(HS1)
        F_ZERO(HS2)
        F_ZERO(HS3)

hdloop:
        LANE_STEPS64(HDOT_STEP)
        ADDQ    $64, HW
        HNEXT
        DECQ    CX
        JNZ     hdloop
        F_HSUM4(HS0X, HS0, HS1, HS2, HS3, HS0Y, HS1Y, HS2Y, HS3Y)
        F_STORE4((BX), HS0X)
        ADDQ    $16, BX
        LEAQ    (R12)(DX*4), R12
        DECQ    R11
        JNZ     hdgroup

hddone:
        LANE_END
        RET

// The axpyrh kernel: o += p[j] * row j for each j; len(o) a multiple of HalfChunk, len(p)
// at least one. A chunk of 32 values of o stays in the registers of LANE_STEPS128R for
// all rows. R12 is the chunk in row 0, R13 p, AX len(p), R11 the rows left, CX the chunks.
//
// func NAME_HAXPY(o []float32, x []uint16, stride int, p []float32)
TEXT NAME_HAXPY(SB), NOSPLIT, $0-80
        MOVQ    o_base+0(FP), HW
        MOVQ    o_len+8(FP), CX
        MOVQ    x_base+24(FP), R12
        MOVQ    stride+48(FP), DX
        SHLQ    $1, DX
        MOVQ    p_base+56(FP), R13
        MOVQ    p_len+64(FP), AX
        TESTQ   AX, AX
        JZ      hadone
        SHRQ    $5, CX
        JZ      hadone

hachunk:
        LANE_STEPS128R(HO_LOAD)
        MOVQ    R12, HX0
        MOVQ    R13, BX
        MOVQ    AX, R11

harow:
        F_UNIFORM(HP, BX)
        LANE_STEPS128R(HO_ROW)
        ADDQ    DX, HX0
        DECQ    R11
        JNZ     harow
        LANE_STEPS128R(HO_STORE)
        ADDQ    $128, HW
        ADDQ    $64, R12
        DECQ    CX
        JNZ     hachunk

hadone:
        LANE_END
        RET

// The encodeh kernel: dst = the halves of src; the result tells if a value of src was
// NaN (H_NAN_FLAG; the halves of such values keep their payload, the Go wrapper changes
// them). HN is the register of the flag (HA, which encodeh does not use otherwise).
//
// func NAME_HENC(dst []uint16, src []float32) bool
#define HN HA

TEXT NAME_HENC(SB), NOSPLIT, $0-49
        MOVQ    dst_base+0(FP), HE
        MOVQ    src_base+24(FP), HW
        MOVQ    src_len+32(FP), CX
        H_NAN_INIT(HN)
        SHRQ    $4, CX
        JZ      hedone

heloop:
        LANE_STEPS64(HENC_STEP)
        ADDQ    $64, HW
        ADDQ    $32, HE
        DECQ    CX
        JNZ     heloop

hedone:
        H_NAN_FLAG(HN, ret+48(FP))
        LANE_END
        RET

// The decodeh kernel: dst = the float32 values of the halves in src; len(dst) a multiple
// of HalfBlock.
//
// func NAME_HDEC(dst []float32, src []byte)
TEXT NAME_HDEC(SB), NOSPLIT, $0-48
        MOVQ    dst_base+0(FP), HW
        MOVQ    dst_len+8(FP), CX
        MOVQ    src_base+24(FP), HE
        SHRQ    $4, CX
        JZ      hddecdone

hdecloop:
        LANE_STEPS64(HDEC_STEP)
        ADDQ    $64, HW
        ADDQ    $32, HE
        DECQ    CX
        JNZ     hdecloop

hddecdone:
        LANE_END
        RET

// The decodeb kernel: dst = the float32 values of the bfloat16 values in src; len(dst) a
// multiple of HalfBlock.
//
// func NAME_BDEC(dst []float32, src []byte)
TEXT NAME_BDEC(SB), NOSPLIT, $0-48
        MOVQ    dst_base+0(FP), HW
        MOVQ    dst_len+8(FP), CX
        MOVQ    src_base+24(FP), HE
        SHRQ    $4, CX
        JZ      bdecdone

bdecloop:
        LANE_STEPS64(BDEC_STEP)
        ADDQ    $64, HW
        ADDQ    $32, HE
        DECQ    CX
        JNZ     bdecloop

bdecdone:
        LANE_END
        RET

// The decodef kernel: dst = the float32 values of the little-endian bytes in src; len(dst)
// a multiple of HalfChunk.
//
// func NAME_FDEC(dst []float32, src []byte)
TEXT NAME_FDEC(SB), NOSPLIT, $0-48
        MOVQ    dst_base+0(FP), HW
        MOVQ    dst_len+8(FP), CX
        MOVQ    src_base+24(FP), HE
        SHRQ    $5, CX
        JZ      fdecdone

fdecloop:
        LANE_STEPS128R(FDEC_LOAD)
        LANE_STEPS128R(FDEC_STORE)
        ADDQ    $128, HW
        ADDQ    $128, HE
        DECQ    CX
        JNZ     fdecloop

fdecdone:
        LANE_END
        RET

// The encodef kernel: dst = the little-endian bytes of the float32 values in src; len(src)
// a multiple of HalfChunk. The steps of decodef, with src in HE and dst in HW.
//
// func NAME_FENC(dst []byte, src []float32)
TEXT NAME_FENC(SB), NOSPLIT, $0-48
        MOVQ    dst_base+0(FP), HW
        MOVQ    src_base+24(FP), HE
        MOVQ    src_len+32(FP), CX
        SHRQ    $5, CX
        JZ      fencdone

fencloop:
        LANE_STEPS128R(FDEC_LOAD)
        LANE_STEPS128R(FDEC_STORE)
        ADDQ    $128, HW
        ADDQ    $128, HE
        DECQ    CX
        JNZ     fencloop

fencdone:
        LANE_END
        RET
