// The float16 kernels of the amd64 sets (half_amd64.go), with the steps of half.h:
// half_avx512_amd64.s, half_avx2_amd64.s and half_sse_amd64.s give the lane macros
// (lanes_*_amd64.h), the names of the kernels (NAME_HDOT, NAME_HAXPY, NAME_HENC) and the
// vector registers, then include this file. A loop step does HalfBlock (16) values of
// each row: 64 bytes of float32 values and 32 bytes of halves (LANE_STEPS64).
//
// The registers: SI, R8, R9 and R10 the 4 rows, DX the stride in bytes, DI w, dst or src,
// BX sums, c or dst, CX the loop steps.

// The pointers of half.h, and the name of HV for F_STORE (the same name on amd64).
#define HX0 SI
#define HX1 R8
#define HX2 R9
#define HX3 R10
#define HW DI
#define HE BX
#define HVF HV

#include "half.h"

// HROWS sets HX1..HX3 from HX0 and the stride in halves in DX.
#define HROWS                    \
        SHLQ    $1, DX           \
        LEAQ    (HX0)(DX*1), HX1 \
        LEAQ    (HX1)(DX*1), HX2 \
        LEAQ    (HX2)(DX*1), HX3

// HNEXT moves the 4 rows to the next loop step.
#define HNEXT            \
        ADDQ    $32, HX0 \
        ADDQ    $32, HX1 \
        ADDQ    $32, HX2 \
        ADDQ    $32, HX3

// The dot4h kernel: sums[k] = row k . w.
//
// func NAME_HDOT(x []uint16, stride int, w []float32, sums *[4]float32)
TEXT NAME_HDOT(SB), NOSPLIT, $0-64
        MOVQ    x_base+0(FP), HX0
        MOVQ    stride+24(FP), DX
        HROWS
        MOVQ    w_base+32(FP), HW
        MOVQ    w_len+40(FP), CX
        MOVQ    sums+56(FP), BX
        F_ZERO(HS0)
        F_ZERO(HS1)
        F_ZERO(HS2)
        F_ZERO(HS3)
        SHRQ    $4, CX
        JZ      hdsum

hdloop:
        LANE_STEPS64(HDOT_STEP)
        ADDQ    $64, HW
        HNEXT
        DECQ    CX
        JNZ     hdloop

hdsum:
        F_HSUM4(HS0X, HS0, HS1, HS2, HS3, HS0Y, HS1Y, HS2Y, HS3Y)
        F_STORE4((BX), HS0X)
        LANE_END
        RET

// The axpy4h kernel: dst += sum over k of c[k] * row k.
//
// func NAME_HAXPY(dst []float32, w []uint16, stride int, c *[4]float32)
TEXT NAME_HAXPY(SB), NOSPLIT, $0-64
        MOVQ    dst_base+0(FP), HW
        MOVQ    dst_len+8(FP), CX
        MOVQ    w_base+24(FP), HX0
        MOVQ    stride+48(FP), DX
        HROWS
        MOVQ    c+56(FP), BX
        F_UNIFORM(HC0, BX)
        F_UNIFORM(HC1, BX)
        F_UNIFORM(HC2, BX)
        F_UNIFORM(HC3, BX)
        SHRQ    $4, CX
        JZ      hadone

haloop:
        LANE_STEPS64(HAXPY_STEP)
        ADDQ    $64, HW
        HNEXT
        DECQ    CX
        JNZ     haloop

hadone:
        LANE_END
        RET

// The encodeh kernel: dst = the halves of src.
//
// func NAME_HENC(dst []uint16, src []float32)
TEXT NAME_HENC(SB), NOSPLIT, $0-48
        MOVQ    dst_base+0(FP), HE
        MOVQ    src_base+24(FP), HW
        MOVQ    src_len+32(FP), CX
        SHRQ    $4, CX
        JZ      hedone

heloop:
        LANE_STEPS64(HENC_STEP)
        ADDQ    $64, HW
        ADDQ    $32, HE
        DECQ    CX
        JNZ     heloop

hedone:
        LANE_END
        RET
