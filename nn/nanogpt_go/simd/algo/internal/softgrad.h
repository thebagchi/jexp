// The SoftmaxGrad kernels of the amd64 sets (Kernels.SoftmaxGrad): dp = p * (dp - dot) *
// scale for a row, with dot the sum of p * dp, as softmax_arm64.s. One source for all
// targets (the ISPC model, as decode.h): softgrad_avx512_amd64.s, softgrad_avx2_amd64.s
// and softgrad_sse_amd64.s give the lane macros (lanes_*_amd64.h), the name of the kernel
// (NAME_SG), SG_SHIFT (log2 of the floats in a register) and the vector registers, then
// include this file.
//
// func NAME_SG(dp, p []float32, dot, scale float32) float32
//
// len(dp) is a multiple of LANE_BYTES/4 floats, not 0, and len(p) the same; dot is the
// sum of p * dp of the other values of the row (the Go wrapper does the tail). The
// kernel gives the dot of the whole row. The dot is in 4 accumulators (4 registers a
// step, then one register a step into G0), then F_HSUM adds the lanes (as NEON).
//
// The registers: DI dp, SI p, CX the registers of the dot, R8 dp, R9 p and DX the
// registers of the update, AX the pointer to dot and scale. The vector registers (the
// target defines them): G0 .. G3 the accumulators, V0 .. V3 dp, P0 .. P3 p (registers
// 0 .. 10 and 15), and G0X, the X name of G0. After the dot, DOT is on G0, SCALE on G1
// and TAIL (the dot of the tail) on G2.

// The names on the registers of the target.
#define DOT G0
#define SCALE G1
#define TAIL G2

// SG_DOT adds the products of register i of the step at DI and SI into g (v and q take
// the values).
#define SG_DOT(g, v, q, i)             \
        F_MOV(v, 0+(i)*LANE_BYTES(DI)) \
        F_MOV(q, 0+(i)*LANE_BYTES(SI)) \
        F_FMA(g, v, q)

TEXT NAME_SG(SB), NOSPLIT, $0-60
        MOVQ    dp_base+0(FP), DI
        MOVQ    dp_len+8(FP), CX
        MOVQ    p_base+24(FP), SI
        MOVQ    DI, R8
        MOVQ    SI, R9
        SHRQ    $(SG_SHIFT), CX
        MOVQ    CX, DX
        F_ZERO(G0)
        F_ZERO(G1)
        F_ZERO(G2)
        F_ZERO(G3)

sgdot4:
        CMPQ    CX, $4
        JLT     sgdot1
        SG_DOT(G0, V0, P0, 0)
        SG_DOT(G1, V1, P1, 1)
        SG_DOT(G2, V2, P2, 2)
        SG_DOT(G3, V3, P3, 3)
        ADDQ    $(4*LANE_BYTES), DI
        ADDQ    $(4*LANE_BYTES), SI
        SUBQ    $4, CX
        JMP     sgdot4

sgdot1:
        TESTQ   CX, CX
        JZ      sgsum
        SG_DOT(G0, V0, P0, 0)
        ADDQ    $(LANE_BYTES), DI
        ADDQ    $(LANE_BYTES), SI
        DECQ    CX
        JMP     sgdot1

sgsum:
        F_ADD(G0, G0, G1)
        F_ADD(G2, G2, G3)
        F_ADD(G0, G0, G2)
        F_HSUM(G0)
        LEAQ    dot+48(FP), AX
        F_UNIFORM(TAIL, AX)
        F_UNIFORM(SCALE, AX)
        F_ADD(DOT, G0, TAIL)
        F_STORE1(ret+56(FP), G0X)

sgupdate:
        F_MOV(V0, 0(R8))
        F_MOV(P0, 0(R9))
        F_SUB(V0, V0, DOT)
        F_MUL(V0, V0, P0)
        F_MUL(V0, V0, SCALE)
        F_MOV(0(R8), V0)
        ADDQ    $(LANE_BYTES), R8
        ADDQ    $(LANE_BYTES), R9
        DECQ    DX
        JNZ     sgupdate
        LANE_END
        RET
