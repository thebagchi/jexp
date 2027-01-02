// The layernorm kernels of the amd64 sets (Kernels.NormForward, Kernels.NormBackward):
// one row of NormArgs, as layernorm_arm64.s. One source for all targets (the ISPC model,
// as decode.h): layernorm_avx512_amd64.s, layernorm_avx2_amd64.s and
// layernorm_sse_amd64.s give the lane macros (lanes_*_amd64.h), the names of the kernels
// (NAME_NF, NAME_NB) and the vector registers, then include this file.
//
// A step is two registers (2*LANE_BYTES bytes); the Go wrappers give rows of a multiple of
// a step. The sums are float32 sums in each lane, then F_HSUM adds the lanes (as NEON;
// the Go kernels add in float64). go_asm.h gives the offsets of the fields of NormArgs
// (layernorm.go).
//
// The registers: R9 the arguments, SI x, DX w, R8 b, DI out (forward) or dinp (backward),
// BX dout, R10 dw, R11 db, CX n, R12 the end of x, R13 the pointer to mean and rstd. The
// vector registers: the target defines S0 .. S3, T0, T1, D0, D1, DN0, DN1, MEAN and RSTD
// (registers 0 .. 10 and 15), and MEANX and RSTDX, the X names of MEAN and RSTD (for
// F_STORE1). The other names are on these registers; the names on one register are not
// live at the same time:
//
//   register  forward  backward
//   0         S0       S0, DMEAN
//   1         S1       S1, A0
//   2         -        S2, DNM
//   3         N        S3, N, A1
//   4         T0       T0
//   5         T1       T1
//   6         W0       D0
//   7         W1       D1
//   8         B0       DN0
//   9         B1       DN1
//   10        MEAN     MEAN
//   15        RSTD     RSTD

// The names on the registers of the target.
#define W0 D0
#define W1 D1
#define B0 DN0
#define B1 DN1
#define N S3
#define DMEAN S0
#define DNM S2
#define A0 S1
#define A1 S3

// The constant 1.0.
#define U_NONE 0

UNIFORM_DATA(normc, U_NONE, $0x3f800000)
GLOBL normc<>(SB), RODATA|NOPTR, $(1*UNIFORM_BYTES)

// The memory operand of constant i of normc<>.
#define NORMU(i) normc<>+(i)*UNIFORM_BYTES(SB)

// NSTEP moves the pointer p to the next step.
#define NSTEP(p) ADDQ $(2*LANE_BYTES), p

// NLOAD loads a step at p into the registers r0 and r1.
#define NLOAD(r0, r1, p)         \
        F_MOV(r0, 0(p))          \
        F_MOV(r1, LANE_BYTES(p))

// NSTORE stores the registers r0 and r1 as a step at p.
#define NSTORE(p, r0, r1)        \
        F_MOV(0(p), r0)          \
        F_MOV(LANE_BYTES(p), r1)

// NAME_NF: mean = sum(x)/n; var = sum((x - mean)^2)/n; rstd = 1/sqrt(var + eps);
// out = (x - mean)*rstd*w (+ b).
TEXT NAME_NF(SB), NOSPLIT, $0-8
        MOVQ    a+0(FP), R9
        MOVQ    NormArgs_x(R9), SI
        MOVQ    NormArgs_x+8(R9), CX
        LEAQ    (SI)(CX*4), R12
        F_ZERO(S0)
        F_ZERO(S1)

nfsum:
        NLOAD(T0, T1, SI)
        F_ADD(S0, S0, T0)
        F_ADD(S1, S1, T1)
        NSTEP(SI)
        CMPQ    SI, R12
        JNE     nfsum

        F_ADD(S0, S0, S1)
        F_HSUM(S0)
        F_SETI(N, CX)
        F_DIV(MEAN, S0, N)
        MOVQ    NormArgs_x(R9), SI
        F_ZERO(S0)
        F_ZERO(S1)

nfvar:
        NLOAD(T0, T1, SI)
        F_SUB(T0, T0, MEAN)
        F_SUB(T1, T1, MEAN)
        F_FMA(S0, T0, T0)
        F_FMA(S1, T1, T1)
        NSTEP(SI)
        CMPQ    SI, R12
        JNE     nfvar

        F_ADD(S0, S0, S1)
        F_HSUM(S0)
        F_DIV(S0, S0, N)
        F_SETD(T0, NormArgs_eps(R9))
        F_ADD(S0, S0, T0)
        F_SQRT(S0, S0)
        F_MOV(RSTD, NORMU(U_NONE))
        F_DIV(RSTD, RSTD, S0)
        F_STORE1(NormArgs_mean(R9), MEANX)
        F_STORE1(NormArgs_rstd(R9), RSTDX)
        MOVQ    NormArgs_x(R9), SI
        MOVQ    NormArgs_w(R9), DX
        MOVQ    NormArgs_b(R9), R8
        MOVQ    NormArgs_out(R9), DI
        MOVQ    NormArgs_b+8(R9), AX
        TESTQ   AX, AX
        JZ      nfnobias

nfbias:
        NLOAD(T0, T1, SI)
        NLOAD(W0, W1, DX)
        NLOAD(B0, B1, R8)
        F_SUB(T0, T0, MEAN)
        F_SUB(T1, T1, MEAN)
        F_MUL(T0, T0, RSTD)
        F_MUL(T1, T1, RSTD)
        F_FMA(B0, T0, W0)
        F_FMA(B1, T1, W1)
        NSTORE(DI, B0, B1)
        NSTEP(SI)
        NSTEP(DX)
        NSTEP(R8)
        NSTEP(DI)
        CMPQ    SI, R12
        JNE     nfbias
        LANE_END
        RET

nfnobias:
        NLOAD(T0, T1, SI)
        NLOAD(W0, W1, DX)
        F_SUB(T0, T0, MEAN)
        F_SUB(T1, T1, MEAN)
        F_MUL(T0, T0, RSTD)
        F_MUL(T1, T1, RSTD)
        F_MUL(T0, T0, W0)
        F_MUL(T1, T1, W1)
        NSTORE(DI, T0, T1)
        NSTEP(SI)
        NSTEP(DX)
        NSTEP(DI)
        CMPQ    SI, R12
        JNE     nfnobias
        LANE_END
        RET

// NAME_NB: dnorm = w*d; dmean = sum(dnorm)/n; dnm = sum(dnorm*(x - mean))*rstd/n;
// norm = (x - mean)*rstd; dinp += (dnorm - dmean - norm*dnm)*rstd; dw += d*norm;
// db += d.
TEXT NAME_NB(SB), NOSPLIT, $0-8
        MOVQ    a+0(FP), R9
        MOVQ    NormArgs_x(R9), SI
        MOVQ    NormArgs_x+8(R9), CX
        MOVQ    NormArgs_w(R9), DX
        MOVQ    NormArgs_dout(R9), BX
        LEAQ    (SI)(CX*4), R12
        LEAQ    NormArgs_mean(R9), R13
        F_UNIFORM(MEAN, R13)
        LEAQ    NormArgs_rstd(R9), R13
        F_UNIFORM(RSTD, R13)
        F_ZERO(S0)
        F_ZERO(S1)
        F_ZERO(S2)
        F_ZERO(S3)

nbsum:
        NLOAD(T0, T1, SI)
        NLOAD(D0, D1, BX)
        NLOAD(DN0, DN1, DX)
        F_MUL(DN0, DN0, D0)
        F_MUL(DN1, DN1, D1)
        F_ADD(S0, S0, DN0)
        F_ADD(S1, S1, DN1)
        F_SUB(T0, T0, MEAN)
        F_SUB(T1, T1, MEAN)
        F_FMA(S2, DN0, T0)
        F_FMA(S3, DN1, T1)
        NSTEP(SI)
        NSTEP(BX)
        NSTEP(DX)
        CMPQ    SI, R12
        JNE     nbsum

        F_ADD(S0, S0, S1)
        F_HSUM(S0)
        F_ADD(S2, S2, S3)
        F_HSUM(S2)
        F_SETI(N, CX)
        F_DIV(DMEAN, S0, N)
        F_MUL(DNM, S2, RSTD)
        F_DIV(DNM, DNM, N)
        MOVQ    NormArgs_x(R9), SI
        MOVQ    NormArgs_w(R9), DX
        MOVQ    NormArgs_dout(R9), BX
        MOVQ    NormArgs_dinp(R9), DI
        MOVQ    NormArgs_dw(R9), R10
        MOVQ    NormArgs_db(R9), R11

nbgrad:
        NLOAD(T0, T1, SI)
        NLOAD(D0, D1, BX)
        NLOAD(DN0, DN1, DX)
        F_SUB(T0, T0, MEAN)
        F_SUB(T1, T1, MEAN)
        F_MUL(T0, T0, RSTD)
        F_MUL(T1, T1, RSTD)
        F_MUL(DN0, DN0, D0)
        F_MUL(DN1, DN1, D1)
        F_SUB(DN0, DN0, DMEAN)
        F_SUB(DN1, DN1, DMEAN)
        F_FMS(DN0, T0, DNM)
        F_FMS(DN1, T1, DNM)
        NLOAD(A0, A1, DI)
        F_FMA(A0, DN0, RSTD)
        F_FMA(A1, DN1, RSTD)
        NSTORE(DI, A0, A1)
        NLOAD(A0, A1, R10)
        F_FMA(A0, D0, T0)
        F_FMA(A1, D1, T1)
        NSTORE(R10, A0, A1)
        NLOAD(A0, A1, R11)
        F_ADD(A0, A0, D0)
        F_ADD(A1, A1, D1)
        NSTORE(R11, A0, A1)
        NSTEP(SI)
        NSTEP(BX)
        NSTEP(DX)
        NSTEP(DI)
        NSTEP(R10)
        NSTEP(R11)
        CMPQ    SI, R12
        JNE     nbgrad
        LANE_END
        RET
