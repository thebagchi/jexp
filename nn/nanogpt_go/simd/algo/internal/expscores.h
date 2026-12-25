// The ExpScores kernels of the amd64 sets (Kernels.ExpScores): p = e^(l/temp - top) and
// the sum of p in the order of j, with the operations of math.Exp of Go on amd64
// (math/exp_amd64.s, archExp) in the same order, thus the same bits. One source for all
// targets (the ISPC model, as decode.h): expscores_avx512_amd64.s, expscores_avx2_amd64.s
// and expscores_sse_amd64.s give the lane macros (lanes_*_amd64.h), the name of the
// kernel (NAME_ES), ES_SHIFT (log2 of the float64 lanes of a register) and the vector
// registers, then include this file.
//
// archExp has two paths: with FMA (useFMA: the CPU has AVX and FMA) and without. The
// macros D_FMS and D_MADD are fused for AVX2 and AVX-512 (the FMA path) and round twice
// for SSE2 (the path without FMA); the Go wrappers use the SSE2 kernel only if math.Exp
// also takes the path without FMA.
//
// func NAME_ES(p []float64, l []float32, temp, top float64) float64
//
// len(p) is a multiple of the lanes, not 0, and len(l) the same. The argument x = l/temp -
// top is at most 0 (top is at least each l/temp), thus archExp never overflows. Its
// branches are lane selects: the exponent k + 1023 of the result at most 0 (a subnormal
// result: two factors, 2^(k+1022) and 2^-1022), less than -52 (0), NaN (x), and l = -Inf
// (0, as ExpScoresGo). The sum adds the lanes in order (D_SUM), as a loop in Go.
//
// The registers: DI p, SI l, CX the steps. The vector registers: the target defines
// F0 .. F9 (the float64 registers), I3 .. I7 (the int32 values on registers 3 .. 7: the
// low half for AVX2 and SSE2, the low 256 bits for AVX-512), FX5 (the X name of F5) and
// SUMX (X10, the sum). The names on one register are not live at the same time:
//
//   register  names
//   0         V (l/temp)
//   1         X (x)
//   2         T (the Taylor sums, then the result)
//   3         KI (k), KP (the result is not 0)
//   4         K (float64 k), E (k + 1023), FA (the first factor)
//   5         R (the reduced x), C, FB (the second factor), RES
//   6         U, E2, KM, N
//   7         Y, E1, M
//   8         TEMP
//   9         TOP

// The names on the registers of the target.
#define V F0
#define X F1
#define T F2
#define KI I3
#define KP I3
#define K F4
#define E I4
#define FA F4
#define R F5
#define C I5
#define FB F5
#define RES F5
#define RESX FX5
#define U F6
#define E2 I6
#define KM F6
#define N F6
#define Y F7
#define E1 I7
#define M F7
#define TEMP F8
#define TOP F9

// The constants of archExp (float64) and of the exponent (int32), in esc<>.
#define U_LOG2E 0
#define U_LN2U 1
#define U_LN2L 2
#define U_SIXTEENTH 3
#define U_C64 4
#define U_C56 5
#define U_C48 6
#define U_C40 7
#define U_C32 8
#define U_C24 9
#define U_HALF 10
#define U_ONE 11
#define U_TWO 12
#define U_NEGINF 13
#define U_I0 14
#define U_I1 15
#define U_I1022 16
#define U_I1023 17
#define U_IM53 18

DUNIFORM_DATA(esc, U_LOG2E, $1.4426950408889634073599246810018920)
DUNIFORM_DATA(esc, U_LN2U, $0.69314718055966295651160180568695068359375)
DUNIFORM_DATA(esc, U_LN2L, $0.28235290563031577122588448175013436025525412068e-12)
DUNIFORM_DATA(esc, U_SIXTEENTH, $0.0625)
DUNIFORM_DATA(esc, U_C64, $2.4801587301587301587e-5)
DUNIFORM_DATA(esc, U_C56, $1.9841269841269841270e-4)
DUNIFORM_DATA(esc, U_C48, $1.3888888888888888889e-3)
DUNIFORM_DATA(esc, U_C40, $8.3333333333333333333e-3)
DUNIFORM_DATA(esc, U_C32, $4.1666666666666666667e-2)
DUNIFORM_DATA(esc, U_C24, $1.6666666666666666667e-1)
DUNIFORM_DATA(esc, U_HALF, $0.5)
DUNIFORM_DATA(esc, U_ONE, $1.0)
DUNIFORM_DATA(esc, U_TWO, $2.0)
DUNIFORM_DATA(esc, U_NEGINF, $0xfff0000000000000)
UNIFORM_DATA(esc, U_I0, $0)
UNIFORM_DATA(esc, U_I1, $1)
UNIFORM_DATA(esc, U_I1022, $1022)
UNIFORM_DATA(esc, U_I1023, $1023)
UNIFORM_DATA(esc, U_IM53, $-53)
GLOBL esc<>(SB), RODATA|NOPTR, $(19*UNIFORM_BYTES)

// The memory operand of constant i of esc<>.
#define ESU(i) esc<>+(i)*UNIFORM_BYTES(SB)

TEXT NAME_ES(SB), NOSPLIT, $0-72
        MOVQ    p_base+0(FP), DI
        MOVQ    p_len+8(FP), CX
        MOVQ    l_base+24(FP), SI
        SHRQ    $(ES_SHIFT), CX
        D_UNIFORM(TEMP, temp+48(FP))
        D_UNIFORM(TOP, top+56(FP))
        F_ZERO(SUMX)

esloop:
        // x = float64(l)/temp - top; k = int32(Log2e*x), rounded; K = float64(k)
        D_LOADF(V, 0(SI))
        D_DIV(V, V, TEMP)
        D_SUB(X, V, TOP)
        D_MUL(T, X, ESU(U_LOG2E))
        D_TOI(KI, T)
        D_FROMI(K, KI)

        // r = (x - k*Ln2U - k*Ln2L) / 16
        F_MOV(R, X)
        D_FMS(R, K, ESU(U_LN2U))
        D_FMS(R, K, ESU(U_LN2L))
        D_MUL(R, R, ESU(U_SIXTEENTH))

        // the Taylor series: t = ((((((c64*r + c56)*r + c48)*r + c40)*r + c32)*r + c24)*r
        // + 1/2)*r + 1; y = r*t
        D_MADD(T, R, ESU(U_C64), ESU(U_C56))
        D_MADD(U, T, R, ESU(U_C48))
        D_MADD(T, U, R, ESU(U_C40))
        D_MADD(U, T, R, ESU(U_C32))
        D_MADD(T, U, R, ESU(U_C24))
        D_MADD(U, T, R, ESU(U_HALF))
        D_MADD(T, U, R, ESU(U_ONE))
        D_MUL(Y, R, T)

        // 4 squarings of e^(r): y = y*(y + 2), 3 times, then t = y*(y + 2) + 1
        D_ADD(U, Y, ESU(U_TWO))
        D_MUL(Y, Y, U)
        D_ADD(U, Y, ESU(U_TWO))
        D_MUL(Y, Y, U)
        D_ADD(U, Y, ESU(U_TWO))
        D_MUL(Y, Y, U)
        D_ADD(U, Y, ESU(U_TWO))
        D_MADD(T, Y, U, ESU(U_ONE))

        // t * 2^k: e = k + 1023; e > 0: t * 2^e (bits e << 52) * 1; -53 < e <= 0: t *
        // 2^(e+1022) * 2^-1022 (bits 1 << 52); else 0
        I_ADD(E, KI, ESU(U_I1023))
        I_GT(C, E, ESU(U_I0))
        B_AND(C, C, ESU(U_I1022))
        I_ADD(E2, C, ESU(U_I1))
        I_ADD(E1, E, ESU(U_I1022))
        I_SUB(E1, E1, C)
        I_GT(KP, E, ESU(U_IM53))
        D_EXP52(FA, E1)
        D_EXP52(FB, E2)
        D_MUL(T, T, FA)
        D_MUL(T, T, FB)
        D_MASKI(KM, KP)
        B_AND(T, T, KM)

        // NaN gives x; l = -Inf gives 0
        D_EQ(M, X, X)
        F_SELECT(M, T, X)
        D_EQ(N, V, ESU(U_NEGINF))
        B_ANDNOT(RES, N, M)
        F_MOV(0(DI), RES)

        // the sum in the order of the values
        D_SUM(SUMX, RES, RESX)
        ADDQ    $(LANE_BYTES/2), SI
        ADDQ    $(LANE_BYTES), DI
        DECQ    CX
        JNZ     esloop

        D_STORE1(ret+64(FP), SUMX)
        LANE_END
        RET
