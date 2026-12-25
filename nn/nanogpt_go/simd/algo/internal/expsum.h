// The exp of the softmax kernels (ExpSum), one source for all targets (the ISPC model):
// softmax_arm64.s (NEON, 4 lanes), softmax_avx512_amd64.s (AVX-512, 16 lanes),
// softmax_avx2_amd64.s (AVX2, 8 lanes) and softmax_sse_amd64.s (SSE2, 4 lanes) include
// this file. Each target gives:
//   - the lane macros F_* and I_* (lanes_arm64.h, lanes_avx512_amd64.h,
//     lanes_avx2_amd64.h, lanes_sse_amd64.h);
//   - UNIFORM_DATA(t, i, bits) and UNIFORM_BYTES: the layout of constant i in expc<>;
//   - the names of the uniform constants (EXPMIN .. BIAS) and of the factors M and SCALE,
//     as registers or memory operands;
//   - the names of the varying values W, N, PA, PB, RR and E (registers).
//
// The method is that of Expf (mathf.go): n = round(w / ln(2)), r = w - n*ln(2) in two
// steps (LN2HI, LN2LO), a polynomial of degree 5 for e^r, and 2^n as float32 bits. The
// argument is at least EXPMIN, so 2^n is a normal float32.

// The index of each constant in expc<>.
#define U_EXPMIN 0
#define U_LOG2E 1
#define U_LN2HI 2
#define U_LN2LO 3
#define U_P0 4
#define U_P1 5
#define U_P2 6
#define U_P3 7
#define U_P4 8
#define U_P5 9
#define U_ONE 10
#define U_BIAS 11
#define U_COUNT 12

// EXPSUM_TABLE writes expc<>, with the layout of the target (UNIFORM_DATA). A line break
// ends a statement, also in a macro.
#define EXPSUM_TABLE                                                                       \
        UNIFORM_DATA(expc, U_EXPMIN, $0xc2aeac4f) /* -87.33654: e^x is not normal below */ \
        UNIFORM_DATA(expc, U_LOG2E,  $0x3fb8aa3b) /* 1/ln(2)                            */ \
        UNIFORM_DATA(expc, U_LN2HI,  $0x3f318000) /* 0.693359375: the high part of ln 2 */ \
        UNIFORM_DATA(expc, U_LN2LO,  $0xb95e8083) /* -2.12194440e-4: ln(2) - LN2HI      */ \
        UNIFORM_DATA(expc, U_P0,     $0x39506967) /* 1.9875691500e-4                    */ \
        UNIFORM_DATA(expc, U_P1,     $0x3ab743ce) /* 1.3981999507e-3                    */ \
        UNIFORM_DATA(expc, U_P2,     $0x3c088908) /* 8.3334519073e-3                    */ \
        UNIFORM_DATA(expc, U_P3,     $0x3d2aa9c1) /* 4.1665795894e-2                    */ \
        UNIFORM_DATA(expc, U_P4,     $0x3e2aaaaa) /* 1.6666665459e-1                    */ \
        UNIFORM_DATA(expc, U_P5,     $0x3f000000) /* 0.5                                */ \
        UNIFORM_DATA(expc, U_ONE,    $0x3f800000) /* 1                                  */ \
        UNIFORM_DATA(expc, U_BIAS,   $0x0000007f) /* 127 (int32): the exponent bias     */ \
        GLOBL expc<>(SB), RODATA|NOPTR, $(U_COUNT*UNIFORM_BYTES)

// EXPSUM_STEP sets E = e^(SCALE*(W - M)) in all lanes of W, for W <= M and SCALE > 0. It
// changes W, N, PA, PB and RR.
#define EXPSUM_STEP           \
        F_SUB(W, W, M)        \
        F_MUL(W, W, SCALE)    \
        F_MAX(W, W, EXPMIN)   \
        F_MUL(N, W, LOG2E)    \
        F_ROUND(N, N)         \
        F_FMS(W, N, LN2HI)    \
        F_FMS(W, N, LN2LO)    \
        F_MADD(PA, W, P0, P1) \
        F_MADD(PB, PA, W, P2) \
        F_MADD(PA, PB, W, P3) \
        F_MADD(PB, PA, W, P4) \
        F_MADD(PA, PB, W, P5) \
        F_MUL(RR, W, W)       \
        F_ADD(E, W, ONE)      \
        F_FMA(E, PA, RR)      \
        F_TOINT(N, N)         \
        I_ADD(N, N, BIAS)     \
        I_SHL(N, N, 23)       \
        F_MUL(E, E, N)
