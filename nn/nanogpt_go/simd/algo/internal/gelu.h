// The GELU of the SIMD kernel sets, one source for all targets (the ISPC model):
// gelu_arm64.s (NEON, 4 lanes), gelu_avx512_amd64.s (AVX-512, 16 lanes),
// gelu_avx2_amd64.s (AVX2, 8 lanes) and gelu_sse_amd64.s (SSE2, 4 lanes) include this
// file. Each target gives:
//   - the lane macros F_* and I_* (lanes_arm64.h, lanes_avx512_amd64.h,
//     lanes_avx2_amd64.h, lanes_sse_amd64.h);
//   - UNIFORM_DATA(t, i, bits) and UNIFORM_BYTES: the layout of constant i in geluc<>;
//   - the names of the uniform constants (ONE .. MHALF) and of the varying values
//     (X .. E), as registers or memory operands.
//
// The varying values share registers; the names on one register are not live at the
// same time:
//
//   register  names
//   0         X
//   1         Z, TN, CDF
//   2         DEN, P23, PDF, OUT
//   3         T, H
//   4         T2, G
//   5         POLY
//   6         W
//   7         N
//   8         RR, DOUT
//   9         EA, DINP
//   10        EB
//   11        EC
//   12        E
//
// GELU_CDF is written for a short chain of dependent instructions: the CPU then runs
// the steps of several values at the same time. The two polynomials use the Estrin
// scheme, the constants are folded (1/sqrt(2) into ERFP, 1/2 into A1..A5), exp rounds
// once to the nearest integer and subtracts n*ln(2) in one step, and 2^n multiplies
// the erfc part before exp(r) is ready.

// The index of each uniform constant in geluc<>.
#define U_ONE         0
#define U_ERFP        1
#define U_A1          2
#define U_A2          3
#define U_A3          4
#define U_A4          5
#define U_A5          6
#define U_EXPMIN      7
#define U_LOG2E       8
#define U_LN2         9
#define U_P0          10
#define U_P1          11
#define U_P2          12
#define U_P3          13
#define U_P4          14
#define U_P5          15
#define U_BIAS        16
#define U_INVSQRT2PI  17
#define U_MHALF       18
#define U_COUNT       19

// The memory operand of uniform constant i.
#define UNIFORM(i)    geluc<>+(i)*UNIFORM_BYTES(SB)

// GELU_TABLE writes geluc<>: erfc of Abramowitz-Stegun 7.1.26 for z = |x|/sqrt(2)
// (ERFP/sqrt(2) and A1/2 .. A5/2, so that the polynomial gives erfc(z)/2 from |x|) and
// exp of Cephes (EXPMIN .. BIAS). A line break ends a statement, also in a macro.
#define GELU_TABLE                                                                              \
        UNIFORM_DATA(geluc, U_ONE,        $0x3f800000)   /* 1                                */ \
        UNIFORM_DATA(geluc, U_ERFP,       $0x3e6d3388)   /* 0.3275911 / sqrt(2)              */ \
        UNIFORM_DATA(geluc, U_A1,         $0x3e027906)   /* 0.254829592 / 2                  */ \
        UNIFORM_DATA(geluc, U_A2,         $0xbe11a98e)   /* -0.284496736 / 2                 */ \
        UNIFORM_DATA(geluc, U_A3,         $0x3f35f0e3)   /* 1.421413741 / 2                  */ \
        UNIFORM_DATA(geluc, U_A4,         $0xbf3a00e3)   /* -1.453152027 / 2                 */ \
        UNIFORM_DATA(geluc, U_A5,         $0x3f07dc22)   /* 1.061405429 / 2                  */ \
        UNIFORM_DATA(geluc, U_EXPMIN,     $0xc2aeac4f)   /* -87.33655: exp(x) = 0 below      */ \
        UNIFORM_DATA(geluc, U_LOG2E,      $0x3fb8aa3b)   /* 1 / ln(2)                        */ \
        UNIFORM_DATA(geluc, U_LN2,        $0x3f317218)   /* ln(2)                            */ \
        UNIFORM_DATA(geluc, U_P0,         $0x39506967)   /* 1.9875691500e-4                  */ \
        UNIFORM_DATA(geluc, U_P1,         $0x3ab743ce)   /* 1.3981999507e-3                  */ \
        UNIFORM_DATA(geluc, U_P2,         $0x3c088908)   /* 8.3334519073e-3                  */ \
        UNIFORM_DATA(geluc, U_P3,         $0x3d2aa9c1)   /* 4.1665795894e-2                  */ \
        UNIFORM_DATA(geluc, U_P4,         $0x3e2aaaaa)   /* 1.6666665459e-1                  */ \
        UNIFORM_DATA(geluc, U_P5,         $0x3f000000)   /* 0.5                              */ \
        UNIFORM_DATA(geluc, U_BIAS,       $0x0000007f)   /* 127 (int32): the exponent bias   */ \
        UNIFORM_DATA(geluc, U_INVSQRT2PI, $0x3ecc422a)   /* 1 / sqrt(2 * pi)                 */ \
        UNIFORM_DATA(geluc, U_MHALF,      $0xbf000000)   /* -0.5                             */ \
        GLOBL geluc<>(SB), RODATA|NOPTR, $(U_COUNT*UNIFORM_BYTES)

// GELU_CDF sets CDF = Phi(X) in all lanes of X, and E and N so that exp(-X*X/2) =
// E * N (N is 2^n as float32 bits). With z = |x|/sqrt(2), Phi(-|x|) = erfc(z)/2 and
// erfc(z) = poly(t) * exp(-z*z), t = 1/(1 + ERFP*z).
#define GELU_CDF                                                                       \
        F_ABS(Z, X)                   /* z    = |x|                                 */ \
        F_MADD(DEN, Z, ERFP, ONE)     /* den  = 1 + ERFP*|x|                        */ \
        F_MUL(W, X, MHALF)            /* w    = -x/2                                */ \
        F_DIV(T, ONE, DEN)            /* t    = 1 / den                             */ \
        F_MUL(W, W, X)                /* w    = -x*x/2                              */ \
        F_MAX(W, W, EXPMIN)           /* w    = max(w, EXPMIN)                      */ \
        F_MUL(N, W, LOG2E)            /* n    = w / ln(2)                           */ \
        F_ROUND(N, N)                 /* n    = round(n): exp(w) = 2^n * exp(r)     */ \
        F_FMS(W, N, LN2)              /* r    = w - n*ln(2)                         */ \
        F_MUL(T2, T, T)               /* t2   = t*t                                 */ \
        F_MADD(POLY, T, A2, A1)       /* poly = A1 + t*A2                           */ \
        F_MADD(P23, T, A4, A3)        /* p23  = A3 + t*A4                           */ \
        F_MUL(RR, W, W)               /* r2   = r*r                                 */ \
        F_MADD(EA, W, P4, P5)         /* ea   = P5 + r*P4                           */ \
        F_MADD(EB, W, P2, P3)         /* eb   = P3 + r*P2                           */ \
        F_MADD(EC, W, P0, P1)         /* ec   = P1 + r*P0                           */ \
        F_FMA(P23, T2, A5)            /* p23  = A3 + t*A4 + t2*A5                   */ \
        F_TOINT(N, N)                 /* n    = int32(n)                            */ \
        F_FMA(EB, RR, EC)             /* eb   = P3 + r*P2 + r2*(P1 + r*P0)          */ \
        F_FMA(POLY, T2, P23)          /* poly = A1 + t*A2 + ... + t^4*A5            */ \
        I_ADD(N, N, BIAS)             /* n    = n + 127                             */ \
        F_FMA(EA, RR, EB)             /* ea   = P5 + r*P4 + ... + r^5*P0            */ \
        I_SHL(N, N, 23)               /* n    = 2^n as float32 bits                 */ \
        F_ADD(E, W, ONE)              /* e    = 1 + r                               */ \
        F_MUL(TN, T, N)               /* tn   = t * 2^n                             */ \
        F_FMA(E, EA, RR)              /* e    = 1 + r + r2*ea = exp(r)              */ \
        F_MUL(POLY, POLY, TN)         /* poly = t*poly * 2^n                        */ \
        F_MUL(H, POLY, E)             /* h    = erfc(z)/2 = Phi(-|x|)               */ \
        F_SUB(G, ONE, H)              /* g    = 1 - h = Phi(|x|)                    */ \
        F_SIGNMASK(CDF, X)            /* m    = x < 0                               */ \
        F_SELECT(CDF, H, G)           /* cdf  = x < 0 ? h : g                       */
