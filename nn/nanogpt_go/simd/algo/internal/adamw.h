// The AdamW step of the SIMD kernel sets, one source for all targets (the ISPC model, as
// gelu.h): adamw_arm64.s (NEON, 4 lanes), adamw_avx512_amd64.s (AVX-512, 16 lanes),
// adamw_avx2_amd64.s (AVX2, 8 lanes) and adamw_sse_amd64.s (SSE2, 4 lanes) include this
// file. Each target gives the lane macros F_* and the register names of the uniform
// values (BETA1 .. DECAY, from AdamArgs.u) and of the varying values (PARAM .. DEN).

// The offsets of the fields of AdamArgs (adamw.go).
#define ADAM_P        0
#define ADAM_N        8
#define ADAM_G        24
#define ADAM_M        48
#define ADAM_V        72
#define ADAM_U        96

// LOAD_ADAM_UNIFORMS loads AdamArgs.u at r into the uniform registers, in the order of
// AdamB1 .. AdamDecay. It changes r.
#define LOAD_ADAM_UNIFORMS(r) \
        F_UNIFORM(BETA1, r)   \
        F_UNIFORM(OMBETA1, r) \
        F_UNIFORM(BETA2, r)   \
        F_UNIFORM(OMBETA2, r) \
        F_UNIFORM(IBC2, r)    \
        F_UNIFORM(EPS, r)     \
        F_UNIFORM(STEP, r)    \
        F_UNIFORM(DECAY, r)

// ADAMW_STEP does the AdamW step of AdamWGo in all lanes of PARAM, GRAD, MOM1 (m) and
// MOM2 (v); the caller loads them and stores PARAM, MOM1 and MOM2.
#define ADAMW_STEP                                                                     \
        F_MUL(MOM1, MOM1, BETA1)      /* m     = beta1*m                            */ \
        F_FMA(MOM1, GRAD, OMBETA1)    /* m    += (1 - beta1)*g                      */ \
        F_MUL(T, GRAD, OMBETA2)       /* t     = (1 - beta2)*g                      */ \
        F_MUL(MOM2, MOM2, BETA2)      /* v     = beta2*v                            */ \
        F_FMA(MOM2, T, GRAD)          /* v    += (1 - beta2)*g*g                    */ \
        F_SQRT(T, MOM2)               /* t     = sqrt(v)                            */ \
        F_MADD(DEN, T, IBC2, EPS)     /* den   = sqrt(v)/sqrt(bc2) + eps            */ \
        F_DIV(T, MOM1, DEN)           /* t     = m/den                              */ \
        F_MUL(PARAM, PARAM, DECAY)    /* p     = p*(1 - lr*wd)                      */ \
        F_FMS(PARAM, T, STEP)         /* p    -= lr/bc1 * m/den                     */
