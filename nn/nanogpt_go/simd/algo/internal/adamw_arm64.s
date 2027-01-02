//go:build arm64 && !purego

// The NEON AdamW kernel of adamw_arm64.go, 4 lanes a step; the step itself is in
// adamw.h. The Go wrapper gives n as a multiple of 4 and does the rest in Go.

#include "textflag.h"
#include "go_asm.h"
#include "lanes_arm64.h"

// The uniform values of adamw.h (V16..V23).
#define BETA1 V16
#define OMBETA1 V17
#define BETA2 V18
#define OMBETA2 V19
#define IBC2 V20
#define EPS V21
#define STEP V22
#define DECAY V23

// The varying values of adamw.h (V0..V5).
#define PARAM V0
#define GRAD V1
#define MOM1 V2
#define MOM2 V3
#define T V4
#define DEN V5

#include "adamw.h"

// AdamWNEONAsm: the AdamW step of len(a.p) values, a multiple of 4.
TEXT ·AdamWNEONAsm(SB), NOSPLIT, $0-8
        MOVD    a+0(FP), R0
        MOVD    AdamArgs_p(R0), R1
        MOVD    AdamArgs_p+8(R0), R5
        MOVD    AdamArgs_g(R0), R2
        MOVD    AdamArgs_m(R0), R3
        MOVD    AdamArgs_v(R0), R4
        LSR     $2, R5, R5
        CBZ     R5, done
        ADD     $AdamArgs_u, R0, R9
        LOAD_ADAM_UNIFORMS(R9)

loop:
        VLD1.P  16(R2), [GRAD.S4]
        VLD1    (R3), [MOM1.S4]
        VLD1    (R4), [MOM2.S4]
        VLD1    (R1), [PARAM.S4]
        ADAMW_STEP
        VST1.P  [MOM1.S4], 16(R3)
        VST1.P  [MOM2.S4], 16(R4)
        VST1.P  [PARAM.S4], 16(R1)
        SUBS    $1, R5, R5
        BNE     loop

done:
        RET
