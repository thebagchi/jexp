//go:build amd64 && !purego

// The SSE2 AdamW kernel of adamw_amd64.go, 4 lanes a step; the step itself is in
// adamw.h. The Go wrapper gives n as a multiple of 4 and does the rest in Go.

#include "textflag.h"
#include "go_asm.h"
#include "lanes_sse_amd64.h"

// The uniform values of adamw.h (X6..X13; LANE_TMP is X14).
#define BETA1 X6
#define OMBETA1 X7
#define BETA2 X8
#define OMBETA2 X9
#define IBC2 X10
#define EPS X11
#define STEP X12
#define DECAY X13

// The varying values of adamw.h (X0..X5).
#define PARAM X0
#define GRAD X1
#define MOM1 X2
#define MOM2 X3
#define T X4
#define DEN X5

#include "adamw.h"

// AdamWSSEAsm: the AdamW step of len(a.p) values, a multiple of 4.
TEXT ·AdamWSSEAsm(SB), NOSPLIT, $0-8
        MOVQ    a+0(FP), AX
        MOVQ    AdamArgs_p(AX), DI
        MOVQ    AdamArgs_p+8(AX), CX
        MOVQ    AdamArgs_g(AX), SI
        MOVQ    AdamArgs_m(AX), DX
        MOVQ    AdamArgs_v(AX), BX
        SHRQ    $2, CX
        JZ      done
        ADDQ    $AdamArgs_u, AX
        LOAD_ADAM_UNIFORMS(AX)

loop:
        MOVUPS  (SI), GRAD
        MOVUPS  (DX), MOM1
        MOVUPS  (BX), MOM2
        MOVUPS  (DI), PARAM
        ADAMW_STEP
        MOVUPS  MOM1, (DX)
        MOVUPS  MOM2, (BX)
        MOVUPS  PARAM, (DI)
        ADDQ    $16, SI
        ADDQ    $16, DX
        ADDQ    $16, BX
        ADDQ    $16, DI
        DECQ    CX
        JNZ     loop

done:
        RET
