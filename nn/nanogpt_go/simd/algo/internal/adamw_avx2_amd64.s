//go:build amd64 && !purego

// The AVX2 AdamW kernel of adamw_amd64.go, 8 lanes a step; the step itself is in
// adamw.h. The Go wrapper gives n as a multiple of 8 and does the rest with SSE and Go.

#include "textflag.h"
#include "go_asm.h"
#include "lanes_avx2_amd64.h"

// The uniform values of adamw.h (Y8..Y15).
#define BETA1 Y8
#define OMBETA1 Y9
#define BETA2 Y10
#define OMBETA2 Y11
#define IBC2 Y12
#define EPS Y13
#define STEP Y14
#define DECAY Y15

// The varying values of adamw.h (Y0..Y5).
#define PARAM Y0
#define GRAD Y1
#define MOM1 Y2
#define MOM2 Y3
#define T Y4
#define DEN Y5

#include "adamw.h"

// AdamWAVX2Asm: the AdamW step of len(a.p) values, a multiple of 8.
TEXT ·AdamWAVX2Asm(SB), NOSPLIT, $0-8
        MOVQ    a+0(FP), AX
        MOVQ    AdamArgs_p(AX), DI
        MOVQ    AdamArgs_p+8(AX), CX
        MOVQ    AdamArgs_g(AX), SI
        MOVQ    AdamArgs_m(AX), DX
        MOVQ    AdamArgs_v(AX), BX
        SHRQ    $3, CX
        JZ      done
        ADDQ    $AdamArgs_u, AX
        LOAD_ADAM_UNIFORMS(AX)

loop:
        VMOVUPS (SI), GRAD
        VMOVUPS (DX), MOM1
        VMOVUPS (BX), MOM2
        VMOVUPS (DI), PARAM
        ADAMW_STEP
        VMOVUPS MOM1, (DX)
        VMOVUPS MOM2, (BX)
        VMOVUPS PARAM, (DI)
        ADDQ    $32, SI
        ADDQ    $32, DX
        ADDQ    $32, BX
        ADDQ    $32, DI
        DECQ    CX
        JNZ     loop

done:
        VZEROUPPER
        RET
