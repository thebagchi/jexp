//go:build amd64 && !purego

// The AVX-512 AdamW kernel of adamw_amd64.go, 16 lanes a step; the step itself is in
// adamw.h. The Go wrapper gives n as a multiple of 16 and does the rest with AVX2, SSE
// and Go.

#include "textflag.h"
#include "go_asm.h"
#include "lanes_avx512_amd64.h"

// The uniform values of adamw.h (Z8..Z15).
#define BETA1 Z8
#define OMBETA1 Z9
#define BETA2 Z10
#define OMBETA2 Z11
#define IBC2 Z12
#define EPS Z13
#define STEP Z14
#define DECAY Z15

// The varying values of adamw.h (Z0..Z5).
#define PARAM Z0
#define GRAD Z1
#define MOM1 Z2
#define MOM2 Z3
#define T Z4
#define DEN Z5

#include "adamw.h"

// AdamWAVX512Asm: the AdamW step of len(a.p) values, a multiple of 16.
TEXT ·AdamWAVX512Asm(SB), NOSPLIT, $0-8
        MOVQ    a+0(FP), AX
        MOVQ    AdamArgs_p(AX), DI
        MOVQ    AdamArgs_p+8(AX), CX
        MOVQ    AdamArgs_g(AX), SI
        MOVQ    AdamArgs_m(AX), DX
        MOVQ    AdamArgs_v(AX), BX
        SHRQ    $4, CX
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
        ADDQ    $64, SI
        ADDQ    $64, DX
        ADDQ    $64, BX
        ADDQ    $64, DI
        DECQ    CX
        JNZ     loop

done:
        VZEROUPPER
        RET
