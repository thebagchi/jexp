//go:build amd64 && !purego

// The AVX-512 kernels of qdot_amd64.go: the integer dot4 kernels (qdot.h) with Y
// registers (the blocks are 32 bytes), 2 parts of 16 bytes in a register. A byte product
// is VPDPBUSD (AVX512VNNI): w + 128 times x (I8_DOT, then QFIX8 or QFIX1) or the 4 bits
// of Q4 times x (U8_DOT); the float part is in X registers.

#include "textflag.h"
#include "go_asm.h"

#define LANES_Y

#include "lanes_avx512_amd64.h"

// The kernels.
#define NAME_P8 ·Dot4IntQ8PackedAVX512Asm
#define NAME_P4 ·Dot4IntQ4PackedAVX512Asm
#define NAME_I8 ·Dot4IntQ8AVX512Asm
#define NAME_I4 ·Dot4IntQ4AVX512Asm
#define NAME_I1 ·Dot4IntQ1AVX512Asm
#define NAME_R1 ·Dot4RowsQ1AVX512Asm

// The vector registers of qdot.h.
#define QACC X0
#define QI0 Y1
#define QI0X X1
#define QI1 Y2
#define QI2 Y3
#define QI3 Y4
#define QW Y5
#define QX Y6
#define QH Y7
#define QS X8
#define QD X9
#define QC X10
#define QT X15

#include "qdot.h"
