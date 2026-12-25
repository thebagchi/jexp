//go:build amd64 && !purego

// The AVX2 (8 lanes) kernels of decode_amd64.go: the decode kernels (decode.h,
// decode_amd64.h).

#include "textflag.h"
#include "lanes_avx2_amd64.h"

// The kernels.
#define NAME_D8 ·DecodeQ8AVX2Asm
#define NAME_D4 ·DecodeQ4AVX2Asm
#define NAME_D1 ·DecodeQ1AVX2Asm

// The vector registers of decode.h.
#define DD Y0
#define DV Y1
#define DH Y2
#define DW Y3
#define DT Y4
#define DZ Y5

#include "decode_amd64.h"
