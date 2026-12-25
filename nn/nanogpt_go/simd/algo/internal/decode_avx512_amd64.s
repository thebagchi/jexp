//go:build amd64 && !purego

// The AVX-512 (16 lanes) kernels of decode_amd64.go: the decode kernels (decode.h,
// decode_amd64.h).

#include "textflag.h"
#include "lanes_avx512_amd64.h"

// The kernels.
#define NAME_D8 ·DecodeQ8AVX512Asm
#define NAME_D4 ·DecodeQ4AVX512Asm
#define NAME_D1 ·DecodeQ1AVX512Asm

// The vector registers of decode.h.
#define DD Z0
#define DV Z1
#define DH Z2
#define DW Z3
#define DT Z4
#define DZ Z5

#include "decode_amd64.h"
