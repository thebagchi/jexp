//go:build amd64 && !purego

// The AVX-512 (16 lanes) kernels of half_amd64.go: the float16 kernels of the KV
// cache (half.h, half_amd64.h), with the conversions of AVX512F.

#include "textflag.h"
#include "lanes_avx512_amd64.h"

// The kernels.
#define NAME_HDOT ·DotRowsHalfAVX512Asm
#define NAME_HAXPY ·AxpyRowsHalfAVX512Asm
#define NAME_HENC ·EncodeHalfAVX512Asm
#define NAME_HDEC ·DecodeHalfAVX512Asm
#define NAME_BDEC ·DecodeBF16AVX512Asm
#define NAME_FDEC ·DecodeFloat32AVX512Asm
#define NAME_FENC ·EncodeFloat32AVX512Asm

// The vector registers of half.h, and the X and Y parts of HS0..HS3 for F_HSUM4. The
// registers of o in axpyrh (LANE_STEPS128R) are Z0 and up; HP and HT come after them.
#define HS0 Z0
#define HS1 Z1
#define HS2 Z2
#define HS3 Z3
#define HS0X X0
#define HS0Y Y0
#define HS1Y Y1
#define HS2Y Y2
#define HS3Y Y3
#define HV Z4
#define HA Z5
#define HB Z6
#define HC Z7
#define HD Z8
#define HP Z9
#define HT Z10

#include "half_amd64.h"
