//go:build amd64 && !purego

// The AVX2 (8 lanes) kernels of half_amd64.go: the float16 kernels of the KV cache
// (half.h, half_amd64.h), with the conversions of F16C.

#include "textflag.h"
#include "lanes_avx2_amd64.h"

// The kernels.
#define NAME_HDOT ·DotRowsHalfAVX2Asm
#define NAME_HAXPY ·AxpyRowsHalfAVX2Asm
#define NAME_HENC ·EncodeHalfAVX2Asm
#define NAME_HDEC ·DecodeHalfAVX2Asm
#define NAME_BDEC ·DecodeBF16AVX2Asm
#define NAME_FDEC ·DecodeFloat32AVX2Asm
#define NAME_FENC ·EncodeFloat32AVX2Asm

// The vector registers of half.h, and the X and Y parts of HS0..HS3 for F_HSUM4. The
// registers of o in axpyrh (LANE_STEPS128R) are Y0 and up; HP and HT come after them.
#define HS0 Y0
#define HS1 Y1
#define HS2 Y2
#define HS3 Y3
#define HS0X X0
#define HS0Y Y0
#define HS1Y Y1
#define HS2Y Y2
#define HS3Y Y3
#define HV Y4
#define HA Y5
#define HB Y6
#define HC Y7
#define HD Y8
#define HP Y9
#define HT Y10

#include "half_amd64.h"
