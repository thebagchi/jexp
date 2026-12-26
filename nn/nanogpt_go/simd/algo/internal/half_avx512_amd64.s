//go:build amd64 && !purego

// The AVX-512 (16 lanes) kernels of half_amd64.go: the float16 kernels of the KV
// cache (half.h, half_amd64.h), with the conversions of AVX512F.

#include "textflag.h"
#include "lanes_avx512_amd64.h"

// The kernels.
#define NAME_HDOT ·Dot4HalfAVX512Asm
#define NAME_HAXPY ·Axpy4HalfAVX512Asm
#define NAME_HENC ·EncodeHalfAVX512Asm

// The vector registers of half.h, and the X and Y parts of HS0..HS3 for F_HSUM4. dot4h
// uses HS0..HS3 and axpy4h HC0..HC3: the same registers.
#define HS0 Z0
#define HS1 Z1
#define HS2 Z2
#define HS3 Z3
#define HS0X X0
#define HS0Y Y0
#define HS1Y Y1
#define HS2Y Y2
#define HS3Y Y3
#define HC0 Z0
#define HC1 Z1
#define HC2 Z2
#define HC3 Z3
#define HV Z4
#define HA Z5
#define HB Z6
#define HC Z7
#define HD Z8

#include "half_amd64.h"
