//go:build amd64 && !purego

// The AVX2 (8 lanes) kernels of half_amd64.go: the float16 kernels of the KV cache
// (half.h, half_amd64.h), with the conversions of F16C.

#include "textflag.h"
#include "lanes_avx2_amd64.h"

// The kernels.
#define NAME_HDOT ·Dot4HalfAVX2Asm
#define NAME_HAXPY ·Axpy4HalfAVX2Asm
#define NAME_HENC ·EncodeHalfAVX2Asm

// The vector registers of half.h, and the X and Y parts of HS0..HS3 for F_HSUM4. dot4h
// uses HS0..HS3 and axpy4h HC0..HC3: the same registers.
#define HS0 Y0
#define HS1 Y1
#define HS2 Y2
#define HS3 Y3
#define HS0X X0
#define HS0Y Y0
#define HS1Y Y1
#define HS2Y Y2
#define HS3Y Y3
#define HC0 Y0
#define HC1 Y1
#define HC2 Y2
#define HC3 Y3
#define HV Y4
#define HA Y5
#define HB Y6
#define HC Y7
#define HD Y8

#include "half_amd64.h"
