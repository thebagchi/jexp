//go:build amd64 && !purego

// The SSE2 (4 lanes) kernels of half_amd64.go: the float16 kernels of the KV cache
// (half.h, half_amd64.h), with the lane algorithms of HalfFloat and FloatHalf.

#include "textflag.h"
#include "lanes_sse_amd64.h"

// The kernels.
#define NAME_HDOT ·Dot4HalfSSEAsm
#define NAME_HAXPY ·Axpy4HalfSSEAsm
#define NAME_HENC ·EncodeHalfSSEAsm

// The vector registers of half.h, and the X and Y parts of HS0..HS3 for F_HSUM4. dot4h
// uses HS0..HS3 and axpy4h HC0..HC3: the same registers.
#define HS0 X0
#define HS1 X1
#define HS2 X2
#define HS3 X3
#define HS0X X0
#define HS0Y Y0
#define HS1Y Y1
#define HS2Y Y2
#define HS3Y Y3
#define HC0 X0
#define HC1 X1
#define HC2 X2
#define HC3 X3
#define HV X4
#define HA X5
#define HB X6
#define HC X7
#define HD X8

#include "half_amd64.h"
