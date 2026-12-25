//go:build amd64 && !purego

// The SSE2 (4 lanes) kernels of decode_amd64.go: the decode kernels (decode.h,
// decode_amd64.h).

#include "textflag.h"
#include "lanes_sse_amd64.h"

// The kernels.
#define NAME_D8 ·DecodeQ8SSEAsm
#define NAME_D4 ·DecodeQ4SSEAsm
#define NAME_D1 ·DecodeQ1SSEAsm

// The vector registers of decode.h.
#define DD X0
#define DV X1
#define DH X2
#define DW X3
#define DT X4
#define DZ X5

#include "decode_amd64.h"
