//go:build amd64 && !purego

// The SSE2 (4 lanes) narrow kernel of narrow_amd64.go (narrow.h, narrow_amd64.h).

#include "textflag.h"
#include "lanes_sse_amd64.h"

// The kernel.
#define NAME_NARROW ·NarrowU16SSEAsm

// The vector registers of narrow.h, and the X part of NACC for I_HOR.
#define NA X0
#define NB X1
#define NACC X2
#define NACCX X2

#include "narrow_amd64.h"
