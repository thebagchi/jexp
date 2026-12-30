//go:build amd64 && !purego

// The AVX2 (8 lanes) narrow kernel of narrow_amd64.go (narrow.h, narrow_amd64.h).

#include "textflag.h"
#include "lanes_avx2_amd64.h"

// The kernel.
#define NAME_NARROW ·NarrowU16AVX2Asm

// The vector registers of narrow.h, and the X part of NACC for I_HOR.
#define NA Y0
#define NB Y1
#define NACC Y2
#define NACCX X2

#include "narrow_amd64.h"
