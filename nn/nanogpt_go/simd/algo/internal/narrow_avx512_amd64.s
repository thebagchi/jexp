//go:build amd64 && !purego

// The AVX-512 (16 lanes) narrow kernel of narrow_amd64.go (narrow.h, narrow_amd64.h).

#include "textflag.h"
#include "lanes_avx512_amd64.h"

// The kernel.
#define NAME_NARROW ·NarrowU16AVX512Asm

// The vector registers of narrow.h, and the X part of NACC for I_HOR.
#define NA Z0
#define NB Z1
#define NACC Z2
#define NACCX X2

#include "narrow_amd64.h"
