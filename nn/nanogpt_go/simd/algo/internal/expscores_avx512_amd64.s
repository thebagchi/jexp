//go:build amd64 && !purego

// The AVX-512 (8 float64 lanes) kernel of expscores_amd64.go: the ExpScores kernel
// (expscores.h). The Go wrapper gives rows of a multiple of 8 values.

#include "textflag.h"
#include "lanes_avx512_amd64.h"

// The kernel and the float64 lanes of a register (1 << ES_SHIFT).
#define NAME_ES ·ExpScoresAVX512Asm
#define ES_SHIFT 3

// The vector registers of expscores.h.
#define F0 Z0
#define F1 Z1
#define F2 Z2
#define F3 Z3
#define F4 Z4
#define F5 Z5
#define F6 Z6
#define F7 Z7
#define F8 Z8
#define F9 Z9
#define I3 Y3
#define I4 Y4
#define I5 Y5
#define I6 Y6
#define I7 Y7
#define FX5 X5
#define SUMX X10

#include "expscores.h"
