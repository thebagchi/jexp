//go:build amd64 && !purego

// The AVX2 (4 float64 lanes) kernel of expscores_amd64.go: the ExpScores kernel
// (expscores.h). The Go wrapper gives rows of a multiple of 4 values.

#include "textflag.h"
#include "lanes_avx2_amd64.h"

// The kernel and the float64 lanes of a register (1 << ES_SHIFT).
#define NAME_ES ·ExpScoresAVX2Asm
#define ES_SHIFT 2

// The vector registers of expscores.h.
#define F0 Y0
#define F1 Y1
#define F2 Y2
#define F3 Y3
#define F4 Y4
#define F5 Y5
#define F6 Y6
#define F7 Y7
#define F8 Y8
#define F9 Y9
#define I3 X3
#define I4 X4
#define I5 X5
#define I6 X6
#define I7 X7
#define FX5 X5
#define SUMX X10

#include "expscores.h"
