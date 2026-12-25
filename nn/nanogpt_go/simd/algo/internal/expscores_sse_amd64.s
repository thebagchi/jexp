//go:build amd64 && !purego

// The SSE2 (2 float64 lanes) kernel of expscores_amd64.go: the ExpScores kernel
// (expscores.h). The Go wrapper gives rows of a multiple of 2 values.

#include "textflag.h"
#include "lanes_sse_amd64.h"

// The kernel and the float64 lanes of a register (1 << ES_SHIFT).
#define NAME_ES ·ExpScoresSSEAsm
#define ES_SHIFT 1

// The vector registers of expscores.h.
#define F0 X0
#define F1 X1
#define F2 X2
#define F3 X3
#define F4 X4
#define F5 X5
#define F6 X6
#define F7 X7
#define F8 X8
#define F9 X9
#define I3 X3
#define I4 X4
#define I5 X5
#define I6 X6
#define I7 X7
#define FX5 X5
#define SUMX X10

#include "expscores.h"
