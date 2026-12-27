//go:build amd64 && !purego

// The SSE2 (4 lanes) kernel of kvq8_amd64.go: the Q8 values of the KV cache (kvq8.h,
// kvq8_amd64.h).

#include "textflag.h"
#include "lanes_sse_amd64.h"

// The kernel.
#define NAME_QAXPY ·AxpyRowsQ8SSEAsm

// The vector registers of kvq8.h and kvq8_amd64.h; the registers of o (LANE_STEPS128R)
// come before them.
#define QP X8
#define QT X9
#define QS X10

#include "kvq8_amd64.h"
