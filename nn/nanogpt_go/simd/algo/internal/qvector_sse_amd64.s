//go:build amd64 && !purego

// The SSE2 (4 lanes) kernel of qvector_amd64.go: EncodeBlocks (qencode.h).

#include "textflag.h"
#include "lanes_sse_amd64.h"

// The kernel.
#define NAME_ENC ·EncodeBlocksSSEAsm

// The vector registers of qencode.h.
#define EM X0
#define EMX X0
#define ET X1
#define ED X2
#define EIDX X3
#define EMASK X4
#define EID X5
#define ESUM X6
#define ESUMX X6
#define ER X7
#define ERX X7
#define EZ X8

#include "qencode.h"
