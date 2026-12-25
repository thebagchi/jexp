//go:build amd64 && !purego

// The AVX2 (8 lanes) kernel of qvector_amd64.go: EncodeBlocks (qencode.h).

#include "textflag.h"
#include "lanes_avx2_amd64.h"

// The kernel.
#define NAME_ENC ·EncodeBlocksAVX2Asm

// The vector registers of qencode.h.
#define EM Y0
#define EMX X0
#define ET Y1
#define ED X2
#define EIDX X3
#define EMASK X4
#define EID Y5
#define ESUM Y6
#define ESUMX X6
#define ER Y7
#define ERX X7
#define EZ X8

#include "qencode.h"
