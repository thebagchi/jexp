//go:build amd64 && !purego

// The AVX-512 (16 lanes) kernel of qvector_amd64.go: EncodeBlocks (qencode.h).

#include "textflag.h"
#include "lanes_avx512_amd64.h"

// The kernel.
#define NAME_ENC ·EncodeBlocksAVX512Asm

// The vector registers of qencode.h.
#define EM Z0
#define EMX X0
#define ET Z1
#define ED X2
#define EIDX X3
#define EMASK X4
#define EID Z5
#define ESUM Z6
#define ESUMX X6
#define ER Z7
#define ERX X7
#define EZ X8

#include "qencode.h"
