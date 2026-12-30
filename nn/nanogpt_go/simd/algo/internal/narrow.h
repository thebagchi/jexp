// The step of the narrow kernel (Kernels.NarrowU16, narrow.go), one source for the amd64
// sets (the ISPC model, as half.h): narrow_amd64.h gives the lane macros (lanes_*.h), the
// registers, writes the loop, and includes this file. The neon kernel (narrow_arm64.s)
// takes the even halves of 32 bytes with one UZP1.
//
// A step reads 2*LANE_BYTES bytes of int32 values, ORs them into NACC (the test of the
// range at the end: the high 16 bits of the OR) and writes their low 16 bits, LANE_BYTES
// bytes (U16_STORE2).
//
// The names that the target gives: the pointers NS (src) and ND (dst); the vector
// registers NA and NB (the values) and NACC (the OR).

// NARROW_STEP is step s: the values s*2*LANE_BYTES bytes from NS.
#define NARROW_STEP(s)                                                            \
        F_MOV(NA, 0+(s)*2*LANE_BYTES(NS))                                         \
        F_MOV(NB, LANE_BYTES+(s)*2*LANE_BYTES(NS))                                \
        B_OR(NACC, NACC, NA)                                                      \
        B_OR(NACC, NACC, NB)                                                      \
        U16_STORE2(0+(s)*LANE_BYTES(ND), LANE_BYTES/2+(s)*LANE_BYTES(ND), NA, NB)
