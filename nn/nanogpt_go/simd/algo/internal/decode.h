// The steps of the decode kernels (Kernels.DecodeRow): y = d times the values of
// len(scales) blocks of q, as DecodeQ8, DecodeQ4 and DecodeQ1 (quant.go). One source for
// all targets (the ISPC model, as adamw.h): decode_amd64.h (the avx512, avx2 and sse
// kernels) and decode_arm64.s (the neon Q1 kernel) give the lane macros (lanes_*.h), the
// registers and the constants, write the loops, and include this file. The neon Q8 and Q4
// kernels (quant_arm64.s) do 16 bytes a step, which is faster there.
//
// A value is one multiplication d * float32(v) (Q8, Q4), or d with the sign bit flipped
// where the bit is 0 (Q1), as in the Go code: the same bits in each set. A step does
// LANE_BYTES/4 values.
//
// The names that the target gives: DY the pointer to y, DQ the pointer to q; the vector
// registers DD d in all lanes, DV and DH the values of a step, DW the 32 bits of a Q1 part
// in all lanes, DT the values of a Q1 step, DZ zero, with DVF, DHF and DTF the names of DV,
// DH and DT for F_STORE; the int32 constants DC15 (15), DC8 (8) and DSIGN (the sign bit),
// and DBIT(s), the memory operand of the bits of the lanes of step s of a Q1 part (1 << i
// in lane i).

// The int32 constants of decc<>, in this order: the sign bit, 15 and 8. The target gives
// DSIGN, DC15 and DC8 from them (a memory operand, or a register that it loads).
#define U_DSIGN 0
#define U_D15 1
#define U_D8 2

UNIFORM_DATA(decc, U_DSIGN, $0x80000000)
UNIFORM_DATA(decc, U_D15, $0x0000000f)
UNIFORM_DATA(decc, U_D8, $0x00000008)
GLOBL decc<>(SB), RODATA|NOPTR, $(3*UNIFORM_BYTES)

// The bit of lane i of a Q1 part (32 values): 1 << i.
DATA decb<>+0(SB)/8, $0x0000000200000001
DATA decb<>+8(SB)/8, $0x0000000800000004
DATA decb<>+16(SB)/8, $0x0000002000000010
DATA decb<>+24(SB)/8, $0x0000008000000040
DATA decb<>+32(SB)/8, $0x0000020000000100
DATA decb<>+40(SB)/8, $0x0000080000000400
DATA decb<>+48(SB)/8, $0x0000200000001000
DATA decb<>+56(SB)/8, $0x0000800000004000
DATA decb<>+64(SB)/8, $0x0002000000010000
DATA decb<>+72(SB)/8, $0x0008000000040000
DATA decb<>+80(SB)/8, $0x0020000000100000
DATA decb<>+88(SB)/8, $0x0080000000400000
DATA decb<>+96(SB)/8, $0x0200000001000000
DATA decb<>+104(SB)/8, $0x0800000004000000
DATA decb<>+112(SB)/8, $0x2000000010000000
DATA decb<>+120(SB)/8, $0x8000000040000000
GLOBL decb<>(SB), RODATA|NOPTR, $128

// DSTORE writes the int32 lanes v times d to y at the offset o; v changes. vf is the name
// of v for F_STORE.
#define DSTORE(v, vf, o)      \
        I_TOF(v, v)           \
        F_MUL(v, v, DD)       \
        F_STORE(o(DY), v, vf)

// D8_STEP is step s of a Q8 block.
#define D8_STEP(s)                            \
        I_LOADB(DV, 0+(s)*(LANE_BYTES/4)(DQ)) \
        DSTORE(DV, DVF, 0+(s)*LANE_BYTES)

// D4_STEP is step s of a Q4 block: the low 4 bits of the bytes are the values of step s,
// the high 4 bits the values of step s of the second half (16 values on).
#define D4_STEP(s)                             \
        I_LOADBU(DV, 0+(s)*(LANE_BYTES/4)(DQ)) \
        I_SAR(DH, DV, 4)                       \
        B_AND(DV, DV, DC15)                    \
        I_SUB(DV, DV, DC8)                     \
        I_SUB(DH, DH, DC8)                     \
        DSTORE(DV, DVF, 0+(s)*LANE_BYTES)      \
        DSTORE(DH, DHF, 64+(s)*LANE_BYTES)

// D1_STEP is step s of a part of a Q1 block: d, with the sign bit flipped where the bit of
// the lane is 0.
#define D1_STEP(s)                             \
        B_ANDM(DT, DW, DBIT(s))                \
        I_EQ(DT, DT, DZ)                       \
        B_AND(DT, DT, DSIGN)                   \
        B_XOR(DT, DT, DD)                      \
        F_STORE(0+(s)*LANE_BYTES(DY), DT, DTF)
