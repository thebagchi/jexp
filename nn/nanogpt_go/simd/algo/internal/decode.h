// The decode kernels of the amd64 sets (Kernels.DecodeRow): y = d times the values of
// len(scales) blocks of q, as DecodeQ8, DecodeQ4 and DecodeQ1 (quant.go). One source for
// all targets (the ISPC model, as qdot.h): decode_avx512_amd64.s, decode_avx2_amd64.s and
// decode_sse_amd64.s give the lane macros (lanes_*_amd64.h), the names of the kernels
// (NAME_D8, NAME_D4, NAME_D1) and the vector registers, then include this file.
//
// A value is one multiplication d * float32(v) (Q8, Q4), or d with the sign bit flipped
// where the bit is 0 (Q1), as in the Go code: the same bits in each set. A step does
// LANE_BYTES/4 values.
//
// The registers: DI y, SI q, R8 scales, CX the blocks, AX the parts of a Q1 block. The
// vector registers (the target defines them): DD d in all lanes, DV and DH the values of
// a step, DW the 32 bits of a Q1 part in all lanes, DT the values of a Q1 step, DZ zero.

// The constants: the sign bit, 15 and 8 (int32).
#define U_DSIGN 0
#define U_D15 1
#define U_D8 2

UNIFORM_DATA(decc, U_DSIGN, $0x80000000)
UNIFORM_DATA(decc, U_D15, $0x0000000f)
UNIFORM_DATA(decc, U_D8, $0x00000008)
GLOBL decc<>(SB), RODATA|NOPTR, $(3*UNIFORM_BYTES)

// The memory operand of constant i of decc<>.
#define DECU(i) decc<>+(i)*UNIFORM_BYTES(SB)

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

// DARGS reads the arguments; the kernel ends at ddone if there is no block.
#define DARGS                          \
        MOVQ    y_base+0(FP), DI       \
        MOVQ    q_base+24(FP), SI      \
        MOVQ    scales_base+48(FP), R8 \
        MOVQ    scales_len+56(FP), CX  \
        TESTQ   CX, CX                 \
        JZ      ddone

// DSTORE writes the int32 lanes v times d to y at the offset o; v changes.
#define DSTORE(v, o)    \
        I_TOF(v, v)     \
        F_MUL(v, v, DD) \
        F_MOV(o(DI), v)

// D8_STEP is step s of a Q8 block.
#define D8_STEP(s)                            \
        I_LOADB(DV, 0+(s)*(LANE_BYTES/4)(SI)) \
        DSTORE(DV, 0+(s)*LANE_BYTES)

// D4_STEP is step s of a Q4 block: the low 4 bits of the bytes are the values of step s,
// the high 4 bits the values of step s of the second half (16 values on).
#define D4_STEP(s)                             \
        I_LOADBU(DV, 0+(s)*(LANE_BYTES/4)(SI)) \
        I_SAR(DH, DV, 4)                       \
        B_AND(DV, DV, DECU(U_D15))             \
        I_SUB(DV, DV, DECU(U_D8))              \
        I_SUB(DH, DH, DECU(U_D8))              \
        DSTORE(DV, 0+(s)*LANE_BYTES)           \
        DSTORE(DH, 64+(s)*LANE_BYTES)

// D1_STEP is step s of a part of a Q1 block: d, with the sign bit flipped where the bit of
// the lane is 0.
#define D1_STEP(s)                               \
        B_AND(DT, DW, decb<>+(s)*LANE_BYTES(SB)) \
        I_EQ(DT, DT, DZ)                         \
        B_AND(DT, DT, DECU(U_DSIGN))             \
        B_XOR(DT, DT, DD)                        \
        F_MOV(0+(s)*LANE_BYTES(DI), DT)

// The Q8 kernel: a block is 32 bytes.
//
// func NAME_D8(y []float32, q []byte, scales []float32)
TEXT NAME_D8(SB), NOSPLIT, $0-72
        DARGS

d8loop:
        F_UNIFORM(DD, R8)
        LANE_STEPS128(D8_STEP)
        ADDQ    $32, SI
        ADDQ    $128, DI
        DECQ    CX
        JNZ     d8loop

ddone:
        LANE_END
        RET

// The Q4 kernel: a block is 16 bytes.
//
// func NAME_D4(y []float32, q []byte, scales []float32)
TEXT NAME_D4(SB), NOSPLIT, $0-72
        DARGS

d4loop:
        F_UNIFORM(DD, R8)
        LANE_STEPS64(D4_STEP)
        ADDQ    $16, SI
        ADDQ    $128, DI
        DECQ    CX
        JNZ     d4loop

ddone:
        LANE_END
        RET

// The Q1 kernel: a block is 16 bytes (128 values), 4 parts of 32 values.
//
// func NAME_D1(y []float32, q []byte, scales []float32)
TEXT NAME_D1(SB), NOSPLIT, $0-72
        DARGS
        F_ZERO(DZ)

d1loop:
        F_UNIFORM(DD, R8)
        MOVQ    $4, AX

d1part:
        I_BCAST(DW, (SI))
        LANE_STEPS128(D1_STEP)
        ADDQ    $4, SI
        ADDQ    $128, DI
        DECQ    AX
        JNZ     d1part

        DECQ    CX
        JNZ     d1loop

ddone:
        LANE_END
        RET
