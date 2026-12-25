// The Q8 encoder of the activations for the amd64 sets (EncodeBlocksGo: EncodeQ8 and
// SumQ8 of each block of 32 values). One source for all targets (the ISPC model, as
// qdot.h): qvector_avx512_amd64.s, qvector_avx2_amd64.s and qvector_sse_amd64.s give the
// lane macros (lanes_*_amd64.h), the name of the kernel (NAME_ENC) and the vector
// registers, then include this file.
//
// The steps are those of EncodeQ8, with the same instructions of IEEE float32 as the Go
// code on amd64, thus the same bits for all x (also 0, subnormal, Inf and NaN): m the
// largest |x| as bits, d = m / 127, id = 1 / d (0 if d is 0), k = int32(2 * x * id)
// toward zero, q = (k + 1 + (k >> 31)) >> 1 (round half away from zero), then the low
// byte of q. The sum is of the bytes as int8.
//
// The registers: DI q, SI scales, DX sums, R8 x, CX the blocks. The vector registers
// (the target defines them): EM the largest bits (EMX its X register), ET a step, ED d,
// EIDX id (X), EMASK d == 0, EID id in all lanes, ESUM the sum (ESUMX), ER the values of
// a step (ERX), EZ zero.

// The constants: 127, 1.0 and the int32 1.
#define U_E127 0
#define U_EONE 1
#define U_EIONE 2

UNIFORM_DATA(encc, U_E127, $0x42fe0000)
UNIFORM_DATA(encc, U_EONE, $0x3f800000)
UNIFORM_DATA(encc, U_EIONE, $0x00000001)
GLOBL encc<>(SB), RODATA|NOPTR, $(3*UNIFORM_BYTES)

// The memory operand of constant i of encc<>.
#define ENCU(i) encc<>+(i)*UNIFORM_BYTES(SB)

// EMAX_STEP adds step s of x to the largest bits.
#define EMAX_STEP(s)                    \
        F_MOV(ET, 0+(s)*LANE_BYTES(R8)) \
        F_ABS(ET, ET)                   \
        I_MAX(EM, EM, ET)

// EQ_STEP writes the bytes of step s of x and adds them to ESUM.
#define EQ_STEP(s)                                  \
        F_MOV(ER, 0+(s)*LANE_BYTES(R8))             \
        F_MUL(ER, ER, EID)                          \
        F_ADD(ER, ER, ER)                           \
        F_TOINT(ER, ER)                             \
        I_SAR(ET, ER, 31)                           \
        I_ADD(ER, ER, ET)                           \
        I_ADD(ER, ER, ENCU(U_EIONE))                \
        I_SAR(ER, ER, 1)                            \
        I_SHL(ER, ER, 24)                           \
        I_SAR(ER, ER, 24)                           \
        I_ADD(ESUM, ESUM, ER)                       \
        I_STOREB(0+(s)*(LANE_BYTES/4)(DI), ER, ERX)

// func NAME_ENC(q []byte, scales []float32, sums []int32, x []float32)
TEXT NAME_ENC(SB), NOSPLIT, $0-96
        MOVQ    q_base+0(FP), DI
        MOVQ    scales_base+24(FP), SI
        MOVQ    scales_len+32(FP), CX
        MOVQ    sums_base+48(FP), DX
        MOVQ    x_base+72(FP), R8
        F_ZERO(EZ)
        TESTQ   CX, CX
        JZ      edone

eloop:
        F_ZERO(EM)
        LANE_STEPS128(EMAX_STEP)
        I_HMAX(EMX, EM)
        F_DIV(ED, EMX, ENCU(U_E127))
        F_STORE1((SI), ED)
        F_MOV(EIDX, ENCU(U_EONE))
        F_DIV(EIDX, EIDX, ED)
        I_EQ(EMASK, ED, EZ)
        B_ANDNOT(EMASK, EMASK, EIDX)
        F_SPREAD(EID, EMASK)
        F_ZERO(ESUM)
        LANE_STEPS128(EQ_STEP)
        I_HADD(ESUMX, ESUM)
        F_STORE1((DX), ESUMX)
        ADDQ    $32, DI
        ADDQ    $4, SI
        ADDQ    $4, DX
        ADDQ    $128, R8
        DECQ    CX
        JNZ     eloop

edone:
        LANE_END
        RET
