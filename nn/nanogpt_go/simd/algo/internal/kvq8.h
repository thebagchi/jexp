// The steps of the Q8 values kernel of the KV cache (Kernels.AxpyRowsQ8, kvq8.go), one
// source for the amd64 sets (the ISPC model, as half.h): kvq8_amd64.h (the avx512, avx2
// and sse kernels) gives the lane macros (lanes_*.h), the registers, writes the loop, and
// includes this file. The neon kernel (kvq8_arm64.s) does 64 values of a row in one step,
// which reads a row of a GPT-2 head in one piece.
//
// A step does LANE_BYTES/4 values of a row: I_LOADB changes the int8 values into int32
// lanes, I_TOF into float32, and o += (p[j] * scale) * value, as AxpyRowsQ8Go.
//
// The names that the target gives: the pointers QX (the int8 values of a row) and QW (o);
// the vector registers QP (p[j] * scale in all lanes) and QT (the values of a row). The
// steps take the register r of o from LANE_STEPS128R.

// QO_LOAD, QO_ROW and QO_STORE are step s of a chunk of o in the register r: r = o,
// r += p[j] * scale times row j, o = r.
#define QO_LOAD(s, r)   F_MOV(r, 0+(s)*LANE_BYTES(QW))

#define QO_ROW(s, r)                          \
        I_LOADB(QT, 0+(s)*(LANE_BYTES/4)(QX)) \
        I_TOF(QT, QT)                         \
        F_FMA(r, QT, QP)
#define QO_STORE(s, r)  F_STORE(0+(s)*LANE_BYTES(QW), r, r)
