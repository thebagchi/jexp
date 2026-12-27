// The steps of the float16 kernels of the KV cache (Kernels.DotRowsHalf, AxpyRowsHalf and
// EncodeHalf, half.go), one source for the amd64 sets (the ISPC model, as decode.h):
// half_amd64.h (the avx512, avx2 and sse kernels) gives the lane macros (lanes_*.h), the
// registers, writes the loops, and includes this file. The neon kernels (half_arm64.s)
// change 16 bytes of halves with FCVTL and FCVTL2, which is faster there.
//
// A step does LANE_BYTES/4 values of each row: H_LOAD changes the halves into float32
// lanes (F16C, or the lane algorithm of HalfFloat on SSE2), and H_STORE writes the
// nearest halves (ties to even, as FloatHalf).
//
// The names that the target gives: the pointers HX0..HX3 (4 rows of halves; the axpy
// kernel uses HX0 only), HW (the float32 vector q of dotrh, o of axpyrh, src of encodeh)
// and HE (dst of encodeh); the vector registers HS0..HS3 (the sums of 4 rows of dotrh),
// HV (a value of q or src), HA..HD (the values of the 4 rows), HP (p[j] of axpyrh in all
// lanes) and HT (the values of a row of axpyrh). The axpy steps take the register r of
// o from LANE_STEPS128R.

LANES_HALF_TABLE

// HDOT_STEP is step s of dotrh: HSk += row k times q.
#define HDOT_STEP(s)                          \
        F_MOV(HV, 0+(s)*LANE_BYTES(HW))       \
        H_LOAD(HA, 0+(s)*(LANE_BYTES/2)(HX0)) \
        H_LOAD(HB, 0+(s)*(LANE_BYTES/2)(HX1)) \
        H_LOAD(HC, 0+(s)*(LANE_BYTES/2)(HX2)) \
        H_LOAD(HD, 0+(s)*(LANE_BYTES/2)(HX3)) \
        F_FMA(HS0, HA, HV)                    \
        F_FMA(HS1, HB, HV)                    \
        F_FMA(HS2, HC, HV)                    \
        F_FMA(HS3, HD, HV)

// HO_LOAD, HO_ROW and HO_STORE are step s of axpyrh, with the register r of its values
// of o: r = o, r += p[j] times row j, o = r.
#define HO_LOAD(s, r)                    F_MOV(r, 0+(s)*LANE_BYTES(HW))

#define HO_ROW(s, r)                          \
        H_LOAD(HT, 0+(s)*(LANE_BYTES/2)(HX0)) \
        F_FMA(r, HT, HP)

#define HO_STORE(s, r)                   F_STORE(0+(s)*LANE_BYTES(HW), r, r)

// HENC_STEP is step s of encodeh: the halves of src.
#define HENC_STEP(s)                          \
        F_MOV(HV, 0+(s)*LANE_BYTES(HW))       \
        H_STORE(0+(s)*(LANE_BYTES/2)(HE), HV)
