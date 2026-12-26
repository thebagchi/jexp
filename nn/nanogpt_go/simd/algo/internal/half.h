// The steps of the float16 kernels of the KV cache (Kernels.Dot4Half, Axpy4Half and
// EncodeHalf, half.go), one source for the amd64 sets (the ISPC model, as decode.h):
// half_amd64.h (the avx512, avx2 and sse kernels) gives the lane macros (lanes_*.h), the
// registers, writes the loops, and includes this file. The neon kernels (half_arm64.s)
// change 16 bytes of halves with FCVTL and FCVTL2, which is faster there.
//
// A step does LANE_BYTES/4 values of each row: H_LOAD changes the halves into float32
// lanes (F16C, or the lane algorithm of HalfFloat on SSE2), and H_STORE writes the
// nearest halves (ties to even, as FloatHalf).
//
// The names that the target gives: the pointers HX0..HX3 (the 4 rows of halves), HW (the
// float32 vector w of dot4h, dst of axpy4h, src of encodeh) and HE (dst of encodeh); the
// vector registers HS0..HS3 (the sums of dot4h), HC0..HC3 (c of axpy4h in all lanes), HV
// (a value of w, dst or src) and HA..HD (the values of the 4 rows), with HVF the name of
// HV for F_STORE.

LANES_HALF_TABLE

// HDOT_STEP is step s of dot4h: HSk += row k times w.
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

// HAXPY_STEP is step s of axpy4h: dst += c[k] times row k, for k = 0..3 in this order.
#define HAXPY_STEP(s)                          \
        F_MOV(HV, 0+(s)*LANE_BYTES(HW))        \
        H_LOAD(HA, 0+(s)*(LANE_BYTES/2)(HX0))  \
        H_LOAD(HB, 0+(s)*(LANE_BYTES/2)(HX1))  \
        H_LOAD(HC, 0+(s)*(LANE_BYTES/2)(HX2))  \
        H_LOAD(HD, 0+(s)*(LANE_BYTES/2)(HX3))  \
        F_FMA(HV, HA, HC0)                     \
        F_FMA(HV, HB, HC1)                     \
        F_FMA(HV, HC, HC2)                     \
        F_FMA(HV, HD, HC3)                     \
        F_STORE(0+(s)*LANE_BYTES(HW), HV, HVF)

// HENC_STEP is step s of encodeh: the halves of src.
#define HENC_STEP(s)                          \
        F_MOV(HV, 0+(s)*LANE_BYTES(HW))       \
        H_STORE(0+(s)*(LANE_BYTES/2)(HE), HV)
