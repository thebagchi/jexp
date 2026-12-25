// The PackColumns kernels of the amd64 sets (Kernels.PackColumns): PC_WIDTH columns of
// B, k values each, into the packed layout of the tile kernels: panel[kk*PC_WIDTH + j] =
// b[j*col + kk], as PackRowsGo. One source for all targets (the ISPC model, as decode.h):
// packcols_avx512_amd64.s, packcols_avx2_amd64.s and packcols_sse_amd64.s give the lane
// macros (lanes_*_amd64.h), the name of the kernel (NAME_PC), PC_WIDTH, PC_SHIFT (log2 of
// the floats in a register) and PC_STEP, then include this file.
//
// func NAME_PC(panel, b []float32, col, k int)
//
// k is a multiple of the floats in a register, not 0 (the Go wrapper does the rest). A
// step is LANE_BYTES/4 k values of all PC_WIDTH columns: a transpose. PC_QUAD transposes
// 4 columns in each 128-bit part of the registers (the 4x4 transpose of SSE); PC_STEP of
// the target then moves the 128-bit parts (AVX2: VPERM2I128, AVX-512: VSHUFF32X4) and
// stores the rows of the panel.
//
// The registers: DI the panel, SI the k values of the step in column 0, R10 the column of
// PC_LOAD4, R8 col (bytes), R9 3*col (bytes), CX the steps.

// PC_LOAD4 loads the k values of the step of 4 columns at R10 into a0 .. a3 and moves R10
// to the next 4 columns.
#define PC_LOAD4(a0, a1, a2, a3) \
        F_MOV(a0, (R10))         \
        F_MOV(a1, (R10)(R8*1))   \
        F_MOV(a2, (R10)(R8*2))   \
        F_MOV(a3, (R10)(R9*1))   \
        LEAQ    (R10)(R8*4), R10

// PC_QUAD transposes the 4 columns in a0 .. a3 in each 128-bit part q: then a_m holds the
// k value 4q+m of the 4 columns in part q (t0 .. t3 change).
#define PC_QUAD(a0, a1, a2, a3, t0, t1, t2, t3) \
        F_UNPACKLO(t0, a0, a1)                  \
        F_UNPACKHI(t1, a0, a1)                  \
        F_UNPACKLO(t2, a2, a3)                  \
        F_UNPACKHI(t3, a2, a3)                  \
        F_SHUFFLE(a0, t0, t2, 0x44)             \
        F_SHUFFLE(a1, t0, t2, 0xee)             \
        F_SHUFFLE(a2, t1, t3, 0x44)             \
        F_SHUFFLE(a3, t1, t3, 0xee)

// The byte offset of row kk (of the step) and column j in the panel.
#define PC_AT(kk, j) 0+((kk)*PC_WIDTH+(j))*4

TEXT NAME_PC(SB), NOSPLIT, $0-64
        MOVQ    panel_base+0(FP), DI
        MOVQ    b_base+24(FP), SI
        MOVQ    col+48(FP), R8
        SHLQ    $2, R8
        LEAQ    (R8)(R8*2), R9
        MOVQ    k+56(FP), CX
        SHRQ    $(PC_SHIFT), CX

pcloop:
        MOVQ    SI, R10
        PC_STEP
        ADDQ    $(LANE_BYTES), SI
        ADDQ    $(PC_WIDTH*LANE_BYTES), DI
        DECQ    CX
        JNZ     pcloop
        LANE_END
        RET
