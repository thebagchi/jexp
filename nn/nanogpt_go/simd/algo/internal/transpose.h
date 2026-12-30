// The step of the Transpose kernels (transpose_amd64.h): a block of 4 x 4 float32 values,
// one row in each of 4 X registers, with the lane macros F_LOAD4X, F_T4X4 and F_STORE4. The
// kernel file defines the registers TR0..TR3 (the rows, then the columns) and TT0..TT3
// (scratch); transpose_amd64.h defines the addresses TS0..TS3 (the 4 rows of the block in
// src) and TD0..TD3 (the 4 rows of the block in dst).

// One block: the 4 rows of src, the transpose, the 4 rows of dst.
#define T_BLOCK                                        \
        F_LOAD4X(TR0, TS0)                             \
        F_LOAD4X(TR1, TS1)                             \
        F_LOAD4X(TR2, TS2)                             \
        F_LOAD4X(TR3, TS3)                             \
        F_T4X4(TR0, TR1, TR2, TR3, TT0, TT1, TT2, TT3) \
        F_STORE4(TD0, TR0)                             \
        F_STORE4(TD1, TR1)                             \
        F_STORE4(TD2, TR2)                             \
        F_STORE4(TD3, TR3)
