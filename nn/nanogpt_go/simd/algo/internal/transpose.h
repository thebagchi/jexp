// The step of the Transpose kernels (transpose_amd64.h): a block of T_ROWS x 4 float32
// values, 4 values of a row in each 128-bit part of 4 registers, with the lane macros
// F_LOAD4P, F_T4X4 and F_STORE. With X registers (T_ROWS 4) the block is rows 0..3; with Y
// registers (T_ROWS 8) the low parts are rows 0..3 and the high parts rows 4..7. The kernel
// file defines the registers TR0..TR3 (the rows, then the columns), TX0..TX3 (the X names
// of TR0..TR3) and TT0..TT3 (scratch); transpose_amd64.h defines the addresses TS0..TS3 and
// TH0..TH3 (rows 0..3 and 4..7 of the block in src) and TD0..TD3 (the 4 rows of the block in
// dst).

// One block: the rows of src, the transpose in each 128-bit part, the 4 rows of dst.
#define T_BLOCK                                        \
        F_LOAD4P(TR0, TX0, TS0, TH0)                   \
        F_LOAD4P(TR1, TX1, TS1, TH1)                   \
        F_LOAD4P(TR2, TX2, TS2, TH2)                   \
        F_LOAD4P(TR3, TX3, TS3, TH3)                   \
        F_T4X4(TR0, TR1, TR2, TR3, TT0, TT1, TT2, TT3) \
        F_STORE(TD0, TR0, TR0)                         \
        F_STORE(TD1, TR1, TR1)                         \
        F_STORE(TD2, TR2, TR2)                         \
        F_STORE(TD3, TR3, TR3)
