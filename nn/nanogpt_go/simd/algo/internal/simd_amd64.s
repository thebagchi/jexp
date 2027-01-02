//go:build amd64 && !purego

// The amd64 kernels of simd_amd64.go. The Go wrappers check the bounds and give
// n as a multiple of 8. Row k of a 4-row block is at base + k*stride*4 bytes.

#include "textflag.h"
#include "go_asm.h"
#include "arch_amd64.h"

// func cpuid(leaf, sub uint32) (eax, ebx, ecx, edx uint32)
TEXT ·Cpuid(SB), NOSPLIT, $0-24
        MOVL    leaf+0(FP), AX
        MOVL    sub+4(FP), CX
        CPUID
        MOVL    AX, eax+8(FP)
        MOVL    BX, ebx+12(FP)
        MOVL    CX, ecx+16(FP)
        MOVL    DX, edx+20(FP)
        RET

// func xgetbv() (eax, edx uint32)
TEXT ·Xgetbv(SB), NOSPLIT, $0-8
        MOVL    $0, CX
        XGETBV
        MOVL    AX, eax+0(FP)
        MOVL    DX, edx+4(FP)
        RET

// func dot4AVX2Asm(x []float32, stride int, w []float32, sums *[4]float32)
// sums[k] = x row k . w; 16 floats in each loop step, then one step of 8 if needed.
TEXT ·Dot4AVX2Asm(SB), NOSPLIT, $0-64
        MOVQ    x_base+0(FP), SI
        MOVQ    stride+24(FP), BX
        SHLQ    $2, BX
        LEAQ    (SI)(BX*1), R8
        LEAQ    (R8)(BX*1), R9
        LEAQ    (R9)(BX*1), R10
        MOVQ    w_base+32(FP), DI
        MOVQ    w_len+40(FP), CX
        MOVQ    sums+56(FP), DX
        AVX_MM256_SETZERO_PS(Y0)
        AVX_MM256_SETZERO_PS(Y1)
        AVX_MM256_SETZERO_PS(Y2)
        AVX_MM256_SETZERO_PS(Y3)
        AVX_MM256_SETZERO_PS(Y4)
        AVX_MM256_SETZERO_PS(Y5)
        AVX_MM256_SETZERO_PS(Y6)
        AVX_MM256_SETZERO_PS(Y7)
        XORQ    AX, AX
        MOVQ    CX, R11
        SHRQ    $4, R11
        JZ      step8
loop16:
        AVX_MM256_LOADU_PS(Y8, (DI)(AX*1))
        AVX_MM256_LOADU_PS(Y9, 32(DI)(AX*1))
        FMA_MM256_FMADD_PS(Y8, (SI)(AX*1), Y0)
        FMA_MM256_FMADD_PS(Y9, 32(SI)(AX*1), Y4)
        FMA_MM256_FMADD_PS(Y8, (R8)(AX*1), Y1)
        FMA_MM256_FMADD_PS(Y9, 32(R8)(AX*1), Y5)
        FMA_MM256_FMADD_PS(Y8, (R9)(AX*1), Y2)
        FMA_MM256_FMADD_PS(Y9, 32(R9)(AX*1), Y6)
        FMA_MM256_FMADD_PS(Y8, (R10)(AX*1), Y3)
        FMA_MM256_FMADD_PS(Y9, 32(R10)(AX*1), Y7)
        ADDQ    $64, AX
        DECQ    R11
        JNZ     loop16
step8:
        TESTQ   $8, CX
        JZ      sum
        AVX_MM256_LOADU_PS(Y8, (DI)(AX*1))
        FMA_MM256_FMADD_PS(Y8, (SI)(AX*1), Y0)
        FMA_MM256_FMADD_PS(Y8, (R8)(AX*1), Y1)
        FMA_MM256_FMADD_PS(Y8, (R9)(AX*1), Y2)
        FMA_MM256_FMADD_PS(Y8, (R10)(AX*1), Y3)
sum:
        AVX_MM256_ADD_PS(Y0, Y0, Y4)
        AVX_MM256_ADD_PS(Y1, Y1, Y5)
        AVX_MM256_ADD_PS(Y2, Y2, Y6)
        AVX_MM256_ADD_PS(Y3, Y3, Y7)
        AVX_MM256_HADD_PS(Y8, Y0, Y1)
        AVX_MM256_HADD_PS(Y9, Y2, Y3)
        AVX_MM256_HADD_PS(Y8, Y8, Y9)
        AVX_MM256_EXTRACTF128_PS(X9, Y8, 1)
        SSE_MM_ADD_PS_VEX(X8, X8, X9)
        SSE_MM_STOREU_PS_VEX((DX), X8)
        VZEROUPPER
        RET

// func axpy4AVX2Asm(dst, w []float32, stride int, c *[4]float32)
// dst += c[0]*w row 0 + c[1]*w row 1 + c[2]*w row 2 + c[3]*w row 3; 8 floats a step.
TEXT ·Axpy4AVX2Asm(SB), NOSPLIT, $0-64
        MOVQ    w_base+24(FP), SI
        MOVQ    stride+48(FP), BX
        SHLQ    $2, BX
        LEAQ    (SI)(BX*1), R8
        LEAQ    (R8)(BX*1), R9
        LEAQ    (R9)(BX*1), R10
        MOVQ    dst_base+0(FP), DI
        MOVQ    dst_len+8(FP), CX
        MOVQ    c+56(FP), DX
        AVX_MM256_BROADCAST_SS(Y0, 0(DX))
        AVX_MM256_BROADCAST_SS(Y1, 4(DX))
        AVX_MM256_BROADCAST_SS(Y2, 8(DX))
        AVX_MM256_BROADCAST_SS(Y3, 12(DX))
        XORQ    AX, AX
        SHRQ    $3, CX
        JZ      done
loop:
        AVX_MM256_MUL_PS(Y4, Y0, (SI)(AX*1))
        AVX_MM256_MUL_PS(Y5, Y1, (R8)(AX*1))
        FMA_MM256_FMADD_PS(Y2, (R9)(AX*1), Y4)
        FMA_MM256_FMADD_PS(Y3, (R10)(AX*1), Y5)
        AVX_MM256_ADD_PS(Y4, Y4, Y5)
        AVX_MM256_ADD_PS(Y4, Y4, (DI)(AX*1))
        AVX_MM256_STOREU_PS((DI)(AX*1), Y4)
        ADDQ    $32, AX
        DECQ    CX
        JNZ     loop
done:
        VZEROUPPER
        RET

// func ger4AVX2Asm(g []float32, stride int, x []float32, c *[4]float32)
// g row k += c[k] * x; 8 floats a step.
TEXT ·Ger4AVX2Asm(SB), NOSPLIT, $0-64
        MOVQ    g_base+0(FP), SI
        MOVQ    stride+24(FP), BX
        SHLQ    $2, BX
        LEAQ    (SI)(BX*1), R8
        LEAQ    (R8)(BX*1), R9
        LEAQ    (R9)(BX*1), R10
        MOVQ    x_base+32(FP), DI
        MOVQ    x_len+40(FP), CX
        MOVQ    c+56(FP), DX
        AVX_MM256_BROADCAST_SS(Y0, 0(DX))
        AVX_MM256_BROADCAST_SS(Y1, 4(DX))
        AVX_MM256_BROADCAST_SS(Y2, 8(DX))
        AVX_MM256_BROADCAST_SS(Y3, 12(DX))
        XORQ    AX, AX
        SHRQ    $3, CX
        JZ      done
loop:
        AVX_MM256_LOADU_PS(Y4, (DI)(AX*1))
        AVX_MM256_LOADU_PS(Y5, (SI)(AX*1))
        FMA_MM256_FMADD_PS(Y0, Y4, Y5)
        AVX_MM256_STOREU_PS((SI)(AX*1), Y5)
        AVX_MM256_LOADU_PS(Y6, (R8)(AX*1))
        FMA_MM256_FMADD_PS(Y1, Y4, Y6)
        AVX_MM256_STOREU_PS((R8)(AX*1), Y6)
        AVX_MM256_LOADU_PS(Y7, (R9)(AX*1))
        FMA_MM256_FMADD_PS(Y2, Y4, Y7)
        AVX_MM256_STOREU_PS((R9)(AX*1), Y7)
        AVX_MM256_LOADU_PS(Y8, (R10)(AX*1))
        FMA_MM256_FMADD_PS(Y3, Y4, Y8)
        AVX_MM256_STOREU_PS((R10)(AX*1), Y8)
        ADDQ    $32, AX
        DECQ    CX
        JNZ     loop
done:
        VZEROUPPER
        RET

// func dot4SSEAsm(x []float32, stride int, w []float32, acc *[16]float32)
// acc[4k:4k+4] = the 4 lane sums of x row k * w; 8 floats a step.
TEXT ·Dot4SSEAsm(SB), NOSPLIT, $0-64
        MOVQ    x_base+0(FP), SI
        MOVQ    stride+24(FP), BX
        SHLQ    $2, BX
        LEAQ    (SI)(BX*1), R8
        LEAQ    (R8)(BX*1), R9
        LEAQ    (R9)(BX*1), R10
        MOVQ    w_base+32(FP), DI
        MOVQ    w_len+40(FP), CX
        MOVQ    acc+56(FP), DX
        SSE_MM_XOR_PS(X0, X0)
        SSE_MM_XOR_PS(X1, X1)
        SSE_MM_XOR_PS(X2, X2)
        SSE_MM_XOR_PS(X3, X3)
        SSE_MM_XOR_PS(X4, X4)
        SSE_MM_XOR_PS(X5, X5)
        SSE_MM_XOR_PS(X6, X6)
        SSE_MM_XOR_PS(X7, X7)
        XORQ    AX, AX
        SHRQ    $3, CX
        JZ      store
loop:
        SSE_MM_LOADU_PS(X8, (DI)(AX*1))
        SSE_MM_LOADU_PS(X9, 16(DI)(AX*1))
        SSE_MM_LOADU_PS(X10, (SI)(AX*1))
        SSE_MM_MUL_PS(X10, X8)
        SSE_MM_ADD_PS(X0, X10)
        SSE_MM_LOADU_PS(X11, 16(SI)(AX*1))
        SSE_MM_MUL_PS(X11, X9)
        SSE_MM_ADD_PS(X4, X11)
        SSE_MM_LOADU_PS(X10, (R8)(AX*1))
        SSE_MM_MUL_PS(X10, X8)
        SSE_MM_ADD_PS(X1, X10)
        SSE_MM_LOADU_PS(X11, 16(R8)(AX*1))
        SSE_MM_MUL_PS(X11, X9)
        SSE_MM_ADD_PS(X5, X11)
        SSE_MM_LOADU_PS(X10, (R9)(AX*1))
        SSE_MM_MUL_PS(X10, X8)
        SSE_MM_ADD_PS(X2, X10)
        SSE_MM_LOADU_PS(X11, 16(R9)(AX*1))
        SSE_MM_MUL_PS(X11, X9)
        SSE_MM_ADD_PS(X6, X11)
        SSE_MM_LOADU_PS(X10, (R10)(AX*1))
        SSE_MM_MUL_PS(X10, X8)
        SSE_MM_ADD_PS(X3, X10)
        SSE_MM_LOADU_PS(X11, 16(R10)(AX*1))
        SSE_MM_MUL_PS(X11, X9)
        SSE_MM_ADD_PS(X7, X11)
        ADDQ    $32, AX
        DECQ    CX
        JNZ     loop
store:
        SSE_MM_ADD_PS(X0, X4)
        SSE_MM_ADD_PS(X1, X5)
        SSE_MM_ADD_PS(X2, X6)
        SSE_MM_ADD_PS(X3, X7)
        SSE_MM_STOREU_PS(0(DX), X0)
        SSE_MM_STOREU_PS(16(DX), X1)
        SSE_MM_STOREU_PS(32(DX), X2)
        SSE_MM_STOREU_PS(48(DX), X3)
        RET

// func axpy4SSEAsm(dst, w []float32, stride int, c *[4]float32)
// dst += sum over k of c[k] * w row k; 8 floats a step.
TEXT ·Axpy4SSEAsm(SB), NOSPLIT, $0-64
        MOVQ    w_base+24(FP), SI
        MOVQ    stride+48(FP), BX
        SHLQ    $2, BX
        LEAQ    (SI)(BX*1), R8
        LEAQ    (R8)(BX*1), R9
        LEAQ    (R9)(BX*1), R10
        MOVQ    dst_base+0(FP), DI
        MOVQ    dst_len+8(FP), CX
        MOVQ    c+56(FP), DX
        SSE_MM_LOAD_SS(X0, 0(DX))
        SSE_MM_SHUFFLE_PS(X0, X0, 0x00)
        SSE_MM_LOAD_SS(X1, 4(DX))
        SSE_MM_SHUFFLE_PS(X1, X1, 0x00)
        SSE_MM_LOAD_SS(X2, 8(DX))
        SSE_MM_SHUFFLE_PS(X2, X2, 0x00)
        SSE_MM_LOAD_SS(X3, 12(DX))
        SSE_MM_SHUFFLE_PS(X3, X3, 0x00)
        XORQ    AX, AX
        SHRQ    $3, CX
        JZ      done
loop:
        SSE_MM_LOADU_PS(X4, (SI)(AX*1))
        SSE_MM_MUL_PS(X4, X0)
        SSE_MM_LOADU_PS(X5, (R8)(AX*1))
        SSE_MM_MUL_PS(X5, X1)
        SSE_MM_ADD_PS(X4, X5)
        SSE_MM_LOADU_PS(X5, (R9)(AX*1))
        SSE_MM_MUL_PS(X5, X2)
        SSE_MM_ADD_PS(X4, X5)
        SSE_MM_LOADU_PS(X5, (R10)(AX*1))
        SSE_MM_MUL_PS(X5, X3)
        SSE_MM_ADD_PS(X4, X5)
        SSE_MM_LOADU_PS(X5, (DI)(AX*1))
        SSE_MM_ADD_PS(X4, X5)
        SSE_MM_STOREU_PS((DI)(AX*1), X4)
        SSE_MM_LOADU_PS(X6, 16(SI)(AX*1))
        SSE_MM_MUL_PS(X6, X0)
        SSE_MM_LOADU_PS(X7, 16(R8)(AX*1))
        SSE_MM_MUL_PS(X7, X1)
        SSE_MM_ADD_PS(X6, X7)
        SSE_MM_LOADU_PS(X7, 16(R9)(AX*1))
        SSE_MM_MUL_PS(X7, X2)
        SSE_MM_ADD_PS(X6, X7)
        SSE_MM_LOADU_PS(X7, 16(R10)(AX*1))
        SSE_MM_MUL_PS(X7, X3)
        SSE_MM_ADD_PS(X6, X7)
        SSE_MM_LOADU_PS(X7, 16(DI)(AX*1))
        SSE_MM_ADD_PS(X6, X7)
        SSE_MM_STOREU_PS(16(DI)(AX*1), X6)
        ADDQ    $32, AX
        DECQ    CX
        JNZ     loop
done:
        RET

// func ger4SSEAsm(g []float32, stride int, x []float32, c *[4]float32)
// g row k += c[k] * x; 8 floats a step.
TEXT ·Ger4SSEAsm(SB), NOSPLIT, $0-64
        MOVQ    g_base+0(FP), SI
        MOVQ    stride+24(FP), BX
        SHLQ    $2, BX
        LEAQ    (SI)(BX*1), R8
        LEAQ    (R8)(BX*1), R9
        LEAQ    (R9)(BX*1), R10
        MOVQ    x_base+32(FP), DI
        MOVQ    x_len+40(FP), CX
        MOVQ    c+56(FP), DX
        SSE_MM_LOAD_SS(X0, 0(DX))
        SSE_MM_SHUFFLE_PS(X0, X0, 0x00)
        SSE_MM_LOAD_SS(X1, 4(DX))
        SSE_MM_SHUFFLE_PS(X1, X1, 0x00)
        SSE_MM_LOAD_SS(X2, 8(DX))
        SSE_MM_SHUFFLE_PS(X2, X2, 0x00)
        SSE_MM_LOAD_SS(X3, 12(DX))
        SSE_MM_SHUFFLE_PS(X3, X3, 0x00)
        XORQ    AX, AX
        SHRQ    $3, CX
        JZ      done
loop:
        SSE_MM_LOADU_PS(X4, (DI)(AX*1))
        SSE_MM_LOADU_PS(X5, 16(DI)(AX*1))
        MOVAPS  X4, X6
        SSE_MM_MUL_PS(X6, X0)
        SSE_MM_LOADU_PS(X7, (SI)(AX*1))
        SSE_MM_ADD_PS(X7, X6)
        SSE_MM_STOREU_PS((SI)(AX*1), X7)
        MOVAPS  X5, X6
        SSE_MM_MUL_PS(X6, X0)
        SSE_MM_LOADU_PS(X7, 16(SI)(AX*1))
        SSE_MM_ADD_PS(X7, X6)
        SSE_MM_STOREU_PS(16(SI)(AX*1), X7)
        MOVAPS  X4, X6
        SSE_MM_MUL_PS(X6, X1)
        SSE_MM_LOADU_PS(X7, (R8)(AX*1))
        SSE_MM_ADD_PS(X7, X6)
        SSE_MM_STOREU_PS((R8)(AX*1), X7)
        MOVAPS  X5, X6
        SSE_MM_MUL_PS(X6, X1)
        SSE_MM_LOADU_PS(X7, 16(R8)(AX*1))
        SSE_MM_ADD_PS(X7, X6)
        SSE_MM_STOREU_PS(16(R8)(AX*1), X7)
        MOVAPS  X4, X6
        SSE_MM_MUL_PS(X6, X2)
        SSE_MM_LOADU_PS(X7, (R9)(AX*1))
        SSE_MM_ADD_PS(X7, X6)
        SSE_MM_STOREU_PS((R9)(AX*1), X7)
        MOVAPS  X5, X6
        SSE_MM_MUL_PS(X6, X2)
        SSE_MM_LOADU_PS(X7, 16(R9)(AX*1))
        SSE_MM_ADD_PS(X7, X6)
        SSE_MM_STOREU_PS(16(R9)(AX*1), X7)
        MOVAPS  X4, X6
        SSE_MM_MUL_PS(X6, X3)
        SSE_MM_LOADU_PS(X7, (R10)(AX*1))
        SSE_MM_ADD_PS(X7, X6)
        SSE_MM_STOREU_PS((R10)(AX*1), X7)
        MOVAPS  X5, X6
        SSE_MM_MUL_PS(X6, X3)
        SSE_MM_LOADU_PS(X7, 16(R10)(AX*1))
        SSE_MM_ADD_PS(X7, X6)
        SSE_MM_STOREU_PS(16(R10)(AX*1), X7)
        ADDQ    $32, AX
        DECQ    CX
        JNZ     loop
done:
        RET

// func tileAVX2Asm(t *tileArgs)
// C (4 rows, 16 columns) += sum over k of A(row, k) * B row k. The fields of tileArgs:
// c 0, cStride 24, a 32, aRow 56, aK 64, b 72, bStride 96, k 104 (strides in floats).
// Registers: C rows in Y0..Y7 (2 for each row), B row in Y8 and Y9, A in Y10..Y13.
TEXT ·TileAVX2Asm(SB), NOSPLIT, $0-8
        MOVQ    t+0(FP), AX
        MOVQ    TileArgs_c(AX), DI
        MOVQ    TileArgs_cStride(AX), BX
        SHLQ    $2, BX
        MOVQ    TileArgs_a(AX), SI
        MOVQ    TileArgs_aRow(AX), DX
        SHLQ    $2, DX
        LEAQ    (SI)(DX*1), R8
        LEAQ    (R8)(DX*1), R9
        LEAQ    (R9)(DX*1), R10
        MOVQ    TileArgs_aK(AX), DX
        SHLQ    $2, DX
        MOVQ    TileArgs_b(AX), R11
        MOVQ    TileArgs_bStride(AX), R12
        SHLQ    $2, R12
        MOVQ    TileArgs_k(AX), CX
        MOVQ    DI, R13
        AVX_MM256_LOADU_PS(Y0, (R13))
        AVX_MM256_LOADU_PS(Y1, 32(R13))
        ADDQ    BX, R13
        AVX_MM256_LOADU_PS(Y2, (R13))
        AVX_MM256_LOADU_PS(Y3, 32(R13))
        ADDQ    BX, R13
        AVX_MM256_LOADU_PS(Y4, (R13))
        AVX_MM256_LOADU_PS(Y5, 32(R13))
        ADDQ    BX, R13
        AVX_MM256_LOADU_PS(Y6, (R13))
        AVX_MM256_LOADU_PS(Y7, 32(R13))
        TESTQ   CX, CX
        JZ      store
loop:
        AVX_MM256_LOADU_PS(Y8, (R11))
        AVX_MM256_LOADU_PS(Y9, 32(R11))
        AVX_MM256_BROADCAST_SS(Y10, (SI))
        FMA_MM256_FMADD_PS(Y10, Y8, Y0)
        FMA_MM256_FMADD_PS(Y10, Y9, Y1)
        AVX_MM256_BROADCAST_SS(Y11, (R8))
        FMA_MM256_FMADD_PS(Y11, Y8, Y2)
        FMA_MM256_FMADD_PS(Y11, Y9, Y3)
        AVX_MM256_BROADCAST_SS(Y12, (R9))
        FMA_MM256_FMADD_PS(Y12, Y8, Y4)
        FMA_MM256_FMADD_PS(Y12, Y9, Y5)
        AVX_MM256_BROADCAST_SS(Y13, (R10))
        FMA_MM256_FMADD_PS(Y13, Y8, Y6)
        FMA_MM256_FMADD_PS(Y13, Y9, Y7)
        ADDQ    DX, SI
        ADDQ    DX, R8
        ADDQ    DX, R9
        ADDQ    DX, R10
        ADDQ    R12, R11
        DECQ    CX
        JNZ     loop
store:
        MOVQ    DI, R13
        AVX_MM256_STOREU_PS((R13), Y0)
        AVX_MM256_STOREU_PS(32(R13), Y1)
        ADDQ    BX, R13
        AVX_MM256_STOREU_PS((R13), Y2)
        AVX_MM256_STOREU_PS(32(R13), Y3)
        ADDQ    BX, R13
        AVX_MM256_STOREU_PS((R13), Y4)
        AVX_MM256_STOREU_PS(32(R13), Y5)
        ADDQ    BX, R13
        AVX_MM256_STOREU_PS((R13), Y6)
        AVX_MM256_STOREU_PS(32(R13), Y7)
        VZEROUPPER
        RET

// func tileSSEAsm(t *tileArgs)
// C (4 rows, 8 columns) += sum over k of A(row, k) * B row k; fields as tileAVX2Asm.
// Registers: C rows in X0..X7 (2 for each row), B row in X8 and X9.
TEXT ·TileSSEAsm(SB), NOSPLIT, $0-8
        MOVQ    t+0(FP), AX
        MOVQ    TileArgs_c(AX), DI
        MOVQ    TileArgs_cStride(AX), BX
        SHLQ    $2, BX
        MOVQ    TileArgs_a(AX), SI
        MOVQ    TileArgs_aRow(AX), DX
        SHLQ    $2, DX
        LEAQ    (SI)(DX*1), R8
        LEAQ    (R8)(DX*1), R9
        LEAQ    (R9)(DX*1), R10
        MOVQ    TileArgs_aK(AX), DX
        SHLQ    $2, DX
        MOVQ    TileArgs_b(AX), R11
        MOVQ    TileArgs_bStride(AX), R12
        SHLQ    $2, R12
        MOVQ    TileArgs_k(AX), CX
        MOVQ    DI, R13
        SSE_MM_LOADU_PS(X0, (R13))
        SSE_MM_LOADU_PS(X1, 16(R13))
        ADDQ    BX, R13
        SSE_MM_LOADU_PS(X2, (R13))
        SSE_MM_LOADU_PS(X3, 16(R13))
        ADDQ    BX, R13
        SSE_MM_LOADU_PS(X4, (R13))
        SSE_MM_LOADU_PS(X5, 16(R13))
        ADDQ    BX, R13
        SSE_MM_LOADU_PS(X6, (R13))
        SSE_MM_LOADU_PS(X7, 16(R13))
        TESTQ   CX, CX
        JZ      store
loop:
        SSE_MM_LOADU_PS(X8, (R11))
        SSE_MM_LOADU_PS(X9, 16(R11))
        SSE_MM_LOAD_SS(X10, (SI))
        SSE_MM_SHUFFLE_PS(X10, X10, 0x00)
        MOVAPS  X8, X11
        SSE_MM_MUL_PS(X11, X10)
        SSE_MM_ADD_PS(X0, X11)
        MOVAPS  X9, X12
        SSE_MM_MUL_PS(X12, X10)
        SSE_MM_ADD_PS(X1, X12)
        SSE_MM_LOAD_SS(X10, (R8))
        SSE_MM_SHUFFLE_PS(X10, X10, 0x00)
        MOVAPS  X8, X11
        SSE_MM_MUL_PS(X11, X10)
        SSE_MM_ADD_PS(X2, X11)
        MOVAPS  X9, X12
        SSE_MM_MUL_PS(X12, X10)
        SSE_MM_ADD_PS(X3, X12)
        SSE_MM_LOAD_SS(X10, (R9))
        SSE_MM_SHUFFLE_PS(X10, X10, 0x00)
        MOVAPS  X8, X11
        SSE_MM_MUL_PS(X11, X10)
        SSE_MM_ADD_PS(X4, X11)
        MOVAPS  X9, X12
        SSE_MM_MUL_PS(X12, X10)
        SSE_MM_ADD_PS(X5, X12)
        SSE_MM_LOAD_SS(X10, (R10))
        SSE_MM_SHUFFLE_PS(X10, X10, 0x00)
        MOVAPS  X8, X11
        SSE_MM_MUL_PS(X11, X10)
        SSE_MM_ADD_PS(X6, X11)
        MOVAPS  X9, X12
        SSE_MM_MUL_PS(X12, X10)
        SSE_MM_ADD_PS(X7, X12)
        ADDQ    DX, SI
        ADDQ    DX, R8
        ADDQ    DX, R9
        ADDQ    DX, R10
        ADDQ    R12, R11
        DECQ    CX
        JNZ     loop
store:
        MOVQ    DI, R13
        SSE_MM_STOREU_PS((R13), X0)
        SSE_MM_STOREU_PS(16(R13), X1)
        ADDQ    BX, R13
        SSE_MM_STOREU_PS((R13), X2)
        SSE_MM_STOREU_PS(16(R13), X3)
        ADDQ    BX, R13
        SSE_MM_STOREU_PS((R13), X4)
        SSE_MM_STOREU_PS(16(R13), X5)
        ADDQ    BX, R13
        SSE_MM_STOREU_PS((R13), X6)
        SSE_MM_STOREU_PS(16(R13), X7)
        RET
