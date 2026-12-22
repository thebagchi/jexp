# The Package Layout

During phase 4, the code got a fixed structure: a small facade over each internal package, and a SIMD library in three parts.

## Before

At first, the kernels were in the package of the model, and a Python script wrote some of the assembly. The packages had no rule for what a user can call.

## The change

![The package layout: each package has a facade with the names that a user calls, and an internal package with all the code; the SIMD library has instruction data, a generator, macro headers and kernels; a convention check looks at the rules of the code](../img/phases-layout.svg)

**A facade over each internal package (December 12).**

- The facade is small. It has only the names that a user calls, and each name has an example in its comment.
- The internal package has all the code and all the tests. Other modules cannot import it.
- All the names in the internal package are exported. The tests and the other internal packages can then use each part.

**A SIMD library in three parts (December 13).**

1. **The generator** downloads the instruction tables of Intel and Arm. It writes one macro for each intrinsic.
2. **The macro headers** hold the macros, one header for each instruction set. The assembly of a kernel reads like a list of steps.
3. **The kernels** are Go assembly that uses the macros. The model, the tokenizers and the GGUF code all use the same kernels.

The library is separate from the model, so other programs can use it later.

**One kernel source for three CPUs.** The GELU kernel has one source for NEON, AVX2 and SSE. Each instruction set has its own header of lane macros. The NEON machine code was the same as before the change.

## The result

- We removed the Python scripts that wrote the assembly.
- The tile kernel, dot4, axpy4 and ger4 gave the same machine words as before. A disassembly showed this. The GELU changed a little: it loads its constants in a different way.
- On the PC, one GELU source made the AVX2 and SSE versions. The step of the 10.65M model went from 626 ms to 543 ms.

## What we learned

- **A small facade is easy to keep stable.** The internal code can change, and the users do not see the change.
- **A tool keeps the rules.** The convention check (see [The Checks](checks.md)) finds a block on one line, values that must be in one var block, and a function with a loop and no benchmark. No tool checks the examples of the facade names yet.
- **Macros make assembly readable.** A macro name says what an instruction does. One source can then serve several instruction sets.

Next: [GPT-2 124M](gpt2.md).
