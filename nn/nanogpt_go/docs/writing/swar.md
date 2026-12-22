# Several Bytes in One Integer

SWAR means SIMD within a register.
One integer holds several bytes. One AND, OR, XOR, shift or subtraction changes every byte.
Each byte is a lane. A lane must not borrow from the lane beside it, and it must not carry into that lane.
The steps on this page decode Q4 and Q1 weights (see [Quantized Weights](quant.md)).

## Symbols

| Symbol | Meaning |
|---|---|
| uint64 | An unsigned integer of 64 bits: 8 bytes. |
| lane | One byte of the uint64. Byte k occupies bits 8k to 8k + 7. |
| 0x | A number in hex. Two hex digits are one byte. |
| AND, OR, XOR, NOT | The bit operations. |
| >> | A shift to the right: the bits move toward the low end. |
| int8 | A signed byte. 0x80 to 0xff are −128 to −1 (two's complement). |
| c | The 4-bit code of a Q4 value: 0 to 15. The value is (c − 8) × d. |
| d | The scale of the block. |

## Eight bytes in one integer

![8 bytes of a Q4 block in memory, the same bytes in one uint64 with byte 0 in the low bits, and the two 4-bit codes of byte 0](../img/swar-word.svg)

1. One load reads 8 bytes into one uint64.
2. The load is little-endian: byte 0 goes into the low 8 bits, and byte 7 into the high 8 bits.
3. A Q4 byte holds two codes. The low 4 bits are the code of value j. The high 4 bits are the code of value j + 16.

In the pictures, byte 7 is on the left, as in the hex form of the uint64.

## The Q4 decode

![The Q4 decode of 8 bytes: AND 0x0f0f…0f gives the low codes; OR 0x80, subtract 0x08 and XOR 0x80 in each byte give c − 8 as int8; the high codes after a shift by 4; and the wrong result of one plain subtraction](../img/swar-q4.svg)

For 8 bytes, these steps run on the whole uint64:

1. c = w AND 0x0f0f0f0f0f0f0f0f. That keeps the low 4 bits of each byte, the codes of values 0 to 7.
2. OR 0x8080808080808080. Each byte becomes at least 0x80.
3. Subtract 0x0808080808080808. Each byte becomes c − 8 + 0x80. No byte goes below 0, so no byte borrows from the byte on its left.
4. XOR 0x8080808080808080. This restores the top bit. Each byte is now c − 8 as an int8, from −8 to 7.
5. For each of the 8 bytes: take the low byte as int8, multiply by d, and write the value. Then shift the uint64 right by 8.
6. Values 16 to 23 use the same steps with c = (w >> 4) AND 0x0f0f0f0f0f0f0f0f.

A Q4 block has 16 bytes, so one block is two uint64 values.

In the picture, byte 0 is 0xa3. Its low code 3 gives (3 − 8) × 0.25 = −1.25 for value 0. Its high code 10 gives (10 − 8) × 0.25 = 0.5 for value 16.

The last row of the picture is a plain subtraction of 0x0808…08 from c, as one number. The byte 3 − 8 borrows 1 from the byte on its left, and that byte is wrong. Step 2 is what stops the borrow.

## The Q1 decode

![The Q1 decode of one byte: NOT, bit k moved to bit 31, XOR with the float32 bits of d; the values are +0.5 where the bit is 1 and −0.5 where it is 0](../img/swar-q1.svg)

A Q1 value is +d when its bit is 1, and −d when its bit is 0. One uint64 holds the bits of 64 values.

1. neg = NOT w. A 1 marks each value that is −d.
2. For each value, move the low bit of neg to bit 31, the sign bit of a float32.
3. XOR that bit with the bits of d. The sign of d flips where the value's bit is 0.
4. Shift neg right by 1 for the next value.

The steps have no branch on the data and no multiplication.
The dot product of a Q1 block does the same with x: it adds x, with the sign flipped where the bit is 0.

## The rules

- A mask (an AND) takes the same bits out of every byte.
- An add must not carry into the next byte, and a subtract must not borrow from it. Step 2 of the Q4 decode is that guard.
- The steps do not branch on the data. A branch the CPU cannot predict costs more than a few bit operations.
- Each step shifts by a constant, 4, 8 or 1, so every lane moves by the same amount.

A Q8 value is already one signed byte. A load of that byte is the decode. Packing it into an integer adds masks and shifts around a load that was already enough, so Q8 stays a loop over the bytes.

## See also

The blocks these steps decode are in [Quantized Weights](quant.md).
