// The byte classes of the text kernels (text.go), one source for all targets (the ISPC
// model, as gelu.h): text_arm64.s (NEON), text_avx2_amd64.s and text_sse_amd64.s include
// this file. Each target gives the byte macros B_* and the registers of the constants
// (K_CASE .. K_4): one byte value in all lanes.
//
// A range of characters is one subtraction and one unsigned comparison: a letter is
// (c|32) - 'a' <= 25. d and t are different registers, and not a.

// The values of the constants.
#define CASE_BIT      0x20
#define LETTER_FIRST  0x61
#define LETTER_LAST   25
#define DIGIT_FIRST   0x30
#define DIGIT_LAST    9
#define TAB_FIRST     9
#define TAB_LAST      4

// d = a is a letter (A-Z, a-z)
#define CLASS_LETTER(d, a, t)                                                         \
	B_OR(d, a, K_CASE)                                                               \
	B_SUB(t, d, K_A)                                                                 \
	B_LE(d, t, K_25)

// d = a is a digit (0-9)
#define CLASS_NUMBER(d, a, t)                                                         \
	B_SUB(t, a, K_0)                                                                 \
	B_LE(d, t, K_9)

// d = a is the space character; CASE_BIT is also its code.
#define CLASS_BLANK(d, a)                                                             \
	B_EQ(d, a, K_CASE)

// d = a is white space; blank is the result of CLASS_BLANK. It changes t to the result of
// the tab range (9 to 13).
#define CLASS_SPACE(d, a, blank, t)                                                   \
	B_SUB(t, a, K_9)                                                                 \
	B_LE(d, t, K_4)                                                                  \
	B_OR(t, d, blank)                                                                \
	B_OR(d, t, t)
