package internal

import (
	"slices"
	"testing"
)

// TestTokenBytes checks the bytes of each token, and 0 for <|endoftext|>.
func TestTokenBytes(t *testing.T) {
	t.Parallel()

	v, err := Train(KindChars, "aé", 0)
	if err != nil {
		t.Fatal(err)
	}

	v.tokens = append(v.tokens, []byte(EndOfText), []byte("abc"))

	var (
		got  = v.TokenBytes()
		want = make([]int, 0, len(v.tokens))
	)

	for _, tok := range v.tokens[:len(v.tokens)-2] {
		want = append(want, len(tok))
	}

	want = append(want, 0, 3)
	if !slices.Equal(got, want) {
		t.Errorf("got %v, want %v", got, want)
	}

	if slices.Max(got[:len(got)-2]) != 2 { // é is 2 bytes
		t.Errorf("got %v, want a token of 2 bytes", got)
	}
}
