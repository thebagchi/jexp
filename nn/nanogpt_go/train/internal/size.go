package internal

// The size of a new model from a number of parameters (n_params), as --depth of nanochat:
// n_embd = HeadSize * n_layer and n_head = n_layer, so each head has HeadSize values.

import (
	"math"
	"strconv"
	"strings"

	"github.com/thebagchi/jexp/nn/nanogpt_go/gpt"
)

// HeadSize is the size of a head of a model of n_params (n_embd = HeadSize * n_layer);
// MaxDepth is the most layers that SizeFor tries (GPT-2 1.5B has 48).
//
// Revisions:
//   - 2026-12-30 11:00: initial creation
const (
	HeadSize = 64
	MaxDepth = 256
)

// Count is a number of parameters: an integer, or a number with the suffix K, M or B (a
// thousand, a million, a billion), for example "10M" or "1.5B". 0 means no count.
//
// Revisions:
//   - 2026-12-30 11:00: initial creation
type Count int

// CountUnits are the suffixes of a Count and their values.
//
// Revisions:
//   - 2026-12-30 11:00: initial creation
const (
	CountK = 1e3
	CountM = 1e6
	CountB = 1e9
)

// CountOf reads a Count from a setting value: an integer, an integral float, or a string
// of a number with the suffix K, M or B. It gives false for a value that is 0 or less, not
// a whole number of parameters, or too large.
//
// Revisions:
//   - 2026-12-30 11:00: initial creation
func CountOf(v any) (Count, bool) {
	var f float64

	switch x := v.(type) {
	case int:
		f = float64(x)
	case float64:
		f = x
	case string:
		var ok bool

		if f, ok = CountText(x); !ok {
			return 0, false
		}
	default:
		return 0, false
	}

	if f < 1 || f > math.MaxInt32*float64(CountB) || f != math.Trunc(f) {
		return 0, false
	}

	return Count(f), true
}

// CountText reads the text of a Count: a number with the suffix K, M or B, or without.
//
// No benchmark: reads one setting, one time at the start.
//
// Revisions:
//   - 2026-12-30 11:00: initial creation
func CountText(text string) (float64, bool) {
	var (
		s    = strings.TrimSpace(text)
		unit = 1.0
	)

	for suffix, u := range map[string]float64{"K": CountK, "M": CountM, "B": CountB} {
		if rest, ok := strings.CutSuffix(s, suffix); ok {
			s, unit = rest, u

			break
		}
	}

	f, err := strconv.ParseFloat(s, 64)
	if err != nil {
		return 0, false
	}

	return math.Round(f * unit), true
}

// String gives the count in millions, as the log of the number of parameters.
//
// Revisions:
//   - 2026-12-30 11:00: initial creation
func (c Count) String() string {
	return strconv.FormatFloat(float64(c)/PerMillion, 'f', 2, 64) + "M"
}

// SizeFor gives the model size with n_embd = HeadSize * n_layer and n_head = n_layer
// whose number of parameters (gpt.ParamCount: all tensors, the position embedding too)
// is the nearest to target, for the block size, the vocabulary and the bias of the
// training. The count grows with n_layer (about 12 * n_layer * n_embd^2), so SizeFor
// stops at the first size above target.
//
// No benchmark: at most MaxDepth sums of the tensor sizes, one time at the start.
//
// Revisions:
//   - 2026-12-30 11:00: initial creation
func SizeFor(target Count, block, vocab int, bias bool) (gpt.Config, int) {
	var (
		best      gpt.Config
		bestCount int
	)

	for depth := 1; depth <= MaxDepth; depth++ {
		var (
			cfg = gpt.NewConfig(block, vocab).WithLayers(depth, depth, HeadSize*depth).
				WithBias(bias)
			n = gpt.ParamCount(cfg)
		)

		if depth == 1 || Distance(n, int(target)) < Distance(bestCount, int(target)) {
			best, bestCount = cfg, n
		}

		if n >= int(target) {
			break
		}
	}

	return best, bestCount
}

// Distance gives |a - b|.
//
// Revisions:
//   - 2026-12-30 11:00: initial creation
func Distance(a, b int) int {
	return max(a-b, b-a)
}
