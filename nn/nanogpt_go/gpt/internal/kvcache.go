package internal

// The KV cache of Generate: the keys and the values of all positions that the model saw.
// A new token then needs a forward pass of one row; its attention reads the keys and the
// values of the earlier positions from the cache. GPT-2 has absolute positions: when the
// text is longer than block_size, the window moves and the cache is not valid, so
// Generate runs the full window again for each token (as without a cache).

import (
	"fmt"
)

// KVCache keeps the keys and the values of the positions 0..n-1 of each layer. k and v
// are (n_layer, size, C): the layer, then the position, then the C values of the
// position (the heads one after the other), as the k and v parts of a row of qkv. active
// is set while ForwardCached runs.
//
// Revisions:
//   - 2026-12-22 22:23: initial creation
type KVCache struct {
	k, v   []float32
	size   int
	n      int
	active bool
}

// CacheRows are the keys and the values of one layer (rows of C values), and the
// position of the first new row.
//
// Revisions:
//   - 2026-12-22 22:23: initial creation
type CacheRows struct {
	k, v  []float32
	start int
}

// ResetCache empties the KV cache and makes room for size positions (at most block_size).
// The buffers stay for the next call if they are large enough.
//
// Revisions:
//   - 2026-12-22 22:23: initial creation
func (m *GPT) ResetCache(size int) {
	size = min(size, m.cfg.blockSize)

	if n := m.cfg.nLayer * size * m.cfg.nEmbd; len(m.kv.k) < n {
		m.kv.k, m.kv.v = make([]float32, n), make([]float32, n)
	}

	m.kv.size, m.kv.n = size, 0
}

// CacheLen gives the number of positions in the KV cache.
//
// Revisions:
//   - 2026-12-22 22:23: initial creation
func (m *GPT) CacheLen() int {
	return m.kv.n
}

// CacheLayer gives the keys and the values of layer l, and the position of the first
// new row (the number of positions in the cache).
//
// Revisions:
//   - 2026-12-22 22:23: initial creation
func CacheLayer(m *GPT, l int) CacheRows {
	n := m.kv.size * m.cfg.nEmbd

	return CacheRows{k: RowOf(m.kv.k, l, n), v: RowOf(m.kv.v, l, n), start: m.kv.n}
}

// ForwardCached runs the model on the new tokens of one sequence (batch 1) at the
// positions after the positions in the KV cache, and calculates the logits of the last
// new token into Logits()[:V]. The keys and the values of the new tokens go into the
// cache; the cache must have room for them (ResetCache). Backward is not possible after
// this call.
//
// Benchmark: BenchmarkGenerate.
//
// Revisions:
//   - 2026-12-22 22:23: initial creation
func (m *GPT) ForwardCached(inputs []int32) {
	t := len(inputs)
	if t == 0 || m.kv.n+t > m.kv.size {
		panic(fmt.Sprintf("%d new tokens after %d do not fit in a KV cache of %d", t,
			m.kv.n, m.kv.size))
	}

	Prepare(m, inputs, 1, t)

	m.kv.active = true
	RunBlocks(m, inputs, m.kv.n)
	m.kv.active = false

	LastLogits(m)
	m.kv.n += t
}

// Attend runs the attention of a block. With an active KV cache, the keys and the values
// of the new rows go into the cache first; after the first positions, the attention
// reads all positions from the cache.
//
// Revisions:
//   - 2026-12-22 22:23: initial creation
func Attend(m *GPT, l int, la LayerActs) {
	d := DimsOf(m)

	if m.kv.active {
		r := CacheLayer(m, l)
		r.Store(la.qkv, d.t, d.c)

		if r.start > 0 {
			d.CachedAttention(la.atty, la.qkv, r)

			return
		}
	}

	d.AttentionForward(la.atty, la.att, la.qkv)
}

// Store copies the keys and the values of t new rows of qkv into the rows start..start+t-1.
//
// Benchmark: BenchmarkCachedAttention.
//
// Revisions:
//   - 2026-12-22 22:23: initial creation
func (r CacheRows) Store(qkv []float32, t, c int) {
	s3 := QkvParts * c

	for i := range t {
		row := RowOf(qkv, i, s3)
		copy(RowOf(r.k, r.start+i, c), row[PartK*c:(PartK+1)*c])
		copy(RowOf(r.v, r.start+i, c), row[PartV*c:(PartV+1)*c])
	}
}

// CachedAttention calculates the causal attention of the d.t new rows of qkv (batch 1)
// at the positions r.start..: new row i uses the keys and the values of the positions
// 0..start+i from the cache (Store must have added the new rows). out is (d.t, C). Each
// goroutine does whole heads.
//
// Revisions:
//   - 2026-12-22 22:23: initial creation
func (d Dims) CachedAttention(out, qkv []float32, r CacheRows) {
	d.pool.ParallelFor(d.nh, func(s, e int) {
		w := GetAttnWork(d)

		for h := s; h < e; h++ {
			w.HeadCached(h, out, qkv, r)
		}

		d.pool.scratch.PutAttnWork(w)
	})
}

// HeadCached calculates the attention of head h for each new row i: the scores of the
// positions 0..start+i (q . k * scale), the softmax, and the sum of the values with
// these weights. A new row is one vector q, thus the scores and the sum are dot4 and axpy4
// kernels on the rows of the cache, without the packing of the blocked product.
//
// Benchmark: BenchmarkCachedAttention.
//
// Revisions:
//   - 2026-12-22 22:23: initial creation
//   - 2026-12-23 17:08: the cached attention without the packing of the blocked product
func (w *AttnWork) HeadCached(h int, out, qkv []float32, r CacheRows) {
	d := w.d
	hs, s3, sc := d.c/d.nh, QkvParts*d.c, d.Scale()

	if n := r.start + d.t; len(w.row) < n {
		w.row = make([]float32, n)
	}

	for i := range d.t {
		var (
			row = w.row[:r.start+i+1]
			q   = qkv[i*s3+h*hs : i*s3+(h+1)*hs]
			o   = out[i*d.c+h*hs : i*d.c+(h+1)*hs]
		)

		w.Scores(row, q, r.k[h*hs:])
		w.pool.SoftmaxCausal(row, len(row)-1, sc)
		clear(o)
		w.Values(o, row, r.v[h*hs:])
	}
}

// Scores sets scores[j] to q . the key of position j (the row j of keys, d.c apart).
//
// Benchmark: BenchmarkCachedAttention.
//
// Revisions:
//   - 2026-12-23 17:08: initial creation
func (w *AttnWork) Scores(scores, q, keys []float32) {
	var (
		c = w.d.c
		j = 0
	)

	for ; j+TileRows <= len(scores); j += TileRows {
		w.pool.kern.Dot4(keys[j*c:], c, q, &w.sums)
		copy(scores[j:j+TileRows], w.sums[:])
	}

	for ; j < len(scores); j++ {
		var (
			key = keys[j*c : j*c+len(q)]
			sum float32
		)

		for t, x := range q {
			sum += x * key[t]
		}

		scores[j] = sum
	}
}

// Values adds to o the values of the positions (the rows of values, d.c apart) times
// their weights.
//
// Benchmark: BenchmarkCachedAttention.
//
// Revisions:
//   - 2026-12-23 17:08: initial creation
func (w *AttnWork) Values(o, weights, values []float32) {
	var (
		c = w.d.c
		j = 0
	)

	for ; j+TileRows <= len(weights); j += TileRows {
		copy(w.sums[:], weights[j:j+TileRows])
		w.pool.kern.Axpy4(o, values[j*c:], c, &w.sums)
	}

	for ; j < len(weights); j++ {
		var (
			v = values[j*c : j*c+len(o)]
			p = weights[j]
		)

		for t := range o {
			o[t] += p * v[t]
		}
	}
}
