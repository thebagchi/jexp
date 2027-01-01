package internal

// The KV cache of Generate: the keys and the values of all positions that the model saw.
// A new token then needs a forward pass of one row; its attention reads the keys and the
// values of the earlier positions from the cache. GPT-2 has absolute positions: when the
// text is longer than block_size, the window moves and the cache is not valid, so
// Generate runs the full window again for each token (as without a cache).

import (
	"fmt"

	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/algo"
)

// HeadRowMin is the smallest row of the scores of HeadCached; a longer row has HeadRowGrow
// times the room of the row before, so that the row is not new for each new token.
//
// Revisions:
//   - 2026-12-28 00:30: initial creation
const (
	HeadRowMin  = 64
	HeadRowGrow = 2
)

// KVCache keeps the keys and the values of the positions 0..n-1 of each layer. k and v
// are (n_layer, size, C): the layer, then the position, then the C values of the
// position (the heads one after the other), as the k and v parts of a row of qkv. With a
// kernel set of HalfRows, kh and vh keep them as float16 bits in place of k and v: half
// the memory and half the bytes that the attention of a new token reads. With q8 (Exec
// WithCacheQ8) kq and vq keep them as Q8 blocks (scales in ks and vs), in the order layer,
// head, position: the rows of a head one after the other (Q8Rows); layers holds the
// Q8Rows of each layer, so that CacheLayer makes no heap object. active is set while
// ForwardCached runs. resets counts the calls of ResetCache (a PromptCache of an earlier
// count is not valid).
//
// Revisions:
//   - 2026-12-22 22:23: initial creation
//   - 2026-12-26 05:00: float16 keys and values (kh, vh)
//   - 2026-12-27 06:00: Q8 keys and values (kq, vq)
//   - 2026-12-28 00:30: the Q8Rows of each layer (layers)
//   - 2027-01-01 09:36: the count of resets (resets)
type KVCache struct {
	k, v   []float32
	kh, vh []uint16
	kq, vq []byte
	ks, vs []float32
	sums   []int32
	layers []Q8Rows
	q8     bool
	size   int
	n      int
	resets int
	active bool
}

// Q8Rows are the keys and the values of one layer as Q8 blocks: the row of position j of
// head h (hs values) at (h*size + j)*hs in kq and vq, its scales at (h*size + j)*hs/32 in
// ks and vs. sums is the room for the block sums of EncodeBlocks (hs/32). keys and values
// are the same memory as algo.QRows of all heads (SetRows), so that a token makes no new
// rows and has no error.
//
// Revisions:
//   - 2026-12-27 06:00: initial creation
//   - 2026-12-28 16:00: keys and values (SetRows)
type Q8Rows struct {
	kq, vq       []byte
	ks, vs       []float32
	sums         []int32
	keys, values algo.QRows
	size, hs     int
}

// CacheRows are the keys and the values of one layer (rows of C values), float32 (k, v),
// float16 (kh, vh) or Q8 (q; the others are nil), and the position of the first new row.
//
// Revisions:
//   - 2026-12-22 22:23: initial creation
//   - 2026-12-26 05:00: float16 keys and values (kh, vh)
//   - 2026-12-27 06:00: Q8 keys and values (q)
type CacheRows struct {
	k, v   []float32
	kh, vh []uint16
	q      *Q8Rows
	start  int
}

// ResetCache empties the KV cache and makes room for size positions (at most block_size):
// Q8 with q8 and a head size of a multiple of 32, float16 if the kernel set has HalfRows,
// else float32. The buffers stay for the next call if they are large enough. It gives
// ErrInput for a size less than 1, ErrState for a model without weights.
//
// No benchmark: one call for each Generate; the loop sets the Q8Rows of the layers.
//
// Revisions:
//   - 2026-12-22 22:23: initial creation
//   - 2026-12-26 05:00: float16 keys and values (HalfRows)
//   - 2026-12-27 06:00: Q8 keys and values
//   - 2026-12-28 00:30: the Q8Rows of each layer
//   - 2026-12-28 08:30: an error for a wrong use, not a panic
//   - 2026-12-28 16:00: the QRows of each layer one time (SetRows)
//   - 2027-01-01 09:36: the count of resets
func (m *GPT) ResetCache(size int) error {
	if err := CheckModel(m); err != nil {
		return err
	}

	if size < 1 {
		return fmt.Errorf("%w: a KV cache of %d positions: it must be 1 or more", ErrInput,
			size)
	}

	var (
		hs = m.cfg.nEmbd / m.cfg.nHead
		kv = &m.kv
	)

	size = min(size, m.cfg.blockSize)

	var (
		n          = m.cfg.nLayer * size * m.cfg.nEmbd
		nf, nh, nq int
	)

	switch {
	case kv.q8 && hs%algo.QBlock8 == 0:
		nq = n
	case m.workers.kern.HalfRows():
		nh = n
	default:
		nf = n
	}

	kv.k, kv.v = Keep(kv.k, nf), Keep(kv.v, nf)
	kv.kh, kv.vh = Keep(kv.kh, nh), Keep(kv.vh, nh)
	kv.kq, kv.vq = Keep(kv.kq, nq), Keep(kv.vq, nq)
	kv.ks, kv.vs = Keep(kv.ks, nq/algo.QBlock8), Keep(kv.vs, nq/algo.QBlock8)
	kv.sums = Keep(kv.sums, min(nq, hs)/algo.QBlock8)
	kv.size, kv.n = size, 0
	kv.resets++
	kv.layers = Keep(kv.layers, min(nq, m.cfg.nLayer))

	for l := range kv.layers {
		n := size * m.cfg.nEmbd
		kv.layers[l] = Q8Rows{
			kq:     RowOf(kv.kq, l, n),
			vq:     RowOf(kv.vq, l, n),
			ks:     RowOf(kv.ks, l, n/algo.QBlock8),
			vs:     RowOf(kv.vs, l, n/algo.QBlock8),
			sums:   kv.sums,
			keys:   algo.QRows{},
			values: algo.QRows{},
			size:   size,
			hs:     hs,
		}

		if err := SetRows(&kv.layers[l]); err != nil {
			return fmt.Errorf("the Q8 rows of layer %d: %w", l, err)
		}
	}

	return nil
}

// SetRows makes the keys and the values of q: the rows of hs values in kq, ks and vq, vs.
//
// Revisions:
//   - 2026-12-28 16:00: initial creation (from Keys and Values)
func SetRows(q *Q8Rows) error {
	keys, err := algo.NewQRows(q.kq, q.ks, q.hs)
	if err != nil {
		return fmt.Errorf("keys: %w", err)
	}

	values, err := algo.NewQRows(q.vq, q.vs, q.hs)
	if err != nil {
		return fmt.Errorf("values: %w", err)
	}

	q.keys, q.values = keys, values

	return nil
}

// Keep gives b with n elements: b itself (its first n) if it has room for them, a new
// slice if not, nil for n = 0 (the memory of an unused kind goes to the GC).
//
// No benchmark: a call of make.
//
// Revisions:
//   - 2026-12-27 06:00: initial creation
func Keep[T any](b []T, n int) []T {
	switch {
	case n == 0:
		return nil
	case cap(b) >= n:
		return b[:n]
	default:
		return make([]T, n)
	}
}

// CacheLen gives the number of positions in the KV cache.
//
// Revisions:
//   - 2026-12-22 22:23: initial creation
//   - 2026-12-28 08:00: a function, not a method (not public API)
func CacheLen(m *GPT) int {
	return m.kv.n
}

// CacheLayer gives the keys and the values of layer l, and the position of the first
// new row (the number of positions in the cache).
//
// Revisions:
//   - 2026-12-22 22:23: initial creation
//   - 2026-12-26 05:00: float16 keys and values
//   - 2026-12-27 06:00: Q8 keys and values
//   - 2026-12-28 00:30: the Q8Rows of the layer from the cache (no heap object)
func CacheLayer(m *GPT, l int) CacheRows {
	var (
		kv = &m.kv
		n  = kv.size * m.cfg.nEmbd
		r  = CacheRows{k: nil, v: nil, kh: nil, vh: nil, q: nil, start: kv.n}
	)

	switch {
	case kv.kq != nil:
		r.q = &kv.layers[l]
	case kv.kh != nil:
		r.kh, r.vh = RowOf(kv.kh, l, n), RowOf(kv.vh, l, n)
	default:
		r.k, r.v = RowOf(kv.k, l, n), RowOf(kv.v, l, n)
	}

	return r
}

// ForwardCached runs the model on the new tokens of one sequence (batch 1) at the
// positions after the positions in the KV cache, and calculates the logits of the last
// new token into Logits()[:V]. The keys and the values of the new tokens go into the
// cache; the cache must have room for them (ResetCache). Backward is not possible after
// this call. It gives ErrState before the first ResetCache, ErrInput for no tokens, more
// tokens than the room in the cache, or an id that is not a token of the vocabulary.
//
// Benchmark: BenchmarkGenerate.
//
// Revisions:
//   - 2026-12-22 22:23: initial creation
//   - 2026-12-28 08:30: an error for a wrong use, not a panic
func (m *GPT) ForwardCached(inputs []int32) error {
	if err := CheckCached(m, inputs); err != nil {
		return err
	}

	t := len(inputs)
	Prepare(m, inputs, 1, t)

	m.kv.active = true
	RunBlocks(m, inputs, m.kv.n)
	m.kv.active = false
	m.back = false

	LastLogits(m)
	m.kv.n += t

	return nil
}

// CheckCached gives the error of ForwardCached for inputs, or nil.
//
// Revisions:
//   - 2026-12-28 08:30: initial creation (from the panic of ForwardCached)
func CheckCached(m *GPT, inputs []int32) error {
	if err := CheckModel(m); err != nil {
		return err
	}

	t := len(inputs)

	switch {
	case m.kv.size == 0:
		return fmt.Errorf("%w: no KV cache: call ResetCache first", ErrState)
	case t == 0 || m.kv.n+t > m.kv.size:
		return fmt.Errorf("%w: %d new tokens after %d do not fit in a KV cache of %d",
			ErrInput, t, m.kv.n, m.kv.size)
	}

	return CheckTokens(m, inputs, t)
}

// Attend runs the attention of a block. With an active KV cache, the keys and the values
// of the new rows go into the cache first; after the first positions, the attention
// reads all positions from the cache.
//
// Revisions:
//   - 2026-12-22 22:23: initial creation
//   - 2026-12-26 05:00: float16 keys and values
func Attend(m *GPT, l int, la LayerActs) {
	d := DimsOf(m)

	if m.kv.active {
		r := CacheLayer(m, l)
		r.Store(d.pool.kern, la.qkv, d.t, d.c)

		if r.start > 0 {
			d.CachedAttention(la.atty, la.qkv, r)

			return
		}
	}

	d.AttentionForward(la.atty, la.att, la.qkv)
}

// Store writes the keys and the values of t new rows of qkv into the rows
// start..start+t-1 (float16 with kh and vh, Q8 with q).
//
// Benchmark: BenchmarkCachedAttention.
//
// Revisions:
//   - 2026-12-22 22:23: initial creation
//   - 2026-12-26 05:00: float16 keys and values
//   - 2026-12-27 06:00: Q8 keys and values
func (r CacheRows) Store(kern *algo.Kernels, qkv []float32, t, c int) {
	s3 := QkvParts * c

	for i := range t {
		var (
			row = RowOf(qkv, i, s3)
			k   = row[PartK*c : (PartK+1)*c]
			v   = row[PartV*c : (PartV+1)*c]
		)

		switch {
		case r.q != nil:
			r.q.Store(kern, k, v, r.start+i)
		case r.kh != nil:
			kern.EncodeHalf(RowOf(r.kh, r.start+i, c), k)
			kern.EncodeHalf(RowOf(r.vh, r.start+i, c), v)
		default:
			copy(RowOf(r.k, r.start+i, c), k)
			copy(RowOf(r.v, r.start+i, c), v)
		}
	}
}

// Store writes the key k and the value v (C values each) of position j as Q8 blocks into
// the rows of each head.
//
// Benchmark: BenchmarkCachedLayers (q8).
//
// Revisions:
//   - 2026-12-27 06:00: initial creation
func (q Q8Rows) Store(kern *algo.Kernels, k, v []float32, j int) {
	nb := q.hs / algo.QBlock8

	for h := range len(k) / q.hs {
		var (
			at = h*q.size + j
			x  = h * q.hs
		)

		kern.EncodeBlocks(RowOf(q.kq, at, q.hs), RowOf(q.ks, at, nb), q.sums, k[x:x+q.hs])
		kern.EncodeBlocks(RowOf(q.vq, at, q.hs), RowOf(q.vs, at, nb), q.sums, v[x:x+q.hs])
	}
}

// Keys gives the Q8 key rows of head h: the rows h*size..(h+1)*size-1 of keys.
//
// Revisions:
//   - 2026-12-27 06:00: initial creation
//   - 2026-12-28 16:00: a part of keys (SetRows)
func (q Q8Rows) Keys(h int) algo.QRows {
	return q.keys.Part(h*q.size, (h+1)*q.size)
}

// Values gives the Q8 value rows of head h: the rows h*size..(h+1)*size-1 of values.
//
// Revisions:
//   - 2026-12-27 06:00: initial creation
//   - 2026-12-28 16:00: a part of values (SetRows)
func (q Q8Rows) Values(h int) algo.QRows {
	return q.values.Part(h*q.size, (h+1)*q.size)
}

// CachedAttention calculates the causal attention of the d.t new rows of qkv (batch 1)
// at the positions r.start..: new row i uses the keys and the values of the positions
// 0..start+i from the cache (Store must have added the new rows). out is (d.t, C). Each
// goroutine does whole heads.
//
// Revisions:
//   - 2026-12-22 22:23: initial creation
//   - 2026-12-28 00:30: a Task in place of a closure (no garbage)
func (d Dims) CachedAttention(out, qkv []float32, r CacheRows) {
	var (
		tp = &d.pool.scratch.tasks.heads
		t  = tp.Get()
	)

	t.args = HeadsArgs{d: d, out: out, qkv: qkv, r: r}
	d.pool.ParallelFor(d.nh, t.fn)
	tp.Put(t)
}

// HeadsArgs are the arguments of the Task of CachedAttention.
//
// Revisions:
//   - 2026-12-28 00:30: initial creation
type HeadsArgs struct {
	d        Dims
	out, qkv []float32
	r        CacheRows
}

// Part calculates the heads s..e-1 of CachedAttention with an AttnWork of the scratch.
//
// Benchmark: BenchmarkCachedAttention.
//
// Revisions:
//   - 2026-12-28 00:30: initial creation (from CachedAttention)
func (a *HeadsArgs) Part(s, e int) {
	w := GetAttnWork(a.d)

	for h := s; h < e; h++ {
		w.HeadCached(h, a.out, a.qkv, a.r)
	}

	a.d.pool.scratch.PutAttnWork(w)
}

// HeadCached calculates the attention of head h for each new row i: the scores of the
// positions 0..start+i (q . k * scale), the softmax, and the sum of the values with
// these weights. A new row is one vector q, thus the scores and the sum are dot4 and axpy4
// kernels on the rows of the cache, without the packing of the blocked product. With a
// float16 cache, one kernel call does all the rows of the head.
//
// Benchmark: BenchmarkCachedAttention.
//
// Revisions:
//   - 2026-12-22 22:23: initial creation
//   - 2026-12-23 17:08: the cached attention without the packing of the blocked product
//   - 2026-12-26 05:00: float16 keys and values
//   - 2026-12-27 00:30: the float16 kernels of all rows of a head
//   - 2026-12-27 06:00: Q8 keys and values (CachedScores, CachedValues)
//   - 2026-12-28 00:30: the row of the scores grows to twice its size (HeadRowMin)
func (w *AttnWork) HeadCached(h int, out, qkv []float32, r CacheRows) {
	d := w.d
	hs, s3, sc := d.c/d.nh, QkvParts*d.c, d.Scale()

	// more room: not a new row for each new token
	if n := r.start + d.t; len(w.row) < n {
		w.row = make([]float32, max(n, HeadRowGrow*len(w.row), HeadRowMin))
	}

	for i := range d.t {
		var (
			row = w.row[:r.start+i+1]
			q   = qkv[i*s3+h*hs : i*s3+(h+1)*hs]
			o   = out[i*d.c+h*hs : i*d.c+(h+1)*hs]
		)

		w.CachedScores(row, q, r, h)
		w.pool.SoftmaxCausal(row, len(row)-1, sc)
		clear(o)
		w.CachedValues(o, row, r, h)
	}
}

// CachedScores sets scores[j] to q . the key of position j of head h, with the kernels of
// the kind of the cache.
//
// Benchmark: BenchmarkCachedLayers.
//
// Revisions:
//   - 2026-12-27 06:00: initial creation
func (w *AttnWork) CachedScores(scores, q []float32, r CacheRows, h int) {
	var (
		c    = w.d.c
		hs   = c / w.d.nh
		kern = w.pool.kern
	)

	switch {
	case r.q != nil:
		w.qv.Set(kern, q)
		kern.DotRowsQ8(&w.qargs, scores, r.q.Keys(h), w.qv)
	case r.kh != nil:
		kern.DotRowsHalf(scores, r.kh[h*hs:], c, q)
	default:
		w.Scores(scores, q, r.k[h*hs:])
	}
}

// CachedValues adds to o the values of the positions of head h times their weights, with
// the kernels of the kind of the cache.
//
// Benchmark: BenchmarkCachedLayers.
//
// Revisions:
//   - 2026-12-27 06:00: initial creation
func (w *AttnWork) CachedValues(o, weights []float32, r CacheRows, h int) {
	var (
		c    = w.d.c
		hs   = c / w.d.nh
		kern = w.pool.kern
	)

	switch {
	case r.q != nil:
		kern.AxpyRowsQ8(o, r.q.Values(h), weights)
	case r.vh != nil:
		kern.AxpyRowsHalf(o, r.vh[h*hs:], c, weights)
	default:
		w.Values(o, weights, r.v[h*hs:])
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
