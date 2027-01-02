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
// the memory and half the bytes that the attention of a new token reads. kind is the kind
// of Exec (WithCacheF32, WithCacheQ8, WithCacheQ4, WithCacheQ1): with a quantized kind,
// kq and vq keep them as the blocks of quant (scales in ks and vs), in the order layer,
// head, position: the rows of a head one after the other (CacheQRows); layers holds the
// CacheQRows of each layer, so that CacheLayer makes no heap object. active is set while
// ForwardCached runs. resets counts the calls of ResetCache (a PromptCache of an earlier
// count is not valid).
//
// Revisions:
//   - 2026-12-22 22:23: initial creation
//   - 2026-12-26 05:00: float16 keys and values (kh, vh)
//   - 2026-12-27 06:00: Q8 keys and values (kq, vq)
//   - 2026-12-28 00:30: the Q8Rows of each layer (layers)
//   - 2027-01-01 09:36: the count of resets (resets)
//   - 2027-01-01 19:58: float32 with f32 (WithCacheF32)
//   - 2027-01-01 21:03: the kind of Exec (kind) and the kind of the blocks (quant): Q4, Q1
type KVCache struct {
	k, v   []float32
	kh, vh []uint16
	kq, vq []byte
	ks, vs []float32
	sums   []int32
	layers []CacheQRows
	kind   CacheKind
	quant  algo.QKind
	size   int
	n      int
	resets int
	active bool
}

// CacheQRows are the keys and the values of one layer as the blocks of kind (algo.QRows):
// the row of position j of head h (hs values) is row h*size + j of keys and values, in kq
// and vq (algo.QRowBytes of the kind for each row) and ks and vs (hs/algo.QRowBlock scales
// for each row). sums is the room for the block sums of EncodeBlocks (hs/32, Q8). keys and
// values are the same memory as algo.QRows of all heads (SetRows), so that a token makes no
// new rows and has no error.
//
// Revisions:
//   - 2026-12-27 06:00: initial creation (Q8Rows)
//   - 2026-12-28 16:00: keys and values (SetRows)
//   - 2027-01-01 21:03: the kind of the blocks: Q8, Q4 or Q1 (Q8Rows is now CacheQRows)
type CacheQRows struct {
	kq, vq       []byte
	ks, vs       []float32
	sums         []int32
	keys, values algo.QRows
	size, hs     int
	kind         algo.QKind
}

// CacheRows are the keys and the values of one layer (rows of C values), float32 (k, v),
// float16 (kh, vh) or quantized (q; the others are nil), and the position of the first new
// row.
//
// Revisions:
//   - 2026-12-22 22:23: initial creation
//   - 2026-12-26 05:00: float16 keys and values (kh, vh)
//   - 2026-12-27 06:00: Q8 keys and values (q)
//   - 2027-01-01 21:03: all quantized kinds (CacheQRows)
type CacheRows struct {
	k, v   []float32
	kh, vh []uint16
	q      *CacheQRows
	start  int
}

// ResetCache empties the KV cache and makes room for size positions (at most block_size):
// the quantized kind of Exec if the head size fits (CacheQuant), float16 if the kernel set
// has HalfRows and the kind is not CacheF32, else float32. The buffers stay for the next
// call if they are large enough. It gives ErrInput for a size less than 1, ErrState for a
// model without weights.
//
// No benchmark: one call for each Generate; the loop sets the CacheQRows of the layers.
//
// Revisions:
//   - 2026-12-22 22:23: initial creation
//   - 2026-12-26 05:00: float16 keys and values (HalfRows)
//   - 2026-12-27 06:00: Q8 keys and values
//   - 2026-12-28 00:30: the Q8Rows of each layer
//   - 2026-12-28 08:30: an error for a wrong use, not a panic
//   - 2026-12-28 16:00: the QRows of each layer one time (SetRows)
//   - 2027-01-01 09:36: the count of resets
//   - 2027-01-01 16:04: the code in ResetKV (also for the caches of a batch)
//   - 2027-01-01 19:58: float32 with f32 (WithCacheF32)
//   - 2027-01-01 21:03: the Q4 and Q1 kinds
func (m *GPT) ResetCache(size int) error {
	if err := CheckModel(m); err != nil {
		return err
	}

	if size < 1 {
		return fmt.Errorf("%w: a KV cache of %d positions: it must be 1 or more", ErrInput,
			size)
	}

	return ResetKV(m, &m.kv, size)
}

// ResetMore empties the caches of the rows 1..n-1 of a batch (CacheOf) and makes room for
// size positions in each, of the kind of the cache of row 0 (kind). The cache of row 0
// does not change (ResetCache). Each cache keeps its memory for the next call.
//
// No benchmark: one call for each batch of GenerateSamples.
//
// Revisions:
//   - 2027-01-01 16:04: initial creation
//   - 2027-01-01 19:58: the float32 kind (f32)
//   - 2027-01-01 21:03: one kind field (kind)
func ResetMore(m *GPT, n, size int) error {
	if n-1 > len(m.more) {
		m.more = append(m.more, make([]KVCache, n-1-len(m.more))...)
	}

	for i := range n - 1 {
		kv := &m.more[i]
		kv.kind = m.kv.kind // the kind of row 0

		if err := ResetKV(m, kv, size); err != nil {
			return err
		}
	}

	return nil
}

// CacheOf gives the KV cache of row b of a batch: m.kv for row 0, m.more[b-1] for the
// others (ResetMore).
//
// Revisions:
//   - 2027-01-01 16:04: initial creation
func CacheOf(m *GPT, b int) *KVCache {
	if b == 0 {
		return &m.kv
	}

	return &m.more[b-1]
}

// ResetKV is ResetCache for the cache kv of m (size >= 1).
//
// No benchmark: one call for each Generate; the loop sets the CacheQRows of the layers.
//
// Revisions:
//   - 2027-01-01 16:04: initial creation (from ResetCache)
//   - 2027-01-01 19:58: float32 with f32 (WithCacheF32)
//   - 2027-01-01 21:03: the quantized kinds of CacheQuant (Q8, Q4, Q1)
func ResetKV(m *GPT, kv *KVCache, size int) error {
	hs := m.cfg.nEmbd / m.cfg.nHead
	size = min(size, m.cfg.blockSize)

	var (
		n          = m.cfg.nLayer * size * m.cfg.nEmbd
		quant      = CacheQuant(kv.kind, hs)
		nf, nh, nq int
	)

	switch {
	case quant != 0:
		nq = n
	case m.workers.kern.HalfRows() && kv.kind != CacheF32:
		nh = n
	default:
		nf = n
	}

	var (
		qb = algo.QRowBytes(quant, nq)
		qs = nq / max(algo.QRowBlock(quant), 1)
	)

	kv.k, kv.v = Keep(kv.k, nf), Keep(kv.v, nf)
	kv.kh, kv.vh = Keep(kv.kh, nh), Keep(kv.vh, nh)
	kv.kq, kv.vq = Keep(kv.kq, qb), Keep(kv.vq, qb)
	kv.ks, kv.vs = Keep(kv.ks, qs), Keep(kv.vs, qs)
	kv.sums = Keep(kv.sums, min(nq, hs)/algo.QBlock8)
	kv.size, kv.n, kv.quant = size, 0, quant
	kv.resets++
	kv.layers = Keep(kv.layers, min(nq, m.cfg.nLayer))

	return SetLayers(m, kv)
}

// SetLayers makes the CacheQRows of each layer of the quantized cache kv: the rows of the
// layer l in kq, vq, ks and vs (SetRows).
//
// No benchmark: one call for each Generate, a loop over the layers.
//
// Revisions:
//   - 2027-01-01 21:03: initial creation (from ResetKV)
func SetLayers(m *GPT, kv *KVCache) error {
	var (
		hs = m.cfg.nEmbd / m.cfg.nHead
		n  = kv.size * m.cfg.nEmbd
		qb = algo.QRowBytes(kv.quant, n)
		qs = n / max(algo.QRowBlock(kv.quant), 1)
	)

	for l := range kv.layers {
		kv.layers[l] = CacheQRows{
			kq:     RowOf(kv.kq, l, qb),
			vq:     RowOf(kv.vq, l, qb),
			ks:     RowOf(kv.ks, l, qs),
			vs:     RowOf(kv.vs, l, qs),
			sums:   kv.sums,
			keys:   algo.QRows{},
			values: algo.QRows{},
			size:   kv.size,
			hs:     hs,
			kind:   kv.quant,
		}

		if err := SetRows(&kv.layers[l]); err != nil {
			return fmt.Errorf("the %v rows of layer %d: %w", kv.quant, l, err)
		}
	}

	return nil
}

// CacheQuant gives the kind of the blocks of the cache kind for heads of hs values: Q8, Q4
// or Q1, or 0 for a kind that is not quantized or a head size that is not a multiple of
// the block of the kind (algo.QRowBlock: 32, or 64 for Q1); the cache is then float16 or
// float32.
//
// No benchmark: a switch.
//
// Revisions:
//   - 2027-01-01 21:03: initial creation
func CacheQuant(kind CacheKind, hs int) algo.QKind {
	var quant algo.QKind

	switch kind {
	case CacheQ8:
		quant = algo.QKindQ8
	case CacheQ4:
		quant = algo.QKindQ4
	case CacheQ1:
		quant = algo.QKindQ1
	case CacheDefault, CacheF32:
		return 0
	}

	if quant == 0 || hs%algo.QRowBlock(quant) != 0 {
		return 0
	}

	return quant
}

// SetRows makes the keys and the values of q: the rows of hs values of the kind in kq, ks
// and vq, vs.
//
// Revisions:
//   - 2026-12-28 16:00: initial creation (from Keys and Values)
//   - 2027-01-01 21:03: the rows of the kind (NewQRowsOf)
func SetRows(q *CacheQRows) error {
	keys, err := algo.NewQRowsOf(q.kind, q.kq, q.ks, q.hs)
	if err != nil {
		return fmt.Errorf("keys: %w", err)
	}

	values, err := algo.NewQRowsOf(q.kind, q.vq, q.vs, q.hs)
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

// CacheLayer gives the keys and the values of layer l in the cache kv of m, and the
// position of the first new row (the number of positions in the cache).
//
// Revisions:
//   - 2026-12-22 22:23: initial creation
//   - 2026-12-26 05:00: float16 keys and values
//   - 2026-12-27 06:00: Q8 keys and values
//   - 2026-12-28 00:30: the Q8Rows of the layer from the cache (no heap object)
//   - 2027-01-01 16:04: the cache kv (a row of a batch)
func CacheLayer(m *GPT, kv *KVCache, l int) CacheRows {
	var (
		n = kv.size * m.cfg.nEmbd
		r = CacheRows{k: nil, v: nil, kh: nil, vh: nil, q: nil, start: kv.n}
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
//   - 2027-01-01 16:04: a batch of 1 (ForwardBatch)
func (m *GPT) ForwardCached(inputs []int32) error {
	return ForwardBatch(m, inputs, 1)
}

// ForwardBatch is ForwardCached for a batch of b sequences of the same length: inputs are b
// rows of len(inputs)/b tokens, row i at the positions after the positions in the cache of
// row i (CacheOf; all the caches have the same number of positions). The logits of the last
// token of row i go into Logits()[i*V:(i+1)*V]: with one token in each row, one matrix
// product for all rows. The errors are those of ForwardCached; ErrInput also for a length of
// inputs that is not a multiple of b, or caches of the rows with other positions or room.
//
// Benchmark: BenchmarkGenerateSamples, BenchmarkForwardRows.
//
// Revisions:
//   - 2027-01-01 16:04: initial creation (from ForwardCached)
func ForwardBatch(m *GPT, inputs []int32, b int) error {
	if err := CheckCached(m, inputs, b); err != nil {
		return err
	}

	t := len(inputs) / b
	Prepare(m, inputs, b, t)

	m.kv.active = true
	RunBlocks(m, inputs, m.kv.n)
	m.kv.active = false
	m.back = false

	LastLogits(m)

	for i := range b {
		CacheOf(m, i).n += t
	}

	return nil
}

// CheckCached gives the error of ForwardBatch for inputs in b rows, or nil.
//
// Benchmark: BenchmarkForwardRows.
//
// Revisions:
//   - 2026-12-28 08:30: initial creation (from the panic of ForwardCached)
//   - 2027-01-01 16:04: b rows (the caches of a batch)
func CheckCached(m *GPT, inputs []int32, b int) error {
	if err := CheckModel(m); err != nil {
		return err
	}

	if b < 1 || len(inputs)%b != 0 || b-1 > len(m.more) {
		return fmt.Errorf("%w: %d tokens in %d rows (%d caches)", ErrInput, len(inputs), b,
			len(m.more)+1)
	}

	t := len(inputs) / b

	switch {
	case m.kv.size == 0:
		return fmt.Errorf("%w: no KV cache: call ResetCache first", ErrState)
	case t == 0 || m.kv.n+t > m.kv.size:
		return fmt.Errorf("%w: %d new tokens after %d do not fit in a KV cache of %d",
			ErrInput, t, m.kv.n, m.kv.size)
	}

	if err := CheckRows(m, b); err != nil {
		return err
	}

	return CheckTokens(m, inputs, len(inputs))
}

// CheckRows gives ErrInput if the cache of a row 1..b-1 of a batch has other positions or
// other room than the cache of row 0.
//
// Benchmark: BenchmarkForwardRows.
//
// Revisions:
//   - 2027-01-01 16:04: initial creation
func CheckRows(m *GPT, b int) error {
	for i := 1; i < b; i++ {
		if kv := CacheOf(m, i); kv.n != m.kv.n || kv.size != m.kv.size {
			return fmt.Errorf("%w: the cache of row %d has %d of %d positions, row 0 "+
				"%d of %d", ErrInput, i, kv.n, kv.size, m.kv.n, m.kv.size)
		}
	}

	return nil
}

// CopyKV copies the positions of the cache src into dst (the same kind and size, ResetMore):
// the prompt of a batch into the caches of the other rows.
//
// No benchmark: a copy of the memory of the positions (BenchmarkGenerateSamples).
//
// Revisions:
//   - 2027-01-01 16:04: initial creation
//   - 2027-01-01 21:03: the quantized rows of all kinds (CopyQuant)
func CopyKV(m *GPT, dst, src *KVCache) {
	var (
		c     = m.cfg.nEmbd
		hs    = c / m.cfg.nHead
		layer = src.size * c
		used  = src.n * c
	)

	for l := range m.cfg.nLayer {
		at := l * layer

		switch {
		case src.kq != nil:
			for h := range m.cfg.nHead {
				CopyQuant(dst, src, at+h*src.size*hs, src.n*hs)
			}
		case src.kh != nil:
			copy(dst.kh[at:at+used], src.kh[at:at+used])
			copy(dst.vh[at:at+used], src.vh[at:at+used])
		default:
			copy(dst.k[at:at+used], src.k[at:at+used])
			copy(dst.v[at:at+used], src.v[at:at+used])
		}
	}

	dst.n = src.n
}

// CopyQuant copies n values of the quantized rows of src, from value x of kq and vq (the
// bytes and the scales of the kind of the blocks), into dst.
//
// No benchmark: a copy of memory (CopyKV).
//
// Revisions:
//   - 2027-01-01 21:03: initial creation (from CopyKV)
func CopyQuant(dst, src *KVCache, x, n int) {
	var (
		block  = algo.QRowBlock(src.quant)
		xb, nb = algo.QRowBytes(src.quant, x), algo.QRowBytes(src.quant, n)
		xs, ns = x / block, n / block
	)

	copy(dst.kq[xb:xb+nb], src.kq[xb:xb+nb])
	copy(dst.vq[xb:xb+nb], src.vq[xb:xb+nb])
	copy(dst.ks[xs:xs+ns], src.ks[xs:xs+ns])
	copy(dst.vs[xs:xs+ns], src.vs[xs:xs+ns])
}

// Attend runs the attention of a block. With an active KV cache, the keys and the values
// of the new rows of each row of the batch go into its cache first (CacheOf); after the
// first positions, the attention reads all positions from the caches.
//
// Benchmark: BenchmarkForwardRows.
//
// Revisions:
//   - 2026-12-22 22:23: initial creation
//   - 2026-12-26 05:00: float16 keys and values
//   - 2027-01-01 16:04: a cache for each row of the batch (m.rows)
func Attend(m *GPT, l int, la LayerActs) {
	d := DimsOf(m)

	if m.kv.active {
		if len(m.rows) < d.b {
			m.rows = make([]CacheRows, d.b)
		}

		rs := m.rows[:d.b]
		for b := range rs {
			rs[b] = CacheLayer(m, CacheOf(m, b), l)
			rs[b].Store(d.pool.kern, la.qkv[b*d.t*QkvParts*d.c:], d.t, d.c)
		}

		if m.kv.n > 0 {
			d.CachedAttention(la.atty, la.qkv, rs)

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

// Store writes the key k and the value v (C values each) of position j as the blocks of the
// kind into the rows of each head (EncodeRowQ).
//
// Benchmark: BenchmarkCachedLayers (q8).
//
// Revisions:
//   - 2026-12-27 06:00: initial creation
//   - 2027-01-01 21:03: all kinds (EncodeRowQ)
func (q CacheQRows) Store(kern *algo.Kernels, k, v []float32, j int) {
	for h := range len(k) / q.hs {
		var (
			at = h*q.size + j
			x  = h * q.hs
		)

		kern.EncodeRowQ(q.keys, at, k[x:x+q.hs], q.sums)
		kern.EncodeRowQ(q.values, at, v[x:x+q.hs], q.sums)
	}
}

// Keys gives the key rows of head h: the rows h*size..(h+1)*size-1 of keys.
//
// Revisions:
//   - 2026-12-27 06:00: initial creation
//   - 2026-12-28 16:00: a part of keys (SetRows)
func (q CacheQRows) Keys(h int) algo.QRows {
	return q.keys.Part(h*q.size, (h+1)*q.size)
}

// Values gives the value rows of head h: the rows h*size..(h+1)*size-1 of values.
//
// Revisions:
//   - 2026-12-27 06:00: initial creation
//   - 2026-12-28 16:00: a part of values (SetRows)
func (q CacheQRows) Values(h int) algo.QRows {
	return q.values.Part(h*q.size, (h+1)*q.size)
}

// CachedAttention calculates the causal attention of the d.t new rows of each row b of the
// batch in qkv at the positions rs[b].start..: new row i uses the keys and the values of the
// positions 0..start+i from the cache of its row (Store must have added the new rows). out
// is (len(rs)*d.t, C). Each goroutine does whole heads of a row.
//
// Revisions:
//   - 2026-12-22 22:23: initial creation
//   - 2026-12-28 00:30: a Task in place of a closure (no garbage)
//   - 2027-01-01 16:04: the rows of a batch (rs), one task list for all of them
func (d Dims) CachedAttention(out, qkv []float32, rs []CacheRows) {
	var (
		tp = &d.pool.scratch.tasks.heads
		t  = tp.Get()
	)

	t.args = HeadsArgs{d: d, out: out, qkv: qkv, rs: rs}
	d.pool.ParallelFor(len(rs)*d.nh, t.fn)
	tp.Put(t)
}

// HeadsArgs are the arguments of the Task of CachedAttention.
//
// Revisions:
//   - 2026-12-28 00:30: initial creation
//   - 2027-01-01 16:04: the cache rows of each row of the batch (rs)
type HeadsArgs struct {
	d        Dims
	out, qkv []float32
	rs       []CacheRows
}

// Part calculates the heads s..e-1 of CachedAttention (head j is head j%nh of row j/nh of
// the batch) with an AttnWork of the scratch.
//
// Benchmark: BenchmarkCachedAttention.
//
// Revisions:
//   - 2026-12-28 00:30: initial creation (from CachedAttention)
//   - 2027-01-01 16:04: the rows of a batch
func (a *HeadsArgs) Part(s, e int) {
	var (
		w     = GetAttnWork(a.d)
		nh, t = a.d.nh, a.d.t
		s3, c = QkvParts * a.d.c, a.d.c
	)

	for j := s; j < e; j++ {
		b := j / nh
		w.HeadCached(j%nh, a.out[b*t*c:], a.qkv[b*t*s3:], a.rs[b])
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
//   - 2027-01-01 21:03: all quantized kinds (DotRowsQ)
func (w *AttnWork) CachedScores(scores, q []float32, r CacheRows, h int) {
	var (
		c    = w.d.c
		hs   = c / w.d.nh
		kern = w.pool.kern
	)

	switch {
	case r.q != nil:
		w.qv.Set(kern, q)
		kern.DotRowsQ(&w.qargs, scores, r.q.Keys(h), w.qv)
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
//   - 2027-01-01 21:03: all quantized kinds (AxpyRowsQ)
func (w *AttnWork) CachedValues(o, weights []float32, r CacheRows, h int) {
	var (
		c    = w.d.c
		hs   = c / w.d.nh
		kern = w.pool.kern
	)

	switch {
	case r.q != nil:
		kern.AxpyRowsQ(o, r.q.Values(h), weights)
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
