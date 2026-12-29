package internal

// TileArgs are the arguments of a tile kernel: C (tileRows rows, tileWidth columns) +=
// sum over k of a[r*aRow + k*aK] * b[k*bStride + j]. With panels > 1 the kernel does
// that many tiles side by side, with the same A: tile p has the columns p*tileWidth.. of
// C and B at b[p*k*bStride:] (packed panels one after the other). The assembly code
// reads the fields at fixed offsets (simd_*.s): c 0, cStride 24, a 32, aRow 56, aK 64,
// b 72, bStride 96, k 104, panels 112. All strides count floats.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type TileArgs struct {
	c       []float32
	cStride int
	a       []float32
	aRow    int
	aK      int
	b       []float32
	bStride int
	k       int
	panels  int
}

// SetC sets the tile of C and the stride of its rows: C(r, j) at c[r*stride + j]. Tile and
// Narrow check the slices of the arguments (CheckTile) and panic if a tile is not in them.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 16:00: the preconditions
func (t *TileArgs) SetC(c []float32, stride int) {
	t.c, t.cStride = c, stride
}

// C gives the tile of C and the stride of its rows.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (t *TileArgs) C() ([]float32, int) {
	return t.c, t.cStride
}

// SetA sets A (packed, or the matrix itself if ReadsA): A(r, k) is at a[r*row + k*step].
// a has the TileRows() rows of the K values, else Tile panics.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 16:00: the preconditions
func (t *TileArgs) SetA(a []float32, row, step int) {
	t.a, t.aRow, t.aK = a, row, step
}

// SetB sets B (packed, or the matrix itself if its rows are contiguous): B(k, j) is at
// b[k*stride + j]. All tile kernels read B with any stride. b has the K rows of each of the
// Panels() tiles, one after the other, else Tile panics.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 16:00: the preconditions
func (t *TileArgs) SetB(b []float32, stride int) {
	t.b, t.bStride = b, stride
}

// SetK sets the number of k values: 0 or more.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 16:00: the preconditions
func (t *TileArgs) SetK(k int) {
	t.k = k
}

// SetPanels sets the number of tiles side by side (at least 1).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (t *TileArgs) SetPanels(n int) {
	t.panels = n
}

// Panels gives the number of tiles side by side (at least 1).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (t *TileArgs) Panels() int {
	return max(t.panels, 1)
}

// Panel gives the arguments of tile p of the tiles side by side, for tiles of width
// columns: p in 0..Panels()-1 and width the width of the kernel, else it panics or the
// tile is not tile p.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-28 16:00: the preconditions
func (t *TileArgs) Panel(p, width int) TileArgs {
	s := *t
	s.c = t.c[p*width:]
	s.b = t.b[p*t.k*t.bStride:]
	s.panels = 1

	return s
}

// CheckTile panics if a tile (rows x width) reads or writes outside the slices;
// the assembly code has no bounds checks.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (t *TileArgs) CheckTile(rows, width int) {
	n := t.Panels()
	_ = t.c[(rows-1)*t.cStride+n*width-1]

	if t.k > 0 {
		_ = t.a[(rows-1)*t.aRow+(t.k-1)*t.aK]
		_ = t.b[(n*t.k-1)*t.bStride+width-1]
	}
}

// PackRowsGo copies len(ap)/k rows of A, k values each, into the packed layout of the
// tile kernels: ap[kk*rows + r] = a[r*row + kk].
//
// Benchmark: BenchmarkPackRows, BenchmarkPackColumns.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func PackRowsGo(ap, a []float32, row, k int) {
	if k == 0 {
		return
	}

	rows := len(ap) / k

	for r := range rows {
		for kk, v := range a[r*row : r*row+k] {
			ap[kk*rows+r] = v
		}
	}
}

// TileGoFull is the tile kernel of the go set: 4 rows, TileWidthGo columns, in blocks
// of 2 rows and 4 columns (8 sums: few enough for the registers of amd64 and arm64).
//
// Benchmark: BenchmarkTile.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func TileGoFull(t *TileArgs) {
	t.CheckTile(TileRows, TileWidthGo)

	for p := range t.Panels() {
		s := t.Panel(p, TileWidthGo)

		for r := 0; r < TileRows; r += 2 {
			for j := 0; j < TileWidthGo; j += 4 {
				Tile2x4(&s, r, j)
			}
		}
	}
}

// Tile2x4 does the rows r and r+1 and the columns j..j+3 of a tile.
//
// Benchmark: BenchmarkTile.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func Tile2x4(t *TileArgs, r, j int) {
	c0, c1 := t.c[r*t.cStride+j:], t.c[(r+1)*t.cStride+j:]
	x0, x1 := Load4(c0), Load4(c1)
	a, b := t.a[r*t.aRow:], t.b[j:]

	for k := range t.k {
		var (
			bk = Load4(b[k*t.bStride:])
			ak = a[k*t.aK:]
		)

		x0 = x0.Madd(ak[0], bk)
		x1 = x1.Madd(ak[t.aRow], bk)
	}

	x0.Store(c0)
	x1.Store(c1)
}

// Load4 gives the first 4 floats of x.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Load4(x []float32) Vec4 {
	x = x[:4]

	return Vec4{x[0], x[1], x[2], x[3]}
}

// Store writes v to the first 4 floats of x.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (v Vec4) Store(x []float32) {
	x = x[:4]
	x[0], x[1], x[2], x[3] = v.v0, v.v1, v.v2, v.v3
}

// Madd gives v + a*b.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (v Vec4) Madd(a float32, b Vec4) Vec4 {
	return Vec4{v.v0 + a*b.v0, v.v1 + a*b.v1, v.v2 + a*b.v2, v.v3 + a*b.v3}
}

// Vec4 is 4 floats; the compiler keeps the fields of a small struct in registers.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Vec4 struct {
	v0, v1, v2, v3 float32
}

// PackPanelGo copies len(panel)/k columns of B, k rows, into the packed layout of the
// tile kernels: panel[kk*width + j] = b[kk*stride + j].
//
// Benchmark: BenchmarkPackPanel.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 21:41: a benchmark for each function, convention check
func PackPanelGo(panel, b []float32, stride, k int) {
	if k == 0 {
		return
	}

	width := len(panel) / k

	for kk := range k {
		copy(panel[kk*width:(kk+1)*width], b[kk*stride:kk*stride+width])
	}
}
