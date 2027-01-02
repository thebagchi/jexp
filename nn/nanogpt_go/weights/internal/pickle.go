package internal

// A reader of Python pickle data, for the data.pkl of a PyTorch checkpoint (torch.save uses
// protocol 2; the reader also knows the opcodes of protocols 3 and 4). It runs no code: a
// global is only a name (Global), and a call of a global (REDUCE) makes an OrderedDict, a
// Tensor, or an Object that keeps the call. Values: nil (None), bool, int64, float64, string,
// []byte, Tuple, *List, *Dict, Global, *Storage, *Tensor and *Object.

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"math"
)

// The opcodes of pickle that Machine runs, with the names of pickletools.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
const (
	CodeMark            = '('
	CodeStop            = '.'
	CodePop             = '0'
	CodePopMark         = '1'
	CodeDup             = '2'
	CodeBinFloat        = 'G'
	CodeBinInt          = 'J'
	CodeBinInt1         = 'K'
	CodeBinInt2         = 'M'
	CodeNone            = 'N'
	CodeBinPersID       = 'Q'
	CodeReduce          = 'R'
	CodeBinUnicode      = 'X'
	CodeEmptyList       = ']'
	CodeAppend          = 'a'
	CodeBuild           = 'b'
	CodeGlobal          = 'c'
	CodeDict            = 'd'
	CodeEmptyDict       = '}'
	CodeAppends         = 'e'
	CodeBinGet          = 'h'
	CodeLongBinGet      = 'j'
	CodeList            = 'l'
	CodeBinPut          = 'q'
	CodeLongBinPut      = 'r'
	CodeSetItem         = 's'
	CodeTuple           = 't'
	CodeEmptyTuple      = ')'
	CodeSetItems        = 'u'
	CodeProto           = 0x80
	CodeNewObj          = 0x81
	CodeTuple1          = 0x85
	CodeTuple2          = 0x86
	CodeTuple3          = 0x87
	CodeNewTrue         = 0x88
	CodeNewFalse        = 0x89
	CodeLong1           = 0x8a
	CodeBinBytes        = 'B'
	CodeShortBinBytes   = 'C'
	CodeShortBinUnicode = 0x8c
	CodeBinUnicode8     = 0x8d
	CodeEmptySet        = 0x8f
	CodeAddItems        = 0x90
	CodeFrozenSet       = 0x91
	CodeStackGlobal     = 0x93
	CodeMemoize         = 0x94
	CodeFrame           = 0x95
)

// MaxProto is the highest pickle protocol that Machine reads; MaxLong the most bytes of a
// LONG1 integer (an int64); Bits8 the bits of a byte; Pair the items of a key and a value,
// or of the two items of TUPLE2; Triple the items of TUPLE3.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
//   - 2026-12-30 14:57: Pair and Triple
const (
	MaxProto = 5
	MaxLong  = 8
	Bits8    = 8
	Pair     = 2
	Triple   = 3
)

// The globals that REDUCE knows: an OrderedDict, a tensor, a parameter.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
const (
	GlobalOrderedDict = "collections.OrderedDict"
	GlobalTensor      = "torch._utils._rebuild_tensor_v2"
	GlobalParameter   = "torch._utils._rebuild_parameter"
	PersistentStorage = "storage"
)

// The number of arguments of _rebuild_tensor_v2 (6, or 7 with the metadata), of
// _rebuild_parameter, and of the persistent id of a storage.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
const (
	TensorArgs    = 6
	ParameterArgs = 3
	StorageID     = 5
)

// Tuple is a Python tuple.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
type Tuple []any

// List is a Python list (or set): a pointer, because APPENDS changes it after it is on the
// stack.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
type List struct {
	items []any
}

// Dict is a Python dict or OrderedDict, with its keys in order.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
type Dict struct {
	keys   []any
	values []any
}

// Global is a module and a name of GLOBAL, for example "torch._utils._rebuild_tensor_v2".
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
type Global string

// Object is the call of a global that Machine does not know: the global, the arguments and
// the state of BUILD.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
type Object struct {
	fn    Global
	args  Tuple
	state any
}

// Storage is a storage of a PyTorch checkpoint: its key (the file data/<key>), its data
// type (from the storage type, "" for a type that is not a float type) and its number of
// values.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
type Storage struct {
	key   string
	dtype DType
	numel int
}

// Tensor is a tensor of a PyTorch checkpoint: a part of a storage, with an offset (in
// values), a shape and strides.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
type Tensor struct {
	storage *Storage
	offset  int
	shape   []int
	stride  []int
}

// ShowLen is the largest number of characters of a string that Show gives.
//
// Revisions:
//   - 2027-01-02 12:56: initial creation
const (
	ShowLen = 80
)

// Op is the function of one opcode.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
type Op func(m *Machine) error

// Machine runs pickle data: data and pos are the data and the next byte, stack and marks the
// stack and the positions of MARK, memo the values of PUT.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
type Machine struct {
	data  []byte
	pos   int
	stack []any
	marks []int
	memo  map[int]any
	ops   *[256]Op
	done  bool
}

// Get gives the value of the string key k, and false when d has no such key.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func (d *Dict) Get(k string) (any, bool) {
	for i, key := range d.keys {
		if s, ok := key.(string); ok && s == k {
			return d.values[i], true
		}
	}

	return nil, false
}

// Keys gives the keys of d in order.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func (d *Dict) Keys() []any {
	return d.keys
}

// Set sets the value of the key k: a new key goes at the end. A key that SameKey cannot
// compare (a tuple) is always new.
//
// Benchmark: BenchmarkUnpickle.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func (d *Dict) Set(k, v any) {
	for i, key := range d.keys {
		if SameKey(key, k) {
			d.values[i] = v

			return
		}
	}

	d.keys = append(d.keys, k)
	d.values = append(d.values, v)
}

// SameKey tells if a and b are the same key: both nil, or of the same type (string, int64,
// bool, float64, Global) and equal. Other values (a tuple, a list) are never the same key,
// so that the comparison cannot panic.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func SameKey(a, b any) bool {
	switch x := a.(type) {
	case nil:
		return b == nil
	case string, int64, bool, float64, Global:
		return x == b
	}

	return false
}

// Numel gives the number of values of the tensor (Numel of its shape).
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
//   - 2027-01-02 12:56: the function Numel
func (t *Tensor) Numel() int {
	return Numel(t.shape)
}

// Show gives the text of v for an error message: the value of a number, a bool or None, the
// first ShowLen characters of a string, and only the type of another value. A small pickle can
// have a tuple of tuples whose text is larger than the memory.
//
// Revisions:
//   - 2027-01-02 12:56: initial creation
func Show(v any) string {
	switch x := v.(type) {
	case nil, bool, int64, float64:
		return fmt.Sprint(x)
	case string:
		return fmt.Sprintf("%.*q", ShowLen, x)
	case Global:
		return fmt.Sprintf("%.*s", ShowLen, string(x))
	}

	return fmt.Sprintf("a %T", v)
}

// Unpickle gives the value of the pickle data.
//
// Benchmark: BenchmarkUnpickle.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func Unpickle(data []byte) (any, error) {
	m := &Machine{
		data:  data,
		pos:   0,
		stack: nil,
		marks: nil,
		memo:  map[int]any{},
		ops:   OpTable(),
		done:  false,
	}

	for !m.done {
		code, err := m.Byte()
		if err != nil {
			return nil, err
		}

		op := m.ops[code]
		if op == nil {
			return nil, fmt.Errorf(
				"%w: pickle opcode 0x%02x at byte %d is not supported",
				ErrFormat,
				code,
				m.pos-1,
			)
		}

		if err := op(m); err != nil {
			return nil, err
		}
	}

	return m.Pop()
}

// OpTable gives the function of each opcode that Machine runs; nil for the others.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func OpTable() *[256]Op {
	return &[256]Op{
		CodeMark:            OpMark,
		CodeStop:            OpStop,
		CodePop:             OpPop,
		CodePopMark:         OpPopMark,
		CodeDup:             OpDup,
		CodeBinFloat:        OpBinFloat,
		CodeBinInt:          OpBinInt,
		CodeBinInt1:         OpBinInt1,
		CodeBinInt2:         OpBinInt2,
		CodeLong1:           OpLong1,
		CodeNone:            OpConst(nil),
		CodeNewTrue:         OpConst(true),
		CodeNewFalse:        OpConst(false),
		CodeBinPersID:       OpBinPersID,
		CodeReduce:          OpReduce,
		CodeNewObj:          OpReduce,
		CodeBinUnicode:      OpString(BytesF32),
		CodeShortBinUnicode: OpString(1),
		CodeBinUnicode8:     OpString(BytesF64),
		CodeBinBytes:        OpBytes(BytesF32),
		CodeShortBinBytes:   OpBytes(1),
		CodeEmptyList:       OpEmptyList,
		CodeEmptySet:        OpEmptyList,
		CodeList:            OpList,
		CodeFrozenSet:       OpList,
		CodeAppend:          OpAppend,
		CodeAppends:         OpAppends,
		CodeAddItems:        OpAppends,
		CodeEmptyDict:       OpEmptyDict,
		CodeDict:            OpDict,
		CodeSetItem:         OpSetItem,
		CodeSetItems:        OpSetItems,
		CodeEmptyTuple:      OpTupleN(0),
		CodeTuple1:          OpTupleN(1),
		CodeTuple2:          OpTupleN(Pair),
		CodeTuple3:          OpTupleN(Triple),
		CodeTuple:           OpTuple,
		CodeBuild:           OpBuild,
		CodeGlobal:          OpGlobal,
		CodeStackGlobal:     OpStackGlobal,
		CodeBinGet:          OpGet(1),
		CodeLongBinGet:      OpGet(BytesF32),
		CodeBinPut:          OpPut(1),
		CodeLongBinPut:      OpPut(BytesF32),
		CodeMemoize:         OpMemoize,
		CodeProto:           OpProto,
		CodeFrame:           OpFrame,
	}
}

// Byte reads one byte of the data.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func (m *Machine) Byte() (byte, error) {
	b, err := m.Bytes(1)
	if err != nil {
		return 0, err
	}

	return b[0], nil
}

// Bytes reads the next n bytes of the data: a part of the data, not a copy.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func (m *Machine) Bytes(n int) ([]byte, error) {
	if n < 0 || n > len(m.data)-m.pos {
		return nil, fmt.Errorf("%w: pickle data ends at byte %d (%d more bytes needed)",
			ErrFormat, len(m.data), n)
	}

	b := m.data[m.pos : m.pos+n]
	m.pos += n

	return b, nil
}

// Uint reads an unsigned little-endian integer of n bytes (1, 2, 4 or 8).
//
// Benchmark: BenchmarkUnpickle.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func (m *Machine) Uint(n int) (uint64, error) {
	b, err := m.Bytes(n)
	if err != nil {
		return 0, err
	}

	var v uint64
	for i := n - 1; i >= 0; i-- {
		v = v<<Bits8 | uint64(b[i])
	}

	return v, nil
}

// Length reads a length of n bytes, and checks that the data has so many more bytes.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func (m *Machine) Length(n int) (int, error) {
	v, err := m.Uint(n)
	if err != nil {
		return 0, err
	}

	if v > uint64(len(m.data)-m.pos) { //nolint:gosec // pos is at most len(data)
		return 0, fmt.Errorf(
			"%w: pickle length %d at byte %d is past the end",
			ErrFormat,
			v,
			m.pos,
		)
	}

	return int(v), nil //nolint:gosec // at most len(data)
}

// Push puts v on the stack.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func (m *Machine) Push(v any) {
	m.stack = append(m.stack, v)
}

// Pop takes the top value of the stack.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func (m *Machine) Pop() (any, error) {
	if len(m.stack) == 0 || (len(m.marks) > 0 && len(m.stack) <= m.marks[len(m.marks)-1]) {
		return nil, fmt.Errorf("%w: pickle stack is empty at byte %d", ErrFormat, m.pos)
	}

	v := m.stack[len(m.stack)-1]
	m.stack = m.stack[:len(m.stack)-1]

	return v, nil
}

// PopMark takes the values above the last MARK, and the MARK.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func (m *Machine) PopMark() ([]any, error) {
	if len(m.marks) == 0 {
		return nil, fmt.Errorf("%w: pickle has no MARK at byte %d", ErrFormat, m.pos)
	}

	at := m.marks[len(m.marks)-1]
	m.marks = m.marks[:len(m.marks)-1]
	items := append([]any(nil), m.stack[at:]...)
	m.stack = m.stack[:at]

	return items, nil
}

// PopN takes the top n values of the stack, the lowest first.
//
// Benchmark: BenchmarkUnpickle.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func (m *Machine) PopN(n int) ([]any, error) {
	items := make([]any, n)

	for i := n - 1; i >= 0; i-- {
		v, err := m.Pop()
		if err != nil {
			return nil, err
		}

		items[i] = v
	}

	return items, nil
}

// Top gives the top value of the stack without taking it.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func (m *Machine) Top() (any, error) {
	v, err := m.Pop()
	if err == nil {
		m.Push(v)
	}

	return v, err
}

// OpMark is MARK: it remembers the height of the stack.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func OpMark(m *Machine) error {
	m.marks = append(m.marks, len(m.stack))

	return nil
}

// OpStop is STOP: the end of the data.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func OpStop(m *Machine) error {
	m.done = true

	return nil
}

// OpPop is POP.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func OpPop(m *Machine) error {
	_, err := m.Pop()

	return err
}

// OpPopMark is POP_MARK.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func OpPopMark(m *Machine) error {
	_, err := m.PopMark()

	return err
}

// OpDup is DUP.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func OpDup(m *Machine) error {
	v, err := m.Top()
	if err == nil {
		m.Push(v)
	}

	return err
}

// OpBinFloat is BINFLOAT: a big-endian float64.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func OpBinFloat(m *Machine) error {
	b, err := m.Bytes(BytesF64)
	if err == nil {
		m.Push(math.Float64frombits(binary.BigEndian.Uint64(b)))
	}

	return err
}

// OpBinInt is BININT: a signed 4-byte integer.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func OpBinInt(m *Machine) error {
	v, err := m.Uint(BytesF32)
	if err == nil {
		m.Push(int64(int32(uint32(v)))) //nolint:gosec // the bits of an int32
	}

	return err
}

// OpBinInt1 is BININT1: an unsigned byte.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func OpBinInt1(m *Machine) error {
	v, err := m.Uint(1)
	if err == nil {
		m.Push(int64(v)) //nolint:gosec // one byte
	}

	return err
}

// OpBinInt2 is BININT2: an unsigned 2-byte integer.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func OpBinInt2(m *Machine) error {
	v, err := m.Uint(BytesF16)
	if err == nil {
		m.Push(int64(v)) //nolint:gosec // two bytes
	}

	return err
}

// OpLong1 is LONG1: a signed little-endian integer of at most MaxLong bytes (larger ones
// are not supported).
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func OpLong1(m *Machine) error {
	n, err := m.Length(1)
	if err != nil {
		return err
	}

	if n > MaxLong {
		return fmt.Errorf("%w: pickle integer of %d bytes", ErrFormat, n)
	}

	v, err := m.Uint(n)
	if err != nil {
		return err
	}

	if n > 0 && n < MaxLong && v>>(Bits8*n-1) != 0 {
		v |= math.MaxUint64 << (Bits8 * n) // the sign
	}

	m.Push(int64(v)) //nolint:gosec // the bits of an int64

	return nil
}

// OpConst gives the function of NONE, NEWTRUE or NEWFALSE: it pushes v.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func OpConst(v any) Op {
	return func(m *Machine) error {
		m.Push(v)

		return nil
	}
}

// OpString gives the function of BINUNICODE, SHORT_BINUNICODE or BINUNICODE8: a string with
// a length of n bytes.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func OpString(n int) Op {
	return func(m *Machine) error {
		size, err := m.Length(n)
		if err != nil {
			return err
		}

		b, err := m.Bytes(size)
		if err == nil {
			m.Push(string(b))
		}

		return err
	}
}

// OpBytes gives the function of BINBYTES or SHORT_BINBYTES: bytes with a length of n bytes.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func OpBytes(n int) Op {
	return func(m *Machine) error {
		size, err := m.Length(n)
		if err != nil {
			return err
		}

		b, err := m.Bytes(size)
		if err == nil {
			m.Push(append([]byte(nil), b...))
		}

		return err
	}
}

// OpEmptyList is EMPTY_LIST (and EMPTY_SET).
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func OpEmptyList(m *Machine) error {
	m.Push(&List{items: nil})

	return nil
}

// OpList is LIST (and FROZENSET): the values above the MARK.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func OpList(m *Machine) error {
	items, err := m.PopMark()
	if err == nil {
		m.Push(&List{items: items})
	}

	return err
}

// OpAppend is APPEND.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func OpAppend(m *Machine) error {
	v, err := m.Pop()
	if err != nil {
		return err
	}

	return AppendTo(m, []any{v})
}

// OpAppends is APPENDS (and ADDITEMS): the values above the MARK.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func OpAppends(m *Machine) error {
	items, err := m.PopMark()
	if err != nil {
		return err
	}

	return AppendTo(m, items)
}

// AppendTo adds items to the list on the top of the stack.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func AppendTo(m *Machine, items []any) error {
	top, err := m.Top()
	if err != nil {
		return err
	}

	l, ok := top.(*List)
	if !ok {
		return fmt.Errorf("%w: pickle APPEND to a %T", ErrFormat, top)
	}

	l.items = append(l.items, items...)

	return nil
}

// OpEmptyDict is EMPTY_DICT.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func OpEmptyDict(m *Machine) error {
	m.Push(&Dict{keys: nil, values: nil})

	return nil
}

// OpDict is DICT: the keys and values above the MARK.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func OpDict(m *Machine) error {
	items, err := m.PopMark()
	if err != nil {
		return err
	}

	d := &Dict{keys: nil, values: nil}
	m.Push(d)

	return SetItems(d, items)
}

// OpSetItem is SETITEM.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func OpSetItem(m *Machine) error {
	items, err := m.PopN(Pair)
	if err != nil {
		return err
	}

	return SetItemsTop(m, items)
}

// OpSetItems is SETITEMS: the keys and values above the MARK.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func OpSetItems(m *Machine) error {
	items, err := m.PopMark()
	if err != nil {
		return err
	}

	return SetItemsTop(m, items)
}

// SetItemsTop sets the keys and values of items in the dict on the top of the stack.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func SetItemsTop(m *Machine, items []any) error {
	top, err := m.Top()
	if err != nil {
		return err
	}

	d, ok := top.(*Dict)
	if !ok {
		return fmt.Errorf("%w: pickle SETITEM to a %T", ErrFormat, top)
	}

	return SetItems(d, items)
}

// SetItems sets the keys and values of items (key, value, key, value, ...) in d.
//
// Benchmark: BenchmarkUnpickle.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func SetItems(d *Dict, items []any) error {
	if len(items)%2 != 0 {
		return fmt.Errorf("%w: pickle dict with %d items", ErrFormat, len(items))
	}

	for i := 0; i < len(items); i += 2 {
		d.Set(items[i], items[i+1])
	}

	return nil
}

// OpTupleN gives the function of EMPTY_TUPLE, TUPLE1, TUPLE2 or TUPLE3: the top n values.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func OpTupleN(n int) Op {
	return func(m *Machine) error {
		items, err := m.PopN(n)
		if err == nil {
			m.Push(Tuple(items))
		}

		return err
	}
}

// OpTuple is TUPLE: the values above the MARK.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func OpTuple(m *Machine) error {
	items, err := m.PopMark()
	if err == nil {
		m.Push(Tuple(items))
	}

	return err
}

// OpBuild is BUILD: the state goes to an Object; for another value (the _metadata of an
// OrderedDict) it is not used.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func OpBuild(m *Machine) error {
	state, err := m.Pop()
	if err != nil {
		return err
	}

	top, err := m.Top()
	if o, ok := top.(*Object); ok {
		o.state = state
	}

	return err
}

// OpGlobal is GLOBAL: the module and the name, each on a line.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func OpGlobal(m *Machine) error {
	module, err := m.Line()
	if err != nil {
		return err
	}

	name, err := m.Line()
	if err == nil {
		m.Push(Global(module + "." + name))
	}

	return err
}

// Line reads the text up to the next "\n", without the "\n".
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func (m *Machine) Line() (string, error) {
	n := bytes.IndexByte(m.data[m.pos:], '\n')
	if n < 0 {
		return "", fmt.Errorf("%w: pickle line at byte %d has no end", ErrFormat, m.pos)
	}

	b, _ := m.Bytes(n + 1) // n+1 bytes are there

	return string(b[:n]), nil
}

// OpStackGlobal is STACK_GLOBAL: the module and the name from the stack.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func OpStackGlobal(m *Machine) error {
	items, err := m.PopN(Pair)
	if err != nil {
		return err
	}

	module, ok1 := items[0].(string)
	name, ok2 := items[1].(string)

	if !ok1 || !ok2 {
		return fmt.Errorf(
			"%w: pickle STACK_GLOBAL of %T and %T",
			ErrFormat,
			items[0],
			items[1],
		)
	}

	m.Push(Global(module + "." + name))

	return nil
}

// OpGet gives the function of BINGET or LONG_BINGET: a memo index of n bytes.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func OpGet(n int) Op {
	return func(m *Machine) error {
		i, err := m.Uint(n)
		if err != nil {
			return err
		}

		v, ok := m.memo[int(i)] //nolint:gosec // at most 32 bits
		if !ok {
			return fmt.Errorf("%w: pickle memo %d is not set", ErrFormat, i)
		}

		m.Push(v)

		return nil
	}
}

// OpPut gives the function of BINPUT or LONG_BINPUT: a memo index of n bytes.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func OpPut(n int) Op {
	return func(m *Machine) error {
		i, err := m.Uint(n)
		if err != nil {
			return err
		}

		v, err := m.Top()
		if err == nil {
			m.memo[int(i)] = v //nolint:gosec // at most 32 bits
		}

		return err
	}
}

// OpMemoize is MEMOIZE: the top value goes to the next memo index.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func OpMemoize(m *Machine) error {
	v, err := m.Top()
	if err == nil {
		m.memo[len(m.memo)] = v
	}

	return err
}

// OpProto is PROTO: the protocol must be MaxProto or less.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func OpProto(m *Machine) error {
	v, err := m.Uint(1)
	if err == nil && v > MaxProto {
		err = fmt.Errorf("%w: pickle protocol %d", ErrFormat, v)
	}

	return err
}

// OpFrame is FRAME: the length of a frame, which Machine does not need.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func OpFrame(m *Machine) error {
	_, err := m.Bytes(BytesF64)

	return err
}

// OpBinPersID is BINPERSID: the persistent id of a storage, ("storage", storage type, key,
// location, number of values).
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func OpBinPersID(m *Machine) error {
	v, err := m.Pop()
	if err != nil {
		return err
	}

	s, err := StorageOf(v)
	if err == nil {
		m.Push(s)
	}

	return err
}

// StorageOf gives the storage of a persistent id.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func StorageOf(v any) (*Storage, error) {
	id, ok := v.(Tuple)
	if !ok || len(id) != StorageID || id[0] != PersistentStorage {
		return nil, fmt.Errorf("%w: pickle persistent id is %s", ErrFormat, Show(v))
	}

	var (
		kind, ok1  = id[1].(Global)
		key, ok2   = id[2].(string)
		numel, ok3 = id[4].(int64)
	)

	if !ok1 || !ok2 || !ok3 || numel < 0 {
		return nil, fmt.Errorf("%w: pickle storage of %s, %s and %s", ErrFormat,
			Show(id[1]), Show(id[2]), Show(id[4]))
	}

	return &Storage{key: key, dtype: StorageType(kind), numel: int(numel)}, nil
}

// StorageType gives the data type of a storage type, for example torch.FloatStorage; "" for
// a type that is not a float type.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func StorageType(g Global) DType {
	switch g {
	case "torch.FloatStorage":
		return DTypeF32
	case "torch.HalfStorage":
		return DTypeF16
	case "torch.BFloat16Storage":
		return DTypeBF16
	case "torch.DoubleStorage":
		return DTypeF64
	}

	return ""
}

// OpReduce is REDUCE (and NEWOBJ): the call of a global with a tuple of arguments.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func OpReduce(m *Machine) error {
	items, err := m.PopN(Pair)
	if err != nil {
		return err
	}

	var (
		fn, ok1   = items[0].(Global)
		args, ok2 = items[1].(Tuple)
	)

	if !ok1 || !ok2 {
		return fmt.Errorf("%w: pickle call of %T with %T", ErrFormat, items[0], items[1])
	}

	v, err := Call(fn, args)
	if err == nil {
		m.Push(v)
	}

	return err
}

// Call gives the value of a call of the global fn: an OrderedDict, a Tensor (of
// _rebuild_tensor_v2 or _rebuild_parameter), or an Object for another global.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func Call(fn Global, args Tuple) (any, error) {
	switch fn {
	case GlobalOrderedDict:
		return &Dict{keys: nil, values: nil}, nil
	case GlobalTensor:
		return TensorOf(args)
	case GlobalParameter:
		if len(args) == ParameterArgs {
			if t, ok := args[0].(*Tensor); ok {
				return t, nil
			}
		}

		return nil, fmt.Errorf("%w: pickle parameter with %d arguments", ErrFormat,
			len(args))
	}

	return &Object{fn: fn, args: args, state: nil}, nil
}

// TensorOf gives the tensor of the arguments of _rebuild_tensor_v2: storage, offset, shape,
// strides, requires_grad, backward hooks (and the metadata).
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func TensorOf(args Tuple) (*Tensor, error) {
	if len(args) < TensorArgs {
		return nil, fmt.Errorf("%w: pickle tensor with %d arguments", ErrFormat, len(args))
	}

	var (
		storage, ok1 = args[0].(*Storage)
		offset, ok2  = args[1].(int64)
		shape, err1  = Ints(args[2])
		stride, err2 = Ints(args[3])
	)

	if !ok1 || !ok2 || err1 != nil || err2 != nil || len(shape) != len(stride) || offset < 0 {
		return nil, fmt.Errorf("%w: pickle tensor of %s, offset %s, %d sizes, %d strides",
			ErrFormat, Show(args[0]), Show(args[1]), len(shape), len(stride))
	}

	return &Tensor{storage: storage, offset: int(offset), shape: shape, stride: stride}, nil
}

// Ints gives the integers of a tuple (a shape or the strides); each must be 0 or more.
//
// Benchmark: BenchmarkUnpickle.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func Ints(v any) ([]int, error) {
	t, ok := v.(Tuple)
	if !ok {
		return nil, fmt.Errorf("%w: %T is not a tuple", ErrFormat, v)
	}

	out := make([]int, len(t))

	for i, x := range t {
		n, ok := x.(int64)
		if !ok || n < 0 {
			return nil, fmt.Errorf("%w: %s is not a size", ErrFormat, Show(x))
		}

		out[i] = int(n)
	}

	return out, nil
}
