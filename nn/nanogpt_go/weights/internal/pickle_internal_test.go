package internal

import (
	"errors"
	"os"
	"reflect"
	"testing"
)

// The pickles of the tests, from pickle.dumps of Python 3:
//
//   - PickleDict: {"a": 1, "b": [2, -1, 1.0, False, True, None], "c": (1, 2, 3), "d": ("x",),
//     "e": (), "f": (1, 2), "g": 70000, "h": 2**40, "i": -(2**40), "j": b"xy"}, protocol 2
//     (the bytes are a call of _codecs.encode).
//   - PickleOrdered: OrderedDict([("x", 1), ("y", "z")]), protocol 4.
//   - PickleMemo: [("k", "k"), ("k", "k")], protocol 2 (BINGET of the string and the tuple).
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
const (
	PickleDict = "\x80\x02\x7d\x71\x00\x28\x58\x01\x00\x00\x00\x61\x71\x01\x4b\x01\x58\x01" +
		"\x00\x00\x00\x62\x71\x02\x5d\x71\x03\x28\x4b\x02\x4a\xff\xff\xff\xff\x47" +
		"\x3f\xf0\x00\x00\x00\x00\x00\x00\x89\x88\x4e\x65\x58\x01\x00\x00\x00\x63" +
		"\x71\x04\x4b\x01\x4b\x02\x4b\x03\x87\x71\x05\x58\x01\x00\x00\x00\x64\x71" +
		"\x06\x58\x01\x00\x00\x00\x78\x71\x07\x85\x71\x08\x58\x01\x00\x00\x00\x65" +
		"\x71\x09\x29\x58\x01\x00\x00\x00\x66\x71\x0a\x4b\x01\x4b\x02\x86\x71\x0b" +
		"\x58\x01\x00\x00\x00\x67\x71\x0c\x4a\x70\x11\x01\x00\x58\x01\x00\x00\x00" +
		"\x68\x71\x0d\x8a\x06\x00\x00\x00\x00\x00\x01\x58\x01\x00\x00\x00\x69\x71" +
		"\x0e\x8a\x06\x00\x00\x00\x00\x00\xff\x58\x01\x00\x00\x00\x6a\x71\x0f\x63" +
		"\x5f\x63\x6f\x64\x65\x63\x73\x0a\x65\x6e\x63\x6f\x64\x65\x0a\x71\x10\x58" +
		"\x02\x00\x00\x00\x78\x79\x71\x11\x58\x06\x00\x00\x00\x6c\x61\x74\x69\x6e" +
		"\x31\x71\x12\x86\x71\x13\x52\x71\x14\x75\x2e"
	PickleOrdered = "\x80\x04\x95\x32\x00\x00\x00\x00\x00\x00\x00\x8c\x0b\x63\x6f\x6c\x6c" +
		"\x65\x63\x74\x69\x6f\x6e\x73\x94\x8c\x0b\x4f\x72\x64\x65\x72\x65\x64\x44" +
		"\x69\x63\x74\x94\x93\x94\x29\x52\x94\x28\x8c\x01\x78\x94\x4b\x01\x8c\x01" +
		"\x79\x94\x8c\x01\x7a\x94\x75\x2e"
	PickleMemo = "\x80\x02\x5d\x71\x00\x28\x58\x01\x00\x00\x00\x6b\x71\x01\x68\x01\x86\x71" +
		"\x02\x68\x02\x65\x2e"
)

// TestUnpickle checks the values of the dict pickle of Python, with each value type.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
//   - 2026-12-30 14:57: the OrderedDict and the memo in TestUnpickleOrdered
func TestUnpickle(t *testing.T) {
	t.Parallel()

	v, err := Unpickle([]byte(PickleDict))
	if err != nil {
		t.Fatal(err)
	}

	d, _ := v.(*Dict)
	want := map[string]any{
		"a": int64(1),
		"b": &List{items: []any{int64(2), int64(-1), 1.0, false, true, nil}},
		"c": Tuple{int64(1), int64(2), int64(3)},
		"d": Tuple{"x"},
		"e": Tuple{},
		"f": Tuple{int64(1), int64(2)},
		"g": int64(70000),
		"h": int64(1 << 40),
		"i": int64(-(1 << 40)),
		"j": &Object{fn: "_codecs.encode", args: Tuple{"xy", "latin1"}, state: nil},
	}

	for k, w := range want {
		if got, ok := d.Get(k); !ok || !reflect.DeepEqual(got, w) {
			t.Errorf("%s: %#v, want %#v", k, got, w)
		}
	}
}

// TestUnpickleOrdered checks an OrderedDict of protocol 4, and the memo.
//
// Revisions:
//   - 2026-12-30 14:57: initial creation
func TestUnpickleOrdered(t *testing.T) {
	t.Parallel()

	v, err := Unpickle([]byte(PickleOrdered))
	if od, ok := v.(*Dict); err != nil || !ok || len(od.Keys()) != 2 {
		t.Fatalf("OrderedDict: %#v, %v", v, err)
	} else if y, _ := od.Get("y"); y != "z" {
		t.Errorf("OrderedDict y: %v", y)
	}

	v, err = Unpickle([]byte(PickleMemo))
	wantMemo := &List{items: []any{Tuple{"k", "k"}, Tuple{"k", "k"}}}

	if err != nil || !reflect.DeepEqual(v, wantMemo) {
		t.Errorf("memo: %#v, %v", v, err)
	}
}

// TestUnpickleErrors checks ErrFormat for an opcode that Machine does not run, data without
// STOP, an empty stack, a memo index that is not set, APPEND to a dict, a protocol above 5,
// and a tensor of a wrong persistent id.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func TestUnpickleErrors(t *testing.T) {
	t.Parallel()

	for name, data := range map[string]string{
		"opcode":     "\x80\x02I1\n.",
		"no stop":    "\x80\x02K\x01",
		"empty":      "\x80\x02.",
		"pop":        "\x80\x020.",
		"memo":       "\x80\x02h\x05.",
		"append":     "\x80\x02}K\x01a.",
		"protocol":   "\x80\x09N.",
		"length":     "\x80\x02X\xff\x00\x00\x00ab.",
		"persistent": "\x80\x02X\x01\x00\x00\x00xQ.",
		"mark":       "\x80\x02e.",
		"long":       "\x80\x02\x8a\x09\x00\x00\x00\x00\x00\x00\x00\x00\x00.",
	} {
		if _, err := Unpickle([]byte(data)); !errors.Is(err, ErrFormat) {
			t.Errorf("%s: %v, want ErrFormat", name, err)
		}
	}
}

// TestSameKey checks that a dict with tuple keys does not panic and keeps each such key.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func TestSameKey(t *testing.T) {
	t.Parallel()

	d := &Dict{keys: nil, values: nil}
	d.Set(Tuple{int64(1)}, "a")
	d.Set(Tuple{int64(1)}, "b")
	d.Set("k", int64(1))
	d.Set("k", int64(2))

	if len(d.Keys()) != 3 {
		t.Errorf("%d keys, want 3", len(d.Keys()))
	}

	if v, _ := d.Get("k"); v != int64(2) {
		t.Errorf("k: %v, want 2", v)
	}
}

// BenchmarkUnpickle measures Unpickle of the data.pkl of the test checkpoint with biases.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func BenchmarkUnpickle(b *testing.B) {
	c, err := OpenCheckpoint(CkptPath("bias"))
	if err != nil {
		b.Fatal(err)
	}

	data, err := c.ReadFile(FilePickle)
	_ = c.Close()

	if err != nil {
		b.Fatal(err)
	}

	b.SetBytes(int64(len(data)))

	for b.Loop() {
		if _, err := Unpickle(data); err != nil {
			b.Fatal(err)
		}
	}
}

// CkptPath gives the path of the test checkpoint name (bias, nobias or half); CkptRef the
// model file of export.py for it.
//
// No benchmark: a path.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func CkptPath(name string) string {
	return "testdata/ckpt_" + name + ".pt"
}

// CkptRef gives the model file of tools/export.py for the test checkpoint name.
//
// No benchmark: a file read.
//
// Revisions:
//   - 2026-12-30 14:46: initial creation
func CkptRef(tb testing.TB, name string) []byte {
	tb.Helper()

	data, err := os.ReadFile("testdata/ckpt_" + name + ".bin")
	if err != nil {
		tb.Fatal(err)
	}

	return data
}
