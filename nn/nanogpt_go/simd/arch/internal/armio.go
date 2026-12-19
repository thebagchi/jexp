package internal

import (
	"encoding/binary"
	"math"
	"reflect"
)

// The bytes of the integer kinds that ArmAppend and ArmFill write and read.
const (
	ArmByte  = 1
	ArmHalf  = 2
	ArmWord  = 4
	ArmDword = 8
)

// ArmAppend appends the bytes of a value, little-endian: a vector, a scalar, an array of
// vectors or a slice. A float keeps its bits: encoding/binary would read it through
// float64, which makes a signaling NaN quiet.
func ArmAppend(b []byte, v reflect.Value) []byte {
	switch k := v.Kind(); {
	case k == reflect.Array || k == reflect.Slice:
		for i := range v.Len() {
			b = ArmAppend(b, v.Index(i))
		}
	case k == reflect.Float32:
		f, _ := reflect.TypeAssert[float32](v)
		b = binary.LittleEndian.AppendUint32(b, math.Float32bits(f))
	case k == reflect.Float64:
		f, _ := reflect.TypeAssert[float64](v)
		b = binary.LittleEndian.AppendUint64(b, math.Float64bits(f))
	case ArmIsInteger(k):
		u := v.Convert(reflect.TypeFor[uint64]()).Uint()
		b = ArmAppendUint(b, u, int(v.Type().Size()))
	}

	return b
}

// ArmIsInteger tells whether the kind is an integer of 8, 16, 32 or 64 bits, signed or
// unsigned.
func ArmIsInteger(k reflect.Kind) bool {
	return k >= reflect.Int8 && k <= reflect.Int64 || k >= reflect.Uint8 && k <= reflect.Uint64
}

// ArmAppendUint appends the low size bytes of x, little-endian.
func ArmAppendUint(b []byte, x uint64, size int) []byte {
	for i := range size {
		b = append(b, byte(x>>(ByteBits*i)&math.MaxUint8))
	}

	return b
}

// ArmFill sets a value from the bytes, little-endian, and gives the bytes after it. The
// value must be settable: the element of a pointer, or a slice.
func ArmFill(b []byte, v reflect.Value) []byte {
	switch k := v.Kind(); {
	case k == reflect.Array || k == reflect.Slice:
		for i := range v.Len() {
			b = ArmFill(b, v.Index(i))
		}
	case k == reflect.Float32:
		u := uint32(ArmUint(b, ArmWord) & math.MaxUint32)
		v.Set(reflect.ValueOf(math.Float32frombits(u)))

		b = b[ArmWord:]
	case k == reflect.Float64:
		v.Set(reflect.ValueOf(math.Float64frombits(ArmUint(b, ArmDword))))
		b = b[ArmDword:]
	case ArmIsInteger(k):
		// Convert keeps the low bits; a signed integer reads them in two's complement.
		size := int(v.Type().Size())
		v.Set(reflect.ValueOf(ArmUint(b, size)).Convert(v.Type()))
		b = b[size:]
	}

	return b
}

// ArmUint gives the integer of the first size bytes, little-endian.
func ArmUint(b []byte, size int) uint64 {
	var x uint64

	for i := range size {
		x |= uint64(b[i]) << (ByteBits * i)
	}

	return x
}

// ArmBytes gives the bits of a Go value as it lies in memory, little-endian: a vector, a
// scalar, or an array of vectors.
func ArmBytes(x any) V {
	return FromBytes(ArmAppend(nil, reflect.ValueOf(x)), KU)
}

// ArmInto writes the low bits of v into the Go value that out points to.
func ArmInto(v V, out any) {
	var (
		e = reflect.ValueOf(out).Elem()
		b = make([]byte, len(ArmAppend(nil, e)))
	)
	ToBytes(Fit(v, len(b)*ByteBits), b, KU)
	ArmFill(b, e)
}

// ArmDup gives a register of 128 bits with each element of esize bits set to element lane
// of x: the vector that an operation of whole vectors reads for a by-element form.
func ArmDup(x V, lane, esize int) V {
	return Replicate(Elem(Fit(x, ArmVBits), lane, esize), ArmVBits/esize)
}

// ArmMap puts the bytes of a slice into memory at the address.
func (s *ArmState) ArmMap(at uint64, x any) {
	s.MapBytes(at, ArmAppend(nil, reflect.ValueOf(x)))
}

// ArmUnmap reads the bytes of memory at the address back into a slice.
func (s *ArmState) ArmUnmap(at uint64, x any) {
	var (
		v = reflect.ValueOf(x)
		b = make([]byte, len(ArmAppend(nil, v)))
	)
	s.ReadBytes(at, b)
	ArmFill(b, v)
}
