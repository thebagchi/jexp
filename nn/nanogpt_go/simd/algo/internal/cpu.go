package internal

// The auxiliary vector of a Linux process is a list of pairs of words (AuxPair): a key and
// its value. AuxHwcap is the key of the feature bits of the CPU; HwcapAsimdDP is the bit
// of the dot product instructions on arm64.
//
// Revisions:
//   - 2026-12-22 13:32: initial creation
const (
	AuxPair      = 2
	AuxHwcap     = 16
	HwcapAsimdDP = 1 << 20
)

// AuxHasBit tells if the auxiliary vector aux has the bit in the value of key.
//
// No benchmark: it reads a few words when the kernel sets are made.
//
// Revisions:
//   - 2026-12-22 13:32: initial creation
func AuxHasBit(aux []uintptr, key, bit uintptr) bool {
	for i := 0; i+1 < len(aux); i += AuxPair {
		if aux[i] == key {
			return aux[i+1]&bit != 0
		}
	}

	return false
}
