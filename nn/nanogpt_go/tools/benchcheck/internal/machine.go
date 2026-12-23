package internal

import (
	"bufio"
	"bytes"
	"os"
	"regexp"
	"runtime"
	"strconv"
	"strings"
)

// CPUInfo is the file with the CPU model of an x86 machine (the line "model name"),
// DeviceModel the file with the model of a board without it (the Jetson).
//
// Revisions:
//   - 2026-12-20 19:00: initial creation
const (
	CPUInfo     = "/proc/cpuinfo"
	DeviceModel = "/proc/device-tree/model"
	MemInfo     = "/proc/meminfo"
)

// SmallMemory is the memory in KiB below which -short is the default: GPT-2 124M needs
// about 5.3 GB for the benchmarks of the model.
//
// Revisions:
//   - 2026-12-20 19:00: initial creation
const (
	SmallMemory = 12 << 20
)

// NoiseWord matches the words of a CPU or board model that do not tell the machines apart:
// vendors, "Gen", ordinals, "Engineering Reference Developer Kit".
//
// Revisions:
//   - 2026-12-20 19:00: initial creation
var (
	NoiseWord = regexp.MustCompile(
		`^(\d+(st|nd|rd|th)|gen|intel|amd|nvidia|arm|core|cpu|processor|engineering|` +
			`reference|developer|kit|with)$`,
	)
)

// MachineName gives the name of the machine for its baseline: the operating system, the
// architecture and the CPU or board model, for example "linux-amd64-i7-12800h" or
// "linux-arm64-jetson-orin-nano-super". It gives only the first two when it cannot read
// the model.
//
// Example:
//
//	dir := filepath.Join("baseline", internal.MachineName())
//
// Revisions:
//   - 2026-12-20 19:00: initial creation
func MachineName() string {
	name := runtime.GOOS + "-" + runtime.GOARCH

	if model := Slug(CPUModel()); model != "" {
		name += "-" + model
	}

	return name
}

// CPUModel gives the "model name" line of /proc/cpuinfo, or else the model of the device
// tree, or else "".
//
// Revisions:
//   - 2026-12-20 19:00: initial creation
func CPUModel() string {
	if data, err := os.ReadFile(CPUInfo); err == nil {
		sc := bufio.NewScanner(bytes.NewReader(data))

		for sc.Scan() {
			key, value, ok := strings.Cut(sc.Text(), ":")
			if ok && strings.TrimSpace(key) == "model name" {
				return strings.TrimSpace(value)
			}
		}
	}

	if data, err := os.ReadFile(DeviceModel); err == nil {
		return string(bytes.TrimRight(data, "\x00\n"))
	}

	return ""
}

// Slug gives model in lower case without the noise words, with "-" between the words and
// in place of each character that is not a letter or a digit.
//
// Revisions:
//   - 2026-12-20 19:00: initial creation
func Slug(model string) string {
	var words []string

	for word := range strings.FieldsSeq(strings.ToLower(model)) {
		word = strings.NewReplacer("(r)", "", "(tm)", "").Replace(word)
		if word == "" || NoiseWord.MatchString(word) {
			continue
		}

		words = append(words, strings.Map(SlugRune, word))
	}

	return strings.Join(words, "-")
}

// SlugRune gives r for a letter or a digit of ASCII and '-' for each other character.
//
// Revisions:
//   - 2026-12-20 19:00: initial creation
func SlugRune(r rune) rune {
	if r >= 'a' && r <= 'z' || r >= '0' && r <= '9' {
		return r
	}

	return '-'
}

// IsSmall tells whether the machine has less than SmallMemory: then -short is the default.
// It is false when it cannot read the memory (not Linux).
//
// Revisions:
//   - 2026-12-20 19:00: initial creation
func IsSmall() bool {
	kib := TotalMemory()

	return kib > 0 && kib < SmallMemory
}

// TotalMemory gives the line MemTotal of /proc/meminfo in KiB, or 0.
//
// Revisions:
//   - 2026-12-20 19:00: initial creation
func TotalMemory() int {
	data, err := os.ReadFile(MemInfo)
	if err != nil {
		return 0
	}

	sc := bufio.NewScanner(bytes.NewReader(data))

	for sc.Scan() {
		fields := strings.Fields(sc.Text())
		if len(fields) >= 2 && fields[0] == "MemTotal:" {
			kib, err := strconv.Atoi(fields[1])
			if err != nil {
				return 0
			}

			return kib
		}
	}

	return 0
}
