package core

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
)

// The zig release that the generator uses as its reference assembler, where it comes
// from, and the directory of the user cache that keeps it.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	ZigVersion = "0.17.1"
	ZigURL     = "https://ziglang.org/download/"
	ZigCache   = "simdgen"
	ZigUnpack  = "unpack-"
	ZigPart    = ".part"
)

// The SHA-256 of the zig archive of each host, from the index of the zig downloads.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	ZigSumLinuxAMD64  = "3581863e3cbcfd0fce0efc682ce7e9e93da96668a977791d356a26d2a7e9b17a"
	ZigSumLinuxARM64  = "a1546d5646eb184437918d6635ca6b762a0e889eac09cef720ee7a1ed3fe7795"
	ZigSumDarwinAMD64 = "9af07b20319fbd0c92ee46ad23e81d6a782b1aaea2cfb8dcbff35f1d2c7ddbb7"
	ZigSumDarwinARM64 = "75f1bc7a1e9852f17ec9a0c1895f767c4ec56d46bc8a834920eece1d0359dd8d"
)

// ZigSums gives the SHA-256 of the zig archive of each host. The name of the host is
// the one in the name of the archive: zig-<host>-<version>.tar.xz.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ZigSums() map[string]string {
	return map[string]string{
		"x86_64-linux":  ZigSumLinuxAMD64,
		"aarch64-linux": ZigSumLinuxARM64,
		"x86_64-macos":  ZigSumDarwinAMD64,
		"aarch64-macos": ZigSumDarwinARM64,
	}
}

// ZigHost gives the name of this host in the names of the zig archives, such as
// x86_64-linux.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func ZigHost() string {
	var (
		arch = map[string]string{
			"amd64": "x86_64",
			"arm64": "aarch64",
		}
		system = map[string]string{
			"linux":  "linux",
			"darwin": "macos",
		}
	)

	return arch[runtime.GOARCH] + "-" + system[runtime.GOOS]
}

// FindZig gives the zig command: the zig of the PATH when it is the release of the
// generator, else that release in the user cache, which it downloads the first time.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FindZig(ctx context.Context, log io.Writer) (string, error) {
	if path, err := exec.LookPath("zig"); err == nil {
		out, err := RunOutput(ctx, path, "version")
		if err == nil && strings.TrimSpace(out) == ZigVersion {
			return path, nil
		}
	}

	cache, err := os.UserCacheDir()
	if err != nil {
		return "", fmt.Errorf("zig: %w", err)
	}

	var (
		name = "zig-" + ZigHost() + "-" + ZigVersion
		dir  = filepath.Join(cache, ZigCache)
		zig  = filepath.Join(dir, name, "zig")
	)

	if _, err := os.Stat(zig); err == nil {
		return zig, nil
	}

	if err := FetchZig(ctx, log, dir, name); err != nil {
		return "", err
	}

	return zig, nil
}

// FetchZig downloads the zig archive of this host and unpacks it into dir/name.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func FetchZig(ctx context.Context, log io.Writer, dir, name string) error {
	sum, ok := ZigSums()[ZigHost()]
	if !ok {
		return fmt.Errorf(
			"%w: no zig %s for %s, give -zig", ErrMissing, ZigVersion, ZigHost(),
		)
	}

	if err := NeedTools("tar", "xz"); err != nil {
		return err
	}

	if err := MakeDir(dir); err != nil {
		return err
	}

	var (
		url     = ZigURL + ZigVersion + "/" + name + ".tar.xz"
		archive = filepath.Join(dir, name+".tar.xz")
	)

	_, _ = fmt.Fprintf(log, "zig: download %s into %s\n", url, dir)

	if err := Download(ctx, url, archive, sum); err != nil {
		return err
	}

	return Unpack(ctx, archive, dir, name)
}

// Download writes the file at url into path when its SHA-256 is sum ("" does not check
// the SHA-256). It writes into a part file first, so that path never holds a file that
// is incomplete or wrong.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Download(ctx context.Context, url, path, sum string) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return fmt.Errorf("download: %w", err)
	}

	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return fmt.Errorf("download: %w", err)
	}

	defer func() {
		_ = resp.Body.Close()
	}()

	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("%w: download %s: %s", ErrTool, url, resp.Status)
	}

	part := path + ZigPart

	f, err := os.Create(part)
	if err != nil {
		return fmt.Errorf("download: %w", err)
	}

	hash := sha256.New()

	_, err = io.Copy(io.MultiWriter(f, hash), resp.Body)
	if cerr := f.Close(); err == nil {
		err = cerr
	}

	if err != nil {
		_ = os.Remove(part)

		return fmt.Errorf("download: %w", err)
	}

	if got := hex.EncodeToString(hash.Sum(nil)); sum != "" && got != sum {
		_ = os.Remove(part)

		return fmt.Errorf("%w: %s has SHA-256 %s, not %s", ErrChecksum, url, got, sum)
	}

	if err := os.Rename(part, path); err != nil {
		return fmt.Errorf("download: %w", err)
	}

	return nil
}

// Unpack unpacks the archive, whose top directory is name, into dir, and removes the
// archive. It unpacks into a new directory first, so that dir/name is complete or absent.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func Unpack(ctx context.Context, archive, dir, name string) error {
	tmp, err := os.MkdirTemp(dir, ZigUnpack)
	if err != nil {
		return fmt.Errorf("unpack: %w", err)
	}

	defer func() {
		_ = os.RemoveAll(tmp)
	}()

	if _, err := RunTool(ctx, "tar", "-xJf", archive, "-C", tmp); err != nil {
		return err
	}

	if err := os.Rename(filepath.Join(tmp, name), filepath.Join(dir, name)); err != nil {
		return fmt.Errorf("unpack: %w", err)
	}

	_ = os.Remove(archive)

	return nil
}

// ToolPackages gives the Debian package of each tool that the generator runs.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ToolPackages() map[string]string {
	return map[string]string{
		CompilerGCC:   "gcc-13",
		CompilerClang: "clang-14",
		"objdump":     "binutils",
		"tar":         "tar",
		"xz":          "xz-utils",
	}
}

// RunTools gives the tools that a run with the options needs, other than go and zig.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func RunTools(o Options) []string {
	var (
		intel = o.ISA() == ISAIntel || o.ISA() == ISAAll
		tools []string
	)

	if intel && !o.GoOnly() {
		tools = append(tools, CompilerGCC, CompilerClang, "objdump")
	}

	if intel && o.HwTest() {
		tools = append(tools, HwCC)
	}

	slices.Sort(tools)

	return slices.Compact(tools)
}

// NeedTools gives an error when a tool is not on the PATH. The error names the
// packages to install, since the generator does not install them: that needs sudo.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func NeedTools(tools ...string) error {
	var missing, pkgs []string

	for _, t := range tools {
		if _, err := exec.LookPath(t); err != nil {
			missing = append(missing, t)
			pkgs = append(pkgs, ToolPackages()[t])
		}
	}

	if len(missing) == 0 {
		return nil
	}

	return fmt.Errorf(
		"%w: %s; install with: sudo apt install %s",
		ErrMissing, strings.Join(missing, ", "), strings.Join(pkgs, " "),
	)
}

// The compilers of the oracle: gcc for most intrinsics, clang for the MMX ones (gcc in
// 64-bit mode does MMX with SSE registers).
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	CompilerGCC   = "gcc-13"
	CompilerClang = "clang-14"
)

// HwCC is the C compiler of the hardware test.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
const (
	HwCC = "gcc-13"
)
