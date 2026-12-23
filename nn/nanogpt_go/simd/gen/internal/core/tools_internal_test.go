package core

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"
)

// TestDownloadUnpack downloads an archive from a local server, checks its SHA-256, and
// unpacks it; a wrong SHA-256 leaves no file.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func TestDownloadUnpack(t *testing.T) {
	t.Parallel()

	if NeedTools("tar", "xz") != nil {
		t.Skip("no tar or xz")
	}

	var (
		ctx  = context.Background()
		dir  = t.TempDir()
		name = "zig-test"
	)

	data := MakeArchive(t, t.TempDir(), name)

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write(data)
	}))
	defer srv.Close()

	var (
		sum  = sha256.Sum256(data)
		path = filepath.Join(dir, name+".tar.xz")
	)

	err := Download(ctx, srv.URL, path, hex.EncodeToString(sum[:4]))
	if !errors.Is(err, ErrChecksum) {
		t.Fatalf("wrong sum: err %v, want ErrChecksum", err)
	}

	if _, err := os.Stat(path); err == nil {
		t.Fatal("wrong sum: the file is there")
	}

	if err := Download(ctx, srv.URL, path, hex.EncodeToString(sum[:])); err != nil {
		t.Fatal(err)
	}

	if err := Unpack(ctx, path, dir, name); err != nil {
		t.Fatal(err)
	}

	got, err := os.ReadFile(filepath.Join(dir, name, "zig"))
	if err != nil || string(got) != "zig" {
		t.Fatalf("unpacked: %q, %v", got, err)
	}
}

// MakeArchive makes in dir an archive like that of zig, with name/zig, and gives its
// bytes.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func MakeArchive(t *testing.T, dir, name string) []byte {
	t.Helper()

	if err := MakeDir(filepath.Join(dir, name)); err != nil {
		t.Fatal(err)
	}

	if err := WriteFile(filepath.Join(dir, name, "zig"), []byte("zig")); err != nil {
		t.Fatal(err)
	}

	archive := filepath.Join(dir, "a.tar.xz")

	_, err := RunTool(context.Background(), "tar", "-cJf", archive, "-C", dir, name)
	if err != nil {
		t.Fatal(err)
	}

	data, err := os.ReadFile(archive)
	if err != nil {
		t.Fatal(err)
	}

	return data
}
