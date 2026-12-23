package core

import (
	"context"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
)

// DataServer serves valid JSON at /ok.json, an HTML page at /page.json and a refusal
// (403) at the other paths. It counts the requests in hits.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func DataServer(t *testing.T, hits *atomic.Int32) *httptest.Server {
	t.Helper()

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)

		switch r.URL.Path {
		case "/ok.json":
			_, _ = w.Write([]byte(`[{"name": "vaddq_f32"}]`))
		case "/page.json":
			_, _ = w.Write([]byte("<html>Access Denied</html>"))
		default:
			http.Error(w, "Access Denied", http.StatusForbidden)
		}
	}))
	t.Cleanup(srv.Close)

	return srv
}

// TestFetchData downloads a JSON data file; a file that is there is not downloaded again.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func TestFetchData(t *testing.T) {
	t.Parallel()

	var hits atomic.Int32

	var (
		srv = DataServer(t, &hits)
		ok  = NewDataFile(
			filepath.Join(t.TempDir(), "data", "arm.json"),
			srv.URL+"/ok.json",
			"",
		)
	)

	for range 2 {
		if err := ok.Fetch(context.Background(), io.Discard); err != nil {
			t.Fatal(err)
		}
	}

	if hits.Load() != 1 {
		t.Fatalf("%d downloads, want 1", hits.Load())
	}
}

// TestFetchDataErrors checks that an HTML page, a refusal (403) and a wrong SHA-256 give
// an error that tells how to get the file, and leave no file.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
//   - 2026-12-19 10:31: quantized matrices, Q1_0, SWAR decoders, var blocks
func TestFetchDataErrors(t *testing.T) {
	t.Parallel()

	var hits atomic.Int32

	var (
		srv = DataServer(t, &hits)
		dir = t.TempDir()
	)

	for _, c := range []struct {
		name, path, sum string
		want            error
	}{
		{name: "page.json", path: "/page.json", sum: "", want: ErrBadData},
		{name: "denied.json", path: "/denied.json", sum: "", want: ErrTool},
		{name: "sum.json", path: "/ok.json", sum: "00", want: ErrChecksum},
	} {
		f := NewDataFile(filepath.Join(dir, c.name), srv.URL+c.path, c.sum)

		err := f.Fetch(context.Background(), io.Discard)
		if !errors.Is(err, c.want) || !errors.Is(err, ErrNoData) {
			t.Errorf("%s: err %v, want %v and %v", c.name, err, c.want, ErrNoData)
		} else if !strings.Contains(err.Error(), "web browser") {
			t.Errorf("%s: err %v does not tell how to get the file", c.name, err)
		}

		if names, _ := filepath.Glob(filepath.Join(dir, c.name+"*")); len(names) != 0 {
			t.Errorf("%s: files are there: %v", c.name, names)
		}
	}
}
