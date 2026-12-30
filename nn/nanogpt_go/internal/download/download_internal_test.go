package download

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
)

// ServeBody is the file of the test server; the path /sum gives it with its SHA-256 in
// HeaderSum, /bad with a wrong one, /missing gives 404, /hop is a redirect to /x with a
// wrong sum in HeaderSum (as Hugging Face: the sum is in the redirect). ServeMode is the
// mode of the files of the tests.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
//   - 2026-12-30 15:01: /hop
const (
	ServeBody = "the text of the test file\n"
	ServeMode = 0o600
)

// ServeTest gives a server of ServeBody and a counter of its requests.
//
// No benchmark: a test helper.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func ServeTest(t *testing.T) (*httptest.Server, *atomic.Int32) {
	t.Helper()

	var (
		count atomic.Int32
		sum   = sha256.Sum256([]byte(ServeBody))
		zero  = `"` + strings.Repeat("0", 2*sha256.Size) + `"`
		srv   = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter,
			r *http.Request,
		) {
			count.Add(1)

			switch r.URL.Path {
			case "/missing":
				http.NotFound(w, r)

				return
			case "/sum":
				w.Header().Set(HeaderSum, `"`+hex.EncodeToString(sum[:])+`"`)
			case "/bad":
				w.Header().Set(HeaderSum, zero)
			case "/hop":
				w.Header().Set(HeaderSum, zero)
				http.Redirect(w, r, "/x", http.StatusFound)

				return
			}

			_, _ = w.Write([]byte(ServeBody))
		}))
	)

	t.Cleanup(srv.Close)

	return srv, &count
}

// TestGet checks Get: a new file in a new directory, the sum of the header, no second
// download of a file with the correct sum, ErrSum (and no file) for a wrong sum, ErrStatus
// for 404, and an error for a stopped context.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func TestGet(t *testing.T) {
	t.Parallel()

	var (
		srv, count = ServeTest(t)
		dir        = t.TempDir()
		path       = filepath.Join(dir, "a", "b.txt")
		want       = sha256.Sum256([]byte(ServeBody))
		r          = NewRequest(srv.URL+"/sum", path).WithSum(hex.EncodeToString(want[:]))
		ctx        = context.Background()
	)

	for range 2 {
		if err := Get(ctx, r); err != nil {
			t.Fatal(err)
		}
	}

	if got, _ := os.ReadFile(path); string(got) != ServeBody || count.Load() != 1 {
		t.Errorf("file %q, %d requests, want %q and 1", got, count.Load(), ServeBody)
	}

	bad := filepath.Join(dir, "bad.txt")
	if err := Get(ctx, NewRequest(srv.URL+"/bad", bad)); !errors.Is(err, ErrSum) {
		t.Errorf("header sum: %v, want ErrSum", err)
	}

	if _, err := os.Stat(bad); err == nil {
		t.Error("a file after ErrSum")
	}

	if err := Get(ctx, NewRequest(srv.URL+"/x", bad).WithSum("00")); !errors.Is(err, ErrSum) {
		t.Errorf("given sum: %v, want ErrSum", err)
	}

	miss := NewRequest(srv.URL+"/missing", filepath.Join(dir, "m"))
	if err := Get(ctx, miss); !errors.Is(err, ErrStatus) {
		t.Errorf("404: %v, want ErrStatus", err)
	}

	stopped, cancel := context.WithCancel(ctx)
	cancel()

	if err := Get(stopped, NewRequest(srv.URL+"/x", filepath.Join(dir, "c"))); err == nil {
		t.Error("stopped context: no error")
	}
}

// TestRedirect checks that Get uses the sum in the header of a redirect (as Hugging Face
// sends it): a wrong sum there is ErrSum.
//
// Revisions:
//   - 2026-12-30 15:01: initial creation
func TestRedirect(t *testing.T) {
	t.Parallel()

	var (
		srv, count = ServeTest(t)
		path       = filepath.Join(t.TempDir(), "hop.txt")
	)

	if err := Get(t.Context(), NewRequest(srv.URL+"/hop", path)); !errors.Is(err, ErrSum) {
		t.Errorf("redirect sum: %v, want ErrSum", err)
	}

	if count.Load() != 2 {
		t.Errorf("%d requests, want 2 (the redirect and the file)", count.Load())
	}
}

// TestHave checks Have: no file, any file without a sum, a file with the wrong sum.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func TestHave(t *testing.T) {
	t.Parallel()

	path := filepath.Join(t.TempDir(), "f")
	if ok, err := Have(NewRequest("", path)); ok || err != nil {
		t.Errorf("no file: %v, %v", ok, err)
	}

	if err := os.WriteFile(path, []byte("x"), ServeMode); err != nil {
		t.Fatal(err)
	}

	if ok, _ := Have(NewRequest("", path)); !ok {
		t.Error("a file without a sum: false")
	}

	if ok, _ := Have(NewRequest("", path).WithSum("00")); ok {
		t.Error("a file with the wrong sum: true")
	}
}

// TestSumOfHeader checks SumOfHeader: 64 hex digits in quotes, in upper case too; "" for
// another value.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func TestSumOfHeader(t *testing.T) {
	t.Parallel()

	hexSum := strings.Repeat("ab", sha256.Size)
	for v, want := range map[string]string{
		`"` + hexSum + `"`:                   hexSum,
		strings.ToUpper(hexSum):              hexSum,
		`"abc"`:                              "",
		"":                                   "",
		`"` + strings.Repeat("zz", 32) + `"`: "",
	} {
		if got := SumOfHeader(v); got != want {
			t.Errorf("%q: %q, want %q", v, got, want)
		}
	}
}
