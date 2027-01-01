package download

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"io/fs"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/must"
	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/progress"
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

// TestStamp checks the stamp of a download: Get writes it, Have takes it for the sum while
// the size and the time of the file stay (even if the bytes change), and reads the file
// again when the time changes or the stamp is bad.
//
// Revisions:
//   - 2026-12-30 21:10: initial creation
func TestStamp(t *testing.T) {
	t.Parallel()

	var (
		srv, _ = ServeTest(t)
		path   = filepath.Join(t.TempDir(), "s.txt")
		sum    = sha256.Sum256([]byte(ServeBody))
		r      = NewRequest(srv.URL+"/x", path).WithSum(hex.EncodeToString(sum[:]))
		other  = []byte(strings.ToUpper(ServeBody))
	)

	must.OK(t, Get(context.Background(), r))

	info := StatFile(t, path)
	if got, err := ReadStamp(path); err != nil || got != StampOf(info, r.sum) {
		t.Fatalf("stamp after Get: %v, %v", got, err)
	}

	WriteKeepTime(t, path, other, info.ModTime())

	if ok, err := Have(r); !ok || err != nil {
		t.Errorf("same size and time: %v, %v, want the stamp", ok, err)
	}

	must.OK(t, os.Chtimes(path, info.ModTime(), info.ModTime().Add(time.Second)))

	if ok, _ := Have(r); ok {
		t.Error("a new time: true for other bytes")
	}

	WriteKeepTime(t, path, []byte(ServeBody), info.ModTime())
	must.OK(t, os.WriteFile(path+StampSuffix, []byte("bad"), ServeMode))

	if ok, err := Have(r); !ok || err != nil {
		t.Errorf("a bad stamp: %v, %v", ok, err)
	}

	if got, err := ReadStamp(path); err != nil || got != StampOf(StatFile(t, path), r.sum) {
		t.Errorf("stamp after Have: %v, %v", got, err)
	}
}

// StatFile gives the information of the file path, or stops the test.
//
// Revisions:
//   - 2026-12-30 21:10: initial creation
func StatFile(t *testing.T, path string) os.FileInfo {
	t.Helper()

	info, err := os.Stat(path)
	must.OK(t, err)

	return info
}

// WriteKeepTime writes data into the file path and gives it the modification time at.
//
// Revisions:
//   - 2026-12-30 21:10: initial creation
func WriteKeepTime(t *testing.T, path string, data []byte, at time.Time) {
	t.Helper()

	must.OK(t, os.WriteFile(path, data, ServeMode))
	must.OK(t, os.Chtimes(path, at, at))
}

// TestParseStamp checks that ParseStamp gives the stamp of Stamp.String, and an error for a
// text with other fields.
//
// Revisions:
//   - 2026-12-30 21:10: initial creation
func TestParseStamp(t *testing.T) {
	t.Parallel()

	var (
		sum  = strings.Repeat("ab", sha256.Size)
		want = Stamp{sum: sum, size: 548105171, mtime: 1767100000123456789}
	)

	if got, err := ParseStamp(want.String()); err != nil || got != want {
		t.Errorf("round trip: %v, %v, want %v", got, err, want)
	}

	if got, err := ParseStamp(strings.ToUpper(sum) + " 1 2"); err != nil || got.sum != sum {
		t.Errorf("upper case: %v, %v", got, err)
	}

	for _, text := range []string{
		"", sum, sum + " 1", sum + " 1 2 3", "00 1 2", sum + " x 2", sum + " 1 y",
	} {
		if _, err := ParseStamp(text); err == nil {
			t.Errorf("%q: no error", text)
		}
	}
}

// TestRemove checks that Remove deletes a file with or without its stamp, and gives an
// error for a file that is not there.
//
// Revisions:
//   - 2026-12-30 21:10: initial creation
func TestRemove(t *testing.T) {
	t.Parallel()

	path := filepath.Join(t.TempDir(), "f")

	for _, stamp := range []bool{true, false} {
		must.OK(t, os.WriteFile(path, []byte("x"), ServeMode))

		if stamp {
			must.OK(t, os.WriteFile(path+StampSuffix, []byte("x"), ServeMode))
		}

		if err := Remove(path); err != nil {
			t.Errorf("stamp %v: %v", stamp, err)
		}

		for _, p := range []string{path, path + StampSuffix} {
			if _, err := os.Stat(p); !errors.Is(err, fs.ErrNotExist) {
				t.Errorf("stamp %v: %s is there (%v)", stamp, p, err)
			}
		}
	}

	if err := Remove(path); err == nil {
		t.Error("no file: no error")
	}
}

// TestSaveProgress saves a body of 2.5 MiB with a Reporter: the bytes must grow, and the last
// value must be the full body.
//
// Revisions:
//   - 2027-01-01 07:21: initial creation
func TestSaveProgress(t *testing.T) {
	t.Parallel()

	var (
		size = int64(5 * CallStep / 2)
		body = strings.Repeat("a", int(size))
		path = filepath.Join(t.TempDir(), "a.bin")
		got  []progress.Progress
		rep  = progress.NewReporter(func(p progress.Progress) {
			got = append(got, p)
		})
	)

	if err := Save(NewRequest("u", path).WithProgress(rep), strings.NewReader(body),
		size); err != nil {
		t.Fatal(err)
	}

	if n := len(got); n < 4 || got[n-1].Done() != size || got[n-1].Total() != size {
		t.Fatalf("values %v, want 4 or more, the last %d bytes", got, size)
	}

	for i, p := range got {
		if p.Step() != progress.StepDownload || (i > 0 && p.Done() < got[i-1].Done()) {
			t.Errorf("value %d: %v", i, p)
		}
	}
}

// TestSaveProgressPanic checks that a progress function that panics gives ErrPanic and no
// file.
//
// Revisions:
//   - 2027-01-01 07:21: initial creation
func TestSaveProgressPanic(t *testing.T) {
	t.Parallel()

	var (
		body = strings.Repeat("a", 3*CallStep)
		path = filepath.Join(t.TempDir(), "b.bin")
		bad  = progress.NewReporter(func(progress.Progress) {
			panic("a bad progress function")
		})
	)

	err := Save(NewRequest("u", path).WithProgress(bad), strings.NewReader(body),
		int64(len(body)))

	if !errors.Is(err, progress.ErrPanic) {
		t.Errorf("panic: %v, want ErrPanic", err)
	}

	if _, err := os.Stat(path); !errors.Is(err, os.ErrNotExist) {
		t.Errorf("a file after the panic: %v", err)
	}
}
