// Package download gets a file over HTTPS into a local path, and checks its SHA-256. The
// file goes through a temporary file (fileio): an error or a stop leaves no part of a file.
// A file that is there already, with the correct SHA-256, is not downloaded again. A stamp
// file next to it (StampSuffix) keeps its sum, size and modification time: while these do
// not change, a run does not read the file again for its sum.
//
// No benchmark: the time is the time of the network.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
//   - 2026-12-30 21:10: the stamp file
package download

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"hash"
	"io"
	"io/fs"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/fileio"
	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/progress"
)

// ErrStatus is the error for an HTTP answer that is not 200 OK; ErrSum for a file whose
// SHA-256 is not the expected one; ErrNoSum for a stamp without a sum.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
//   - 2026-12-30 21:10: ErrNoSum
var (
	ErrStatus = errors.New("download failed")
	ErrSum    = errors.New("wrong SHA-256")
	ErrNoSum  = errors.New("no SHA-256")
)

// HeaderSum is the HTTP header of Hugging Face with the SHA-256 of a large file; DirMode
// is the mode of a new directory; ProgressStep is the number of bytes between two progress
// lines; UserAgent is the User-Agent of the requests; MiB is the bytes of a mebibyte;
// StampSuffix is the end of the name of a stamp file, StampMax its most bytes and
// StampFields the number of its fields; CallStep is the number of bytes between two progress
// values.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
//   - 2026-12-30 21:10: StampSuffix, StampMax, StampFields
//   - 2027-01-01 07:21: CallStep
const (
	HeaderSum    = "X-Linked-Etag"
	DirMode      = 0o755
	ProgressStep = 64 << 20
	UserAgent    = "nanogpt_go"
	MiB          = 1 << 20
	StampSuffix  = ".sha256"
	StampMax     = 256
	StampFields  = 3
	CallStep     = 1 << 20
)

// Request is one download: the URL, the local path, the expected SHA-256 (hex; "" for the
// sum of the HeaderSum header, or no check without it) and the writer of the progress
// lines (nil for none), and the Reporter of the progress values (nil for none). NewRequest
// makes it.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
//   - 2027-01-01 07:21: the progress values (rep)
type Request struct {
	url  string
	path string
	sum  string
	log  io.Writer
	rep  *progress.Reporter
}

// NewRequest gives the download of url into path, with no expected SHA-256, no progress
// lines and no progress values.
//
// Example:
//
//	r := download.NewRequest("https://example.com/a.bin", "data/a.bin").WithSum(sum)
//	if err := download.Get(ctx, r); err != nil {
//		return err
//	}
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
//   - 2027-01-01 07:21: no progress values
func NewRequest(url, path string) Request {
	return Request{
		url:  url,
		path: path,
		sum:  "",
		log:  nil,
		rep:  nil,
	}
}

// WithSum gives r with the expected SHA-256 of the file, as hex.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func (r Request) WithSum(sum string) Request {
	r.sum = strings.ToLower(sum)

	return r
}

// WithLog gives r with the writer of the progress lines.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func (r Request) WithLog(w io.Writer) Request {
	r.log = w

	return r
}

// WithProgress gives r with the Reporter of the progress values: StepDownload, the bytes of
// the body after each CallStep bytes and at the end. An error of rep stops the download.
//
// Revisions:
//   - 2027-01-01 07:21: initial creation
func (r Request) WithProgress(rep *progress.Reporter) Request {
	r.rep = rep

	return r
}

// Path gives the local path of r.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func (r Request) Path() string {
	return r.path
}

// Get downloads the file of r, unless the file is there already: with an expected SHA-256,
// a file with that sum; without one, any file. It makes the directory of the file. The sum
// is the expected one of r, else the one of the HeaderSum header (ChainSum); a different
// sum is ErrSum, and the file does not change. It stops when ctx ends.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
//   - 2026-12-30 15:01: the sum of a redirect (ChainSum)
func Get(ctx context.Context, r Request) error {
	if done, err := Have(r); done || err != nil {
		return err
	}

	if err := os.MkdirAll(filepath.Dir(r.path), DirMode); err != nil {
		return fmt.Errorf("download %s: %w", r.path, err)
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodGet, r.url, nil)
	if err != nil {
		return fmt.Errorf("download %s: %w", r.url, err)
	}

	req.Header.Set("User-Agent", UserAgent)

	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return fmt.Errorf("download %s: %w", r.url, err)
	}

	defer func() {
		_ = resp.Body.Close()
	}()

	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("%w: %s: %s", ErrStatus, r.url, resp.Status)
	}

	if r.sum == "" {
		r.sum = ChainSum(resp)
	}

	return Save(r, resp.Body, resp.ContentLength)
}

// Have tells if the file of r is there already: any file without an expected SHA-256, else
// a file with that sum. A stamp with that sum and the size and modification time of the
// file stands for the sum; else Have reads the file and, for the correct sum, writes the
// stamp (a folder that cannot have it only makes the next run read the file again).
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
//   - 2026-12-30 21:10: the stamp file
func Have(r Request) (bool, error) {
	info, err := os.Stat(r.path)
	if err != nil {
		return false, nil //nolint:nilerr // no file: download it
	}

	if r.sum == "" {
		return true, nil
	}

	want := StampOf(info, r.sum)
	if got, err := ReadStamp(r.path); err == nil && got == want {
		return true, nil
	}

	sum, err := FileSum(r.path)
	if err != nil {
		return false, err
	}

	if sum != r.sum {
		return false, nil
	}

	_ = WriteStamp(r.path, want) // the stat before the sum: a later change shows

	return true, nil
}

// Stamp is the SHA-256 (hex) of a file with its size and modification time (Unix
// nanoseconds) at the time of the sum. StampOf makes it.
//
// Revisions:
//   - 2026-12-30 21:10: initial creation
type Stamp struct {
	sum   string
	size  int64
	mtime int64
}

// StampOf gives the stamp of a file with the information info and the SHA-256 sum.
//
// Revisions:
//   - 2026-12-30 21:10: initial creation
func StampOf(info os.FileInfo, sum string) Stamp {
	return Stamp{sum: sum, size: info.Size(), mtime: info.ModTime().UnixNano()}
}

// String gives the text of the stamp file: the sum, the size and the time, with a space
// between them.
//
// Revisions:
//   - 2026-12-30 21:10: initial creation
func (s Stamp) String() string {
	return fmt.Sprintf("%s %d %d\n", s.sum, s.size, s.mtime)
}

// ParseStamp gives the stamp of the text of a stamp file (Stamp.String).
//
// Revisions:
//   - 2026-12-30 21:10: initial creation
func ParseStamp(text string) (Stamp, error) {
	var (
		f        = strings.Fields(text)
		none     Stamp
		size, at int64
		err      error
	)

	if len(f) != StampFields || SumOfHeader(f[0]) == "" {
		return none, fmt.Errorf("%w: stamp %q", ErrNoSum, text)
	}

	if size, err = strconv.ParseInt(f[1], 10, 64); err != nil {
		return none, fmt.Errorf("stamp size: %w", err)
	}

	if at, err = strconv.ParseInt(f[2], 10, 64); err != nil {
		return none, fmt.Errorf("stamp time: %w", err)
	}

	return Stamp{sum: SumOfHeader(f[0]), size: size, mtime: at}, nil
}

// ReadStamp gives the stamp of the file path, from the file path+StampSuffix.
//
// Revisions:
//   - 2026-12-30 21:10: initial creation
func ReadStamp(path string) (Stamp, error) {
	f, err := os.Open(path + StampSuffix)
	if err != nil {
		return Stamp{}, fmt.Errorf("stamp: %w", err)
	}

	defer func() {
		_ = f.Close()
	}()

	text, err := io.ReadAll(io.LimitReader(f, StampMax))
	if err != nil {
		return Stamp{}, fmt.Errorf("stamp: %w", err)
	}

	return ParseStamp(string(text))
}

// WriteStamp writes the stamp s of the file path into path+StampSuffix.
//
// Revisions:
//   - 2026-12-30 21:10: initial creation
func WriteStamp(path string, s Stamp) error {
	err := fileio.WriteBytes(path+StampSuffix, fileio.FileMode, []byte(s.String()))
	if err != nil {
		return fmt.Errorf("stamp: %w", err)
	}

	return nil
}

// Remove deletes the downloaded file path and its stamp file, if it has one.
//
// Example:
//
//	if err := download.Remove(r.Path()); err != nil {
//		return err
//	}
//
// Revisions:
//   - 2026-12-30 21:10: initial creation
func Remove(path string) error {
	if err := os.Remove(path + StampSuffix); err != nil && !errors.Is(err, fs.ErrNotExist) {
		return fmt.Errorf("remove: %w", err)
	}

	if err := os.Remove(path); err != nil {
		return fmt.Errorf("remove: %w", err)
	}

	return nil
}

// Save writes body into the file of r and checks its SHA-256 against r.sum (no check for
// ""). size is the length of body for the progress lines; -1 when it is not known. With a
// sum, it writes the stamp of the new file too.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
//   - 2026-12-30 21:10: the stamp file
//   - 2027-01-01 07:21: the progress values
func Save(r Request, body io.Reader, size int64) error {
	var (
		sum = sha256.New()
		in  = &Progress{
			r:    body,
			log:  r.log,
			rep:  r.rep,
			name: r.path,
			size: size,
			done: 0,
			next: 0,
			call: 0,
		}
	)

	err := fileio.WriteFile(r.path, fileio.FileMode, func(w io.Writer) error {
		if _, err := io.Copy(io.MultiWriter(w, sum), in); err != nil {
			return fmt.Errorf("read %s: %w", r.url, err)
		}

		return CheckSum(sum, r.sum)
	})
	if err != nil {
		return fmt.Errorf("download: %w", err)
	}

	if info, err := os.Stat(r.path); err == nil && r.sum != "" {
		_ = WriteStamp(r.path, StampOf(info, r.sum)) // without it, Have reads the file
	}

	if r.log != nil {
		_, _ = fmt.Fprintf(r.log, "downloaded %s: %d bytes\n", r.path, in.done)
	}

	return nil
}

// CheckSum gives ErrSum when the SHA-256 in h is not want (hex); nil for want "".
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func CheckSum(h hash.Hash, want string) error {
	if got := hex.EncodeToString(h.Sum(nil)); want != "" && got != want {
		return fmt.Errorf("%w: %s, want %s", ErrSum, got, want)
	}

	return nil
}

// SumOfHeader gives the SHA-256 of a HeaderSum value (64 hex digits in quotes), or "" for
// another value.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func SumOfHeader(v string) string {
	v = strings.ToLower(strings.Trim(v, `"`))
	if _, err := hex.DecodeString(v); err != nil || len(v) != 2*sha256.Size {
		return ""
	}

	return v
}

// ChainSum gives the SHA-256 of the HeaderSum header of resp or of a redirect before it
// (Hugging Face sends the header with the redirect to its file server, not with the file),
// or "" when no answer has it.
//
// No benchmark: a loop over the few redirects of one download.
//
// Revisions:
//   - 2026-12-30 15:01: initial creation
func ChainSum(resp *http.Response) string {
	for resp != nil {
		if sum := SumOfHeader(resp.Header.Get(HeaderSum)); sum != "" {
			return sum
		}

		if resp.Request == nil {
			return ""
		}

		resp = resp.Request.Response
	}

	return ""
}

// FileSum gives the SHA-256 of the file path, as hex.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
func FileSum(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", fmt.Errorf("sum %s: %w", path, err)
	}

	defer func() {
		_ = f.Close()
	}()

	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", fmt.Errorf("sum %s: %w", path, err)
	}

	return hex.EncodeToString(h.Sum(nil)), nil
}

// Progress is a reader that writes a progress line to log after each ProgressStep bytes, and
// sends a progress value to rep after each CallStep bytes and at the end: done is the number
// of bytes read, next the count of the next line, call the count of the next value, size
// the length of the body (-1 if not known).
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
//   - 2027-01-01 07:21: the progress values (rep, call)
type Progress struct {
	r    io.Reader
	log  io.Writer
	rep  *progress.Reporter
	name string
	size int64
	done int64
	next int64
	call int64
}

// Read reads from the body, writes the progress lines and sends the progress values. An
// error of the Reporter ends the read.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
//   - 2027-01-01 07:21: the progress values
func (p *Progress) Read(b []byte) (int, error) {
	n, err := p.r.Read(b)
	p.done += int64(n)

	if p.done >= p.call || err != nil {
		p.call += CallStep

		v := progress.New(progress.StepDownload, progress.UnitBytes, p.done,
			max(p.size, 0))
		if sendErr := p.rep.Send(v); sendErr != nil {
			return n, fmt.Errorf("progress: %w", sendErr)
		}
	}

	if p.log != nil && p.done >= p.next {
		if p.size > 0 {
			_, _ = fmt.Fprintf(p.log, "download %s: %d of %d MiB\n", p.name,
				p.done/MiB, p.size/MiB)
		}

		p.next += ProgressStep
	}

	return n, err //nolint:wrapcheck // io.Copy needs io.EOF as it is
}
