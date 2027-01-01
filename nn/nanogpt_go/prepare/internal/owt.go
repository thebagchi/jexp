package internal

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"sync"
	"time"

	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/download"
	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/fileio"
	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/parquet"
	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/progress"
	"github.com/thebagchi/jexp/nn/nanogpt_go/internal/safe"
	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/algo"
	"github.com/thebagchi/jexp/nn/nanogpt_go/tokenizer"
)

// The data set OpenWebText of Hugging Face, as prepare_by_file.py of nanoGPT: the URL of
// its files at the pinned revision, the number of files, the part of the documents in
// val.bin, the seed of the split, the state file and the folder of the downloads (both in
// the folder of the data set), and the column of the text.
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
//   - 2026-12-30 15:01: the files, the state and the split of prepare_by_file.py
const (
	OWTURL = "https://huggingface.co/datasets/Skylion007/openwebtext/resolve/" +
		"79d93d786212f7344586290adb811d4ae6a1762c/"
	OWTFiles    = 80
	OWTValPart  = 0.0005
	OWTSeed     = 2357
	StateFile   = "prepare_by_file.json"
	DownloadDir = "download"
	TextColumn  = "text"
)

// The work of one file: the documents of one part (a goroutine encodes a part), the
// documents between two progress lines, the flags to open a .bin file and its buffer, the
// bytes of a megabyte for the speed and the tokens of a billion for the log.
//
// Revisions:
//   - 2026-12-30 15:01: initial creation
const (
	BatchDocs    = 1000
	ProgressDocs = 20000
	AppendFlags  = os.O_WRONLY | os.O_APPEND | os.O_CREATE
	BufBytes     = 1 << 20
	MegaByte     = 1e6
	Billion      = 1e9
)

// State is the state file of OpenWebText (prepare_by_file.json, the format of
// prepare_by_file.py): the names of the files that are done, and the tokens of train.bin
// and val.bin after them.
//
// Revisions:
//   - 2026-12-30 15:01: initial creation
type State struct {
	Done   []string    `json:"done"`
	Tokens StateTokens `json:"tokens"`
}

// StateTokens are the tokens of train.bin and val.bin in State.
//
// Revisions:
//   - 2026-12-30 15:01: initial creation
type StateTokens struct {
	Train int64 `json:"train"`
	Val   int64 `json:"val"`
}

// Counts are the documents, the bytes of text and the tokens of train.bin and val.bin of
// one file (an end-of-text token after each document).
//
// Revisions:
//   - 2026-12-30 15:01: initial creation
type Counts struct {
	docs  int64
	bytes int64
	train int64
	val   int64
}

// OWTWork is the work of PrepareOWT: the options, the GPT-2 vocabulary, the folder of the
// data set and the kernel set of the token files (AppendTokens).
//
// Revisions:
//   - 2026-12-30 15:01: initial creation
//   - 2026-12-30 18:32: the kernels
type OWTWork struct {
	opt     *Options
	vocab   *tokenizer.Vocab
	dir     string
	kernels *algo.Kernels
}

// FileJob encodes the documents of one Parquet file: the work, the file, its index in the
// data set (the seed of its split), the documents of one part (BatchDocs), and the writers
// of train.bin and val.bin.
//
// Revisions:
//   - 2026-12-30 15:01: initial creation
type FileJob struct {
	work  OWTWork
	file  *parquet.File
	index int
	batch int
	train io.Writer
	val   io.Writer
}

// Batch is one part of the documents of a file: the texts, and for each text if it goes to
// val.bin; after the work, the tokens of the two files as uint16 values, the bytes of the
// texts, or the error.
//
// Revisions:
//   - 2026-12-30 15:01: initial creation
type Batch struct {
	texts []string
	picks []bool
	train []byte
	val   []byte
	docs  int64
	bytes int64
	err   error
}

// PrepareOWT writes the data set openwebtext as prepare_by_file.py of nanoGPT, without
// Python: for each of the 80 Parquet files that is not done (at most the files of o, 0 for
// all), it downloads the file into the folder of the data set, adds the GPT-2 tokens of
// each document and an end-of-text token to train.bin or val.bin, deletes the file and
// records it in the state file. A document goes to val.bin when the next random number of
// numpy's default_rng([2357, index]) is below 0.0005; the files are byte-identical to those
// of prepare_by_file.py. A stopped run continues after the last file that is done: it cuts
// train.bin and val.bin back to the sizes of the state file first.
//
// No benchmark: the work is in EncodeBatch (BenchmarkEncodeBatch).
//
// Revisions:
//   - 2026-12-30 14:41: initial creation
//   - 2026-12-30 15:01: the data set, as prepare_by_file.py
//   - 2026-12-30 18:32: the kernels of the token files
func PrepareOWT(ctx context.Context, o *Options) error {
	dir, err := DataDir(o)
	if err != nil {
		return err
	}

	st, err := LoadState(dir)
	if err != nil {
		return err
	}

	if err := CutBins(dir, &st, o.log); err != nil {
		return err
	}

	v, err := GPT2Vocab(ctx, o)
	if err != nil {
		return err
	}

	todo := Todo(&st, o.files)
	_, _ = fmt.Fprintf(o.log, "%d of %d files done; this run does %d\n", len(st.Done),
		OWTFiles, len(todo))

	for _, i := range todo {
		if err := PrepareFile(
			ctx,
			OWTWork{opt: o, vocab: v, dir: dir, kernels: algo.AllKernels()[0]},
			&st,
			i,
		); err != nil {
			return err
		}
	}

	if len(st.Done) == OWTFiles {
		_, _ = fmt.Fprintf(o.log, "ALL DONE: train.bin %d tokens, val.bin %d tokens\n",
			st.Tokens.Train, st.Tokens.Val)
	}

	return nil
}

// OWTName gives the name of file i of the data set, as in the state file.
//
// Revisions:
//   - 2026-12-30 15:01: initial creation
func OWTName(i int) string {
	return fmt.Sprintf("plain_text/train-%05d-of-%05d.parquet", i, OWTFiles)
}

// LoadState reads the state file of dir; without one, the state of no files, and ErrData
// when train.bin or val.bin are there (their data is not known).
//
// No benchmark: one small file.
//
// Revisions:
//   - 2026-12-30 15:01: initial creation
func LoadState(dir string) (State, error) {
	var (
		st   = State{Done: []string{}, Tokens: StateTokens{Train: 0, Val: 0}}
		path = filepath.Join(dir, StateFile)
	)

	data, err := os.ReadFile(path)
	if errors.Is(err, os.ErrNotExist) {
		for _, name := range []string{TrainFile, ValFile} {
			bin := filepath.Join(dir, name)
			if _, err := os.Stat(bin); err == nil {
				return st, fmt.Errorf(
					"%w: %s exists, but %s does not; move or delete the "+
						".bin files, then start again",
					ErrData,
					bin,
					path,
				)
			}
		}

		return st, nil
	}

	if err != nil {
		return st, fmt.Errorf("prepare: %w", err)
	}

	var got State // Done stays nil without the list of files
	if err := json.Unmarshal(data, &got); err != nil {
		return st, fmt.Errorf("%w: %s: %w", ErrData, path, err)
	}

	if got.Done == nil || got.Tokens.Train < 0 || got.Tokens.Val < 0 {
		return st, fmt.Errorf(
			"%w: %s has no list of files or negative tokens",
			ErrData,
			path,
		)
	}

	return got, nil
}

// SaveState writes st into the state file of dir, as json.dump(state, f, indent=1) of
// Python; the file is complete or not changed.
//
// Revisions:
//   - 2026-12-30 15:01: initial creation
func SaveState(dir string, st *State) error {
	data, err := json.MarshalIndent(st, "", " ")
	if err != nil {
		return fmt.Errorf("prepare: %w", err)
	}

	if err := fileio.WriteBytes(filepath.Join(dir, StateFile), FileMode, data); err != nil {
		return fmt.Errorf("prepare: %w", err)
	}

	return nil
}

// CutBins makes train.bin and val.bin of dir (when they are not there) and cuts each to
// the tokens of st: a stopped run can leave more. A file with fewer tokens is ErrData.
//
// No benchmark: two files.
//
// Revisions:
//   - 2026-12-30 15:01: initial creation
func CutBins(dir string, st *State, log io.Writer) error {
	for _, bin := range []struct {
		name   string
		tokens int64
	}{{TrainFile, st.Tokens.Train}, {ValFile, st.Tokens.Val}} {
		var (
			path = filepath.Join(dir, bin.name)
			size = TokenBytes * bin.tokens
		)

		f, err := os.OpenFile(path, os.O_WRONLY|os.O_CREATE, FileMode)
		if err != nil {
			return fmt.Errorf("prepare: %w", err)
		}

		err = CutFile(f, size, log)
		if cerr := f.Close(); err == nil && cerr != nil {
			err = fmt.Errorf("prepare: %w", cerr)
		}

		if err != nil {
			return err
		}
	}

	return nil
}

// CutFile cuts f to size bytes; ErrData when f is smaller.
//
// Revisions:
//   - 2026-12-30 15:01: initial creation
func CutFile(f *os.File, size int64, log io.Writer) error {
	info, err := f.Stat()
	if err != nil {
		return fmt.Errorf("prepare: %w", err)
	}

	switch {
	case info.Size() < size:
		return fmt.Errorf("%w: %s has %d bytes, the state file %d", ErrData, f.Name(),
			info.Size(), size)
	case info.Size() > size:
		_, _ = fmt.Fprintf(log, "%s: cut from %d to %d bytes\n", filepath.Base(f.Name()),
			info.Size(), size)

		if err := f.Truncate(size); err != nil {
			return fmt.Errorf("prepare: %w", err)
		}
	}

	return nil
}

// Todo gives the indexes of the files that are not done, at most files of them (0 for
// all).
//
// No benchmark: a loop over the 80 files.
//
// Revisions:
//   - 2026-12-30 15:01: initial creation
func Todo(st *State, files int) []int {
	todo := make([]int, 0, OWTFiles)

	for i := range OWTFiles {
		if !slices.Contains(st.Done, OWTName(i)) {
			todo = append(todo, i)
		}
	}

	if files > 0 && files < len(todo) {
		todo = todo[:files]
	}

	return todo
}

// PrepareFile does file index of the data set: it downloads the file (with the SHA-256 of
// Hugging Face), adds its tokens to train.bin and val.bin, deletes the file and records it
// in st and in the state file. It sends the progress values of the download and, at the
// end, the files that are done (StepPrepare).
//
// No benchmark: the work is in EncodeBatch (BenchmarkEncodeBatch).
//
// Revisions:
//   - 2026-12-30 15:01: initial creation
//   - 2027-01-01 07:21: the progress values
func PrepareFile(ctx context.Context, w OWTWork, st *State, index int) error {
	var (
		start = time.Now()
		name  = OWTName(index)
		path  = filepath.Join(w.dir, DownloadDir, filepath.FromSlash(name))
		rep   = progress.NewReporter(w.opt.prog)
		req   = download.NewRequest(OWTURL+name, path).WithLog(w.opt.log).WithProgress(rep)
	)

	if err := download.Get(ctx, req); err != nil {
		return fmt.Errorf("prepare: %w", err)
	}

	got := time.Now()

	c, err := AppendFile(ctx, w, path, index)
	if err != nil {
		return err
	}

	if err := RemoveDownload(w.dir, path); err != nil {
		return err
	}

	st.Tokens.Train, st.Tokens.Val = st.Tokens.Train+c.train, st.Tokens.Val+c.val
	st.Done = append(st.Done, name)

	if err := SaveState(w.dir, st); err != nil {
		return err
	}

	var (
		took  = time.Since(got)
		total = float64(st.Tokens.Train+st.Tokens.Val) / Billion
	)

	_, _ = fmt.Fprintf(w.opt.log, "%d/%d %s: %d documents, %d tokens (%d val) in %.0f s, "+
		"%.1f MB/s, download %.0f s; total %.2fB tokens (%d val) %s\n", len(st.Done),
		OWTFiles, filepath.Base(name), c.docs, c.train+c.val, c.val, took.Seconds(),
		Speed(c.bytes, took), got.Sub(start).Seconds(), total, st.Tokens.Val,
		time.Now().Format(time.TimeOnly))

	v := progress.New(progress.StepPrepare, progress.UnitFiles, int64(len(st.Done)), OWTFiles)
	if err := rep.Send(v); err != nil {
		return fmt.Errorf("prepare: %w", err)
	}

	return nil
}

// RemoveDownload deletes the downloaded file path and its stamp, then the folders between
// it and the folder of the downloads of dir when they are empty.
//
// No benchmark: one file.
//
// Revisions:
//   - 2026-12-30 15:01: initial creation
//   - 2026-12-30 21:10: the stamp file too (download.Remove)
func RemoveDownload(dir, path string) error {
	if err := download.Remove(path); err != nil {
		return fmt.Errorf("prepare: %w", err)
	}

	top := filepath.Join(dir, DownloadDir)
	for d := filepath.Dir(path); len(d) >= len(top); d = filepath.Dir(d) {
		if !RemoveEmpty(d) {
			break // a folder with other files
		}
	}

	return nil
}

// RemoveEmpty deletes the folder dir when it is empty, and tells if it did.
//
// Revisions:
//   - 2026-12-30 15:01: initial creation
func RemoveEmpty(dir string) bool {
	return os.Remove(dir) == nil
}

// SplitRNG gives the random numbers of the split of file index: numpy's
// default_rng([2357, index]).
//
// Revisions:
//   - 2026-12-30 15:01: initial creation
func SplitRNG(index int) *PCG64 {
	return NewPCG64([]uint32{OWTSeed, uint32(index)}) //nolint:gosec // an index of a file
}

// AppendFile adds the tokens of the Parquet file path (file index of the data set) to
// train.bin and val.bin of w and gives the counts. After an error the .bin files can have
// a part of the file; the next run cuts it (CutBins).
//
// No benchmark: the work is in EncodeBatch (BenchmarkEncodeBatch).
//
// Revisions:
//   - 2026-12-30 15:01: initial creation
func AppendFile(ctx context.Context, w OWTWork, path string, index int) (Counts, error) {
	p, err := parquet.Open(path)
	if err != nil {
		return Counts{}, fmt.Errorf("prepare: %w", err)
	}

	defer func() {
		_ = p.Close()
	}()

	var c Counts

	err = AppendBins(w.dir, func(train, val io.Writer) error {
		var (
			j = FileJob{
				work: w, file: p, index: index, batch: BatchDocs, train: train,
				val: val,
			}
			err error
		)

		c, err = j.Encode(ctx)

		return err
	})

	return c, err
}

// AppendBins opens train.bin and val.bin of dir to add to their ends, calls fn with
// buffered writers of the two, then writes the buffers and closes the files. After a
// panic of fn the files are closed too.
//
// No benchmark: the work is in fn.
//
// Revisions:
//   - 2026-12-30 15:01: initial creation
func AppendBins(dir string, fn func(train, val io.Writer) error) error {
	var files [2]*os.File

	defer func() {
		for _, f := range files {
			if f != nil {
				_ = f.Close() // after a panic or an error; else closed already
			}
		}
	}()

	for k, name := range []string{TrainFile, ValFile} {
		f, err := os.OpenFile(filepath.Join(dir, name), AppendFlags, FileMode)
		if err != nil {
			return fmt.Errorf("prepare: %w", err)
		}

		files[k] = f
	}

	var (
		train = bufio.NewWriterSize(files[0], BufBytes)
		val   = bufio.NewWriterSize(files[1], BufBytes)
	)

	err := fn(train, val)
	if err == nil {
		err = errors.Join(train.Flush(), val.Flush())
	}

	for k, f := range files {
		if cerr := f.Close(); cerr != nil && err == nil {
			err = cerr
		}

		files[k] = nil
	}

	if err != nil {
		return fmt.Errorf("prepare: %w", err)
	}

	return nil
}

// Encode reads the documents of the file in parts, encodes the parts in parallel (threads
// of the options) and writes their tokens in order. A panic of a goroutine ends its
// channels; Encode then panics with the first panic (a *safe.PanicError). When parent
// ends, the goroutines stop at the next part and Encode gives the cause of parent. Encode
// returns after its goroutines: then the file can close.
//
// Benchmark: BenchmarkFileJob.
//
// Revisions:
//   - 2026-12-30 15:01: initial creation
func (j FileJob) Encode(parent context.Context) (Counts, error) {
	ctx, cancel := context.WithCancel(parent)
	defer cancel()

	var (
		n    = j.work.opt.threads
		ins  = make([]chan Batch, n)
		outs = make([]chan Batch, n)
		slot safe.Slot
		wg   sync.WaitGroup
	)

	for w := range ins {
		ins[w], outs[w] = make(chan Batch, 1), make(chan Batch, 1)

		wg.Go(func() {
			j.Work(ctx, ins[w], outs[w], &slot)
		})
	}

	wg.Go(func() {
		j.Read(ctx, ins, &slot)
	})

	c, err := j.Collect(outs)

	cancel() // the goroutines stop after an error of Collect or a panic
	wg.Wait()
	slot.Raise()

	if err == nil && parent.Err() != nil {
		err = fmt.Errorf("after %d documents: %w", c.docs, context.Cause(parent))
	}

	return c, err
}

// Read reads the texts of the file, picks for each if it goes to val.bin, and gives part i
// to goroutine i mod workers. A read error goes to the goroutine of the next part. slot
// gets a panic before the channels end.
//
// Benchmark: BenchmarkFileJob.
//
// Revisions:
//   - 2026-12-30 15:01: initial creation
func (j FileJob) Read(ctx context.Context, ins []chan Batch, slot *safe.Slot) {
	defer func() {
		for _, in := range ins {
			close(in)
		}
	}()
	defer slot.Catch()

	var (
		rng  = SplitRNG(j.index)
		b    = NewBatch(j.batch)
		sent = 0
	)

	send := func(b *Batch) bool {
		select {
		case ins[sent%len(ins)] <- *b:
			sent++

			return true
		case <-ctx.Done():
			return false
		}
	}

	err := j.file.Strings(ctx, TextColumn, func(text string) error {
		b.texts, b.picks = append(
			b.texts,
			text,
		), append(
			b.picks,
			rng.Random() < OWTValPart,
		)
		if len(b.texts) < j.batch {
			return nil
		}

		if !send(&b) {
			return context.Cause(ctx)
		}

		b = NewBatch(j.batch)

		return nil
	})
	if err != nil {
		b.err = fmt.Errorf("prepare: %w", err)
	}

	if len(b.texts) > 0 || b.err != nil {
		send(&b)
	}
}

// NewBatch gives an empty part of n documents.
//
// Revisions:
//   - 2026-12-30 15:01: initial creation
func NewBatch(n int) Batch {
	return Batch{
		texts: make([]string, 0, n),
		picks: make([]bool, 0, n),
		train: nil,
		val:   nil,
		docs:  0,
		bytes: 0,
		err:   nil,
	}
}

// Work encodes the parts of one goroutine, in their order. slot gets a panic before out
// ends.
//
// Benchmark: BenchmarkFileJob.
//
// Revisions:
//   - 2026-12-30 15:01: initial creation
//   - 2026-12-30 18:32: the kernels of the work (EncodeBatch)
func (j FileJob) Work(ctx context.Context, in <-chan Batch, out chan<- Batch, slot *safe.Slot) {
	defer close(out)
	defer slot.Catch()

	for b := range in {
		if b.err == nil {
			b.err = EncodeBatch(j.work.kernels, j.work.vocab, &b)
		}

		select {
		case out <- b:
		case <-ctx.Done():
			return
		}
	}
}

// EncodeBatch encodes the texts of b as encode_ordinary of tiktoken, adds an end-of-text
// token after each and puts the tokens into b.train or b.val, as b.picks tells. It drops
// the texts. The kernels k write the token ids (AppendTokens).
//
// Benchmark: BenchmarkEncodeBatch.
//
// Revisions:
//   - 2026-12-30 15:01: initial creation
//   - 2026-12-30 18:32: the NarrowU16 kernel of k
func EncodeBatch(k *algo.Kernels, v *tokenizer.Vocab, b *Batch) error {
	for i, text := range b.texts {
		ids, err := v.EncodeOrdinary(text)
		if err != nil {
			return fmt.Errorf("prepare: %w", err)
		}

		ids = append(ids, GPT2EndOfText)

		if b.picks[i] {
			b.val, err = AppendTokens(k, b.val, ids)
		} else {
			b.train, err = AppendTokens(k, b.train, ids)
		}

		if err != nil {
			return err
		}

		b.docs, b.bytes = b.docs+1, b.bytes+int64(len(text))
	}

	b.texts, b.picks = nil, nil

	return nil
}

// Collect writes the tokens of the parts in the order of the file, and a progress line for
// each ProgressDocs documents.
//
// Benchmark: BenchmarkFileJob.
//
// Revisions:
//   - 2026-12-30 15:01: initial creation
func (j FileJob) Collect(outs []chan Batch) (Counts, error) {
	var (
		c     Counts
		next  = int64(ProgressDocs)
		rows  = j.file.NumRows()
		start = time.Now()
	)

	for i := 0; ; i++ {
		b, ok := <-outs[i%len(outs)]
		if !ok {
			return c, nil // no part i: the file is complete
		}

		if b.err != nil {
			return c, b.err
		}

		if _, err := j.train.Write(b.train); err != nil {
			return c, fmt.Errorf("write train.bin: %w", err)
		}

		if _, err := j.val.Write(b.val); err != nil {
			return c, fmt.Errorf("write val.bin: %w", err)
		}

		c.docs, c.bytes = c.docs+b.docs, c.bytes+b.bytes
		c.train, c.val = c.train+int64(
			len(b.train)/TokenBytes,
		), c.val+int64(
			len(b.val)/TokenBytes,
		)

		if c.docs >= next {
			next += ProgressDocs

			_, _ = fmt.Fprintf(
				j.work.opt.log,
				"file %d: %d of %d documents, %.1f MB/s\n",
				j.index,
				c.docs,
				rows,
				Speed(c.bytes, time.Since(start)),
			)
		}
	}
}

// Speed gives the speed in MB/s.
//
// Revisions:
//   - 2026-12-30 15:01: initial creation
func Speed(n int64, d time.Duration) float64 {
	return float64(n) / MegaByte / max(d, time.Millisecond).Seconds()
}
