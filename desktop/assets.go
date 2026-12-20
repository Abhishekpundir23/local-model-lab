package main

import (
	"archive/tar"
	"archive/zip"
	"compress/gzip"
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"
)

// Both fresh downloads and cache hits are verified against the embedded manifest.
// A cancelled transfer leaves the .part compatible with the Python launcher.
func fetchAsset(ctx context.Context, cache string, asset Asset, offline bool, progress func(string, int64, int64)) (string, error) {
	if !assetBasename(asset.Filename) || asset.Bytes <= 0 {
		return "", errors.New("invalid asset manifest entry")
	}
	if err := os.MkdirAll(cache, 0700); err != nil {
		return "", err
	}
	target := filepath.Join(cache, asset.Filename)
	source := target
	info, err := os.Lstat(target)
	if os.IsNotExist(err) {
		source = target + ".part"
		info, err = os.Lstat(source)
		if os.IsNotExist(err) {
			err = nil
		}
	}
	if err != nil {
		return "", err
	}
	var size int64
	if info != nil {
		if !info.Mode().IsRegular() {
			return "", fmt.Errorf("expected a regular file at %s", source)
		}
		size = info.Size()
	}
	if size > asset.Bytes || (source == target && size != asset.Bytes) {
		return "", fmt.Errorf("unexpected size for %s, move it aside and retry", source)
	}
	if size < asset.Bytes {
		if offline {
			return "", fmt.Errorf("offline mode needs %s, connect once or copy the verified file into the cache", target)
		}
		if err := downloadAsset(ctx, source, asset, size, progress); err != nil {
			return "", fmt.Errorf("download %s: %w", asset.Filename, err)
		}
	}

	f, err := os.Open(source)
	if err != nil {
		return "", err
	}
	hash := sha256.New()
	err = transferAsset(ctx, hash, f, 0, asset.Bytes, asset.Bytes, "verify", progress)
	f.Close()
	if err != nil {
		return "", fmt.Errorf("verify %s: %w", asset.Filename, err)
	}
	if !strings.EqualFold(fmt.Sprintf("%x", hash.Sum(nil)), asset.SHA256) {
		if source != target && os.Remove(source) == nil {
			return "", fmt.Errorf("SHA-256 mismatch for %s, discarded failed download", asset.Filename)
		}
		return "", fmt.Errorf("SHA-256 mismatch for %s, move it aside and retry", source)
	}
	if source != target {
		if err := os.Rename(source, target); err != nil {
			return "", err
		}
	}
	return target, nil
}

func downloadAsset(ctx context.Context, partial string, asset Asset, offset int64, progress func(string, int64, int64)) error {
	// Restart the idle deadline on progress, even on very slow connections.
	requestCtx, cancel := context.WithCancel(ctx)
	defer cancel()
	const idle = 2 * time.Minute
	timer := time.AfterFunc(idle, cancel)
	defer timer.Stop()
	notify := func(stage string, done, total int64) {
		timer.Reset(idle)
		if progress != nil {
			progress(stage, done, total)
		}
	}
	// Bound automatic retries across the entire asset, even for chunked models.
	const maxResumes = 2
	resumes := 0
	for offset < asset.Bytes {
		next, err := downloadRange(requestCtx, partial, asset, offset, resumes > 0, notify)
		if err != nil {
			if ctx.Err() == nil && requestCtx.Err() != nil {
				return errors.New("download stalled, retry to resume")
			}
			if !errors.Is(err, io.ErrUnexpectedEOF) || next <= offset || resumes >= maxResumes {
				return err
			}
			notify("download", next, asset.Bytes)
			select {
			case <-requestCtx.Done():
				return requestCtx.Err()
			case <-time.After(250 * time.Millisecond << resumes):
			}
			resumes++
		}
		offset = next
	}
	return nil
}

const assetChunk = 32 << 20

func downloadRange(ctx context.Context, partial string, asset Asset, offset int64, requireRange bool, progress func(string, int64, int64)) (int64, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, asset.URL, nil)
	if err != nil {
		return 0, err
	}
	req.Header.Set("Accept-Encoding", "identity")
	end := asset.Bytes
	if asset.Bytes > assetChunk {
		end = min(asset.Bytes, offset+assetChunk)
		req.Header.Set("Range", fmt.Sprintf("bytes=%d-%d", offset, end-1))
	} else if offset > 0 {
		req.Header.Set("Range", fmt.Sprintf("bytes=%d-", offset))
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return 0, err
	}
	defer resp.Body.Close()
	switch resp.StatusCode {
	case http.StatusPartialContent:
		want := fmt.Sprintf("bytes %d-%d/%d", offset, end-1, asset.Bytes)
		if resp.Header.Get("Content-Range") != want {
			return 0, errors.New("server returned an unexpected byte range")
		}
	case http.StatusOK:
		if requireRange {
			return 0, errors.New("server ignored automatic resume, partial download saved")
		}
		offset, end = 0, asset.Bytes // A server ignoring Range sent a full replacement.
	default:
		return 0, fmt.Errorf("unexpected HTTP status %d", resp.StatusCode)
	}
	if resp.ContentLength >= 0 && resp.ContentLength != end-offset {
		return 0, errors.New("server returned an unexpected content length")
	}
	flags := os.O_WRONLY
	if offset == 0 {
		flags |= os.O_CREATE | os.O_TRUNC
	} else {
		info, err := os.Lstat(partial)
		if err != nil || !info.Mode().IsRegular() || info.Size() != offset {
			return 0, errors.New("partial download changed, rescan before retrying")
		}
		flags |= os.O_APPEND
	}
	f, err := os.OpenFile(partial, flags, 0600)
	if err != nil {
		return 0, err
	}
	err = transferAsset(ctx, f, resp.Body, offset, end, asset.Bytes, "download", progress)
	if closeErr := f.Close(); closeErr != nil {
		return 0, closeErr
	}
	if err != nil {
		// Only an interrupted response body with saved progress can resume.
		// Never retry metadata, open, or close errors as a partial transfer.
		var saved int64
		if errors.Is(err, io.ErrUnexpectedEOF) {
			if info, statErr := os.Lstat(partial); statErr == nil && info.Mode().IsRegular() && info.Size() < end {
				saved = info.Size()
			}
		}
		return saved, fmt.Errorf("%w (retry to resume)", err)
	}
	return end, nil
}

// Bound memory, bytes written and UI update rate regardless of model size.
func transferAsset(ctx context.Context, dst io.Writer, src io.Reader, done, end, total int64, stage string, progress func(string, int64, int64)) error {
	buf := make([]byte, 1<<20)
	var last time.Time
	for {
		if progress != nil && (done == end || time.Since(last) >= 100*time.Millisecond) {
			progress(stage, done, total)
			last = time.Now()
		}
		if err := ctx.Err(); err != nil {
			return err
		}
		n, err := src.Read(buf)
		if int64(n) > end-done {
			return errors.New("exceeded expected byte count")
		}
		if n != 0 {
			if _, writeErr := dst.Write(buf[:n]); writeErr != nil {
				return writeErr
			}
			done += int64(n)
		}
		if err == io.EOF {
			if done != end {
				return io.ErrUnexpectedEOF
			}
			if progress != nil && n > 0 {
				progress(stage, done, total)
			}
			return ctx.Err()
		}
		if err != nil {
			return err
		}
	}
}

func assetBasename(s string) bool {
	return s != "." && fs.ValidPath(s) && !strings.ContainsAny(s, "/\\:\x00") && filepath.IsLocal(s)
}

const runtimeLimit = 384 << 20

type runtimeArchive struct {
	root, server string
	remaining    uint64
	links        map[string]string
}

// The caller owns an empty private staging directory and removes it on exit.
// Never create aliases before the last regular file has been written.
func extractRuntime(archive, dir string) (string, error) {
	root, err := filepath.Abs(dir)
	if err != nil {
		return "", err
	}
	if info, err := os.Lstat(root); err != nil || !info.IsDir() {
		return "", fmt.Errorf("expected a fresh runtime directory at %s", root)
	}
	entries, err := os.ReadDir(root)
	if err != nil {
		return "", err
	}
	if len(entries) != 0 {
		return "", errors.New("runtime directory must be empty")
	}
	a := runtimeArchive{root: root, remaining: runtimeLimit, links: make(map[string]string)}
	if strings.HasSuffix(archive, ".zip") {
		err = a.unzip(archive)
	} else {
		err = a.untar(archive)
	}
	if err != nil {
		return "", err
	}
	if a.server == "" {
		return "", errors.New("missing llama-server in runtime archive")
	}
	for name, target := range a.links {
		if err := os.Symlink(target, name); err != nil {
			return "", err
		}
	}
	// Upstream uses versioned alias chains such as libggml.so -> .so.1 -> .so.1.1.1.
	for name := range a.links {
		if info, err := os.Stat(name); err != nil || !info.Mode().IsRegular() {
			return "", fmt.Errorf("broken runtime library alias %s", name)
		}
	}
	return a.server, nil
}

func (a *runtimeArchive) member(name string, mode fs.FileMode, size uint64, link string, src io.Reader) error {
	if mode.IsDir() && name == "./" {
		return nil
	}
	name = strings.TrimSuffix(strings.TrimPrefix(name, "./"), "/")
	if !fs.ValidPath(name) || strings.ContainsAny(name, "\\:\x00") || !filepath.IsLocal(name) {
		return fmt.Errorf("unsafe runtime path %q", name)
	}
	if mode.IsDir() {
		return nil
	}
	path := filepath.Join(a.root, filepath.FromSlash(name))
	if err := os.MkdirAll(filepath.Dir(path), 0700); err != nil {
		return err
	}
	if mode&os.ModeSymlink != 0 {
		library := func(s string) bool {
			return strings.Contains(s, ".so") || strings.HasSuffix(s, ".dylib")
		}
		if !assetBasename(link) || !library(link) || !library(filepath.Base(path)) || a.links[path] != "" {
			return fmt.Errorf("unsafe library alias %q", name)
		}
		a.links[path] = link
		return nil
	}
	if !mode.IsRegular() || size > a.remaining {
		return fmt.Errorf("invalid or oversized runtime member %q", name)
	}
	a.remaining -= size
	perm := os.FileMode(0600)
	if base := filepath.Base(path); base == "llama-server" || base == "llama-server.exe" {
		if a.server != "" {
			return errors.New("multiple llama-server binaries in runtime archive")
		}
		a.server = path
		perm = 0700
	} else if mode&0111 != 0 {
		perm = 0700
	}
	out, err := os.OpenFile(path, os.O_CREATE|os.O_EXCL|os.O_WRONLY, perm)
	if err != nil {
		return err
	}
	// Both standard archive readers enforce the member's advertised size.
	n, err := io.Copy(out, src)
	closeErr := out.Close()
	if err != nil {
		return err
	}
	if uint64(n) != size {
		return io.ErrUnexpectedEOF
	}
	return closeErr
}

func (a *runtimeArchive) unzip(archive string) error {
	z, err := zip.OpenReader(archive)
	if err != nil {
		return err
	}
	defer z.Close()
	for _, file := range z.File {
		src, err := file.Open()
		if err != nil {
			return err
		}
		err = a.member(file.Name, file.Mode(), file.UncompressedSize64, "", src)
		src.Close()
		if err != nil {
			return err
		}
	}
	return nil
}

func (a *runtimeArchive) untar(archive string) error {
	file, err := os.Open(archive)
	if err != nil {
		return err
	}
	defer file.Close()
	gz, err := gzip.NewReader(file)
	if err != nil {
		return err
	}
	defer gz.Close()
	// Bound TAR metadata and padding too. Verify the gzip trailer even when
	// the TAR end marker arrives before the last compressed block.
	limited := &io.LimitedReader{R: gz, N: runtimeLimit + 1}
	reader := tar.NewReader(limited)
	for {
		h, err := reader.Next()
		if err == io.EOF {
			_, err = io.Copy(io.Discard, limited)
			if limited.N == 0 {
				return errors.New("runtime archive exceeds 384 MiB")
			}
			return err
		}
		if err != nil {
			return err
		}
		switch h.Typeflag {
		case tar.TypeDir, tar.TypeReg, tar.TypeSymlink:
			if err := a.member(h.Name, h.FileInfo().Mode(), uint64(h.Size), h.Linkname, reader); err != nil {
				return err
			}
		default:
			return fmt.Errorf("unexpected TAR member %q", h.Name)
		}
	}
}
