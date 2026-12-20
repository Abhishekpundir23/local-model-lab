package main

import (
	"archive/tar"
	"archive/zip"
	"bytes"
	"compress/gzip"
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"sync/atomic"
	"testing"
	"time"
)

func sampleAsset(url string, data []byte) Asset {
	return Asset{Filename: "model.gguf", URL: url, Bytes: int64(len(data)), SHA256: fmt.Sprintf("%x", sha256.Sum256(data))}
}

func TestAssetAutomaticResume(t *testing.T) {
	var requests atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch requests.Add(1) {
		case 1:
			w.Header().Set("Content-Length", "6")
			fmt.Fprint(w, "abc") // Premature EOF after three bytes.
		case 2:
			if got := r.Header.Get("Range"); got != "bytes=3-" {
				t.Errorf("unexpected resume range %q", got)
			}
			w.Header().Set("Content-Range", "bytes 3-5/6")
			w.WriteHeader(http.StatusPartialContent)
			fmt.Fprint(w, "def")
		default:
			t.Error("unexpected extra request")
			w.WriteHeader(http.StatusForbidden)
		}
	}))
	defer server.Close()
	cache, asset := t.TempDir(), sampleAsset(server.URL, []byte("abcdef"))
	got, err := fetchAsset(context.Background(), cache, asset, false, nil)
	if err != nil {
		t.Fatalf("failed after %d request(s): %v", requests.Load(), err)
	}
	if data, err := os.ReadFile(got); err != nil || string(data) != "abcdef" {
		t.Fatalf("saved %q: %v", data, err)
	}
	if offline, err := fetchAsset(context.Background(), cache, asset, true, nil); err != nil || offline != got || requests.Load() != 2 {
		t.Fatalf("offline reuse after %d request(s): %v", requests.Load(), err)
	}
}

func TestAssetAutomaticResumeAcrossChunks(t *testing.T) {
	data := make([]byte, assetChunk+10)
	copy(data, "abcd")
	data[assetChunk+9] = 42
	var requests atomic.Int32
	ranges := []string{"bytes=0-33554431", "bytes=4-33554435", "bytes=33554436-33554441"}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		i := int(requests.Add(1)) - 1
		if got := r.Header.Get("Range"); i >= len(ranges) || got != ranges[i] {
			t.Errorf("request %d: unexpected range %q", i, got)
			w.WriteHeader(http.StatusBadRequest)
			return
		}
		if i == 0 {
			w.Header().Set("Content-Length", "33554432")
			w.Header().Set("Content-Range", "bytes 0-33554431/33554442")
			w.WriteHeader(http.StatusPartialContent)
			w.Write(data[:4])
			return
		}
		http.ServeContent(w, r, "model.gguf", time.Time{}, bytes.NewReader(data))
	}))
	defer server.Close()
	_, err := fetchAsset(context.Background(), t.TempDir(), sampleAsset(server.URL, data), false, nil)
	if err != nil || int(requests.Load()) != len(ranges) {
		t.Fatalf("chunked resume after %d requests: %v", requests.Load(), err)
	}
}

func TestAssetAutomaticResumeFailures(t *testing.T) {
	for _, tc := range []struct {
		name     string
		requests int32
		saved    string
	}{
		{"no-progress", 1, ""},
		{"cancel", 1, "a"},
		{"repeated-eof", 3, "abc"},
		{"ignored-range", 2, "a"},
		{"bad-range", 2, "a"},
		{"bad-length", 2, "a"},
		{"corrupt", 2, ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var requests atomic.Int32
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				i := requests.Add(1) - 1
				if i >= tc.requests {
					t.Error("exceeded request budget")
					w.WriteHeader(http.StatusBadRequest)
					return
				}
				w.Header().Set("Content-Length", fmt.Sprint(6-i))
				if i == 0 {
					if tc.name != "no-progress" {
						fmt.Fprint(w, "a")
					}
					return
				}
				if got := r.Header.Get("Range"); got != fmt.Sprintf("bytes=%d-", i) {
					t.Errorf("unexpected resume range %q", got)
				}
				w.Header().Set("Content-Range", fmt.Sprintf("bytes %d-5/6", i))
				body := "bcdef"
				switch tc.name {
				case "repeated-eof":
					body = "abcdef"[i : i+1]
				case "ignored-range":
					w.Header().Del("Content-Range")
					w.Header().Set("Content-Length", "6")
					fmt.Fprint(w, "abcdef")
					return
				case "bad-range":
					w.Header().Set("Content-Range", "bytes 0-4/6")
				case "bad-length":
					w.Header().Set("Content-Length", "4")
					body = "bcde"
				case "corrupt":
					body = "12345"
				}
				w.WriteHeader(http.StatusPartialContent)
				fmt.Fprint(w, body)
			}))
			defer server.Close()
			cache, asset := t.TempDir(), sampleAsset(server.URL, []byte("abcdef"))
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			_, err := fetchAsset(ctx, cache, asset, false, func(stage string, done, total int64) {
				if tc.name == "cancel" && stage == "download" && done == 1 {
					cancel()
				}
			})
			if err == nil || requests.Load() != tc.requests {
				t.Fatalf("unexpected result after %d requests: %v", requests.Load(), err)
			}
			if tc.name == "cancel" && !errors.Is(err, context.Canceled) {
				t.Fatalf("cancellation: %v", err)
			}
			if tc.name == "repeated-eof" && !errors.Is(err, io.ErrUnexpectedEOF) {
				t.Fatalf("unexpected repeated failure: %v", err)
			}
			path := filepath.Join(cache, asset.Filename)
			if _, err := os.Stat(path); !os.IsNotExist(err) {
				t.Error("promoted an unverified download")
			}
			saved, err := os.ReadFile(path + ".part")
			if tc.name == "corrupt" {
				if !os.IsNotExist(err) {
					t.Error("retained corrupted data")
				}
			} else if err != nil || string(saved) != tc.saved {
				t.Fatalf("partial file %q, expected %q: %v", saved, tc.saved, err)
			}
		})
	}
}

func TestResumeVerificationOffline(t *testing.T) {
	data := []byte("download complete but interrupted during verification")
	cache, asset := t.TempDir(), sampleAsset("", data)
	target := filepath.Join(cache, asset.Filename)
	if err := os.WriteFile(target+".part", data, 0600); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	_, err := fetchAsset(ctx, cache, asset, true, func(stage string, done, total int64) {
		if stage != "verify" {
			t.Errorf("unexpected offline operation %q", stage)
		}
		cancel()
	})
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("expected cancellation, got %v", err)
	}
	if _, err := os.Stat(target); !os.IsNotExist(err) {
		t.Fatal("promoted unverified asset")
	}
	if got, err := fetchAsset(context.Background(), cache, asset, true, nil); err != nil || got != target {
		t.Fatalf("offline recovery: %q %v", got, err)
	}
}

func TestAssetCancelAndResume(t *testing.T) {
	// A real request boundary, with no external network or model required.
	data := make([]byte, assetChunk+1)
	data[assetChunk] = 42
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.Header.Get("Range") {
		case "bytes=0-33554431", "bytes=33554432-33554432":
		default:
			t.Errorf("unexpected range %q", r.Header.Get("Range"))
		}
		http.ServeContent(w, r, "model.gguf", time.Time{}, bytes.NewReader(data))
	}))
	defer server.Close()
	cache, asset := t.TempDir(), sampleAsset(server.URL, data)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	_, err := fetchAsset(ctx, cache, asset, false, func(stage string, done, total int64) {
		if stage == "download" && done == assetChunk && total == asset.Bytes {
			cancel()
		}
	})
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("expected cancellation, got %v", err)
	}
	path := filepath.Join(cache, asset.Filename)
	if info, err := os.Stat(path + ".part"); err != nil || info.Size() != assetChunk {
		t.Fatalf("missing partial: %v %v", info, err)
	}
	if _, err := fetchAsset(context.Background(), cache, asset, true, nil); err == nil {
		t.Fatal("accepted partial in offline mode")
	}
	var verified bool
	got, err := fetchAsset(context.Background(), cache, asset, false, func(stage string, done, total int64) {
		if stage == "verify" && done == asset.Bytes {
			verified = true
		}
	})
	if err != nil || got != path || !verified {
		t.Fatalf("resume: %q %v, verified=%t", got, err, verified)
	}
	if _, err := os.Stat(path + ".part"); !os.IsNotExist(err) {
		t.Fatal("left .part after verification")
	}
}

func TestAssetRangeAndIntegrity(t *testing.T) {
	for _, tc := range []struct {
		name, body string
		ok         bool
	}{
		{"bad-range", "def", false},
		{"corrupt", "123456", false},
		{"full", "abcdef", true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.Header.Get("Range") != "bytes=3-" {
					t.Error("missing range request")
				}
				if tc.name == "bad-range" {
					w.Header().Set("Content-Range", "bytes 2-4/6")
					w.WriteHeader(206)
				}
				fmt.Fprint(w, tc.body)
			}))
			defer srv.Close()
			cache, asset := t.TempDir(), sampleAsset(srv.URL, []byte("abcdef"))
			path := filepath.Join(cache, asset.Filename)
			if err := os.WriteFile(path+".part", []byte("abc"), 0600); err != nil {
				t.Fatal(err)
			}
			_, err := fetchAsset(context.Background(), cache, asset, false, nil)
			if (err == nil) != tc.ok {
				t.Fatalf("unexpected result: %v", err)
			}
			if !tc.ok {
				if _, err := os.Stat(path); !os.IsNotExist(err) {
					t.Error("promoted invalid content")
				}
				rest, err := os.ReadFile(path + ".part")
				if tc.name == "bad-range" && string(rest) != "abc" {
					t.Error("clobbered partial")
				}
				if tc.name == "corrupt" && !os.IsNotExist(err) {
					t.Error("kept corrupt partial")
				}
				return
			}
			if _, err := fetchAsset(context.Background(), cache, asset, true, nil); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(path, []byte("wrong!"), 0600); err != nil {
				t.Fatal(err)
			}
			if _, err := fetchAsset(context.Background(), cache, asset, true, nil); err == nil {
				t.Fatal("accepted altered cache hit")
			}
			if data, err := os.ReadFile(path); err != nil || string(data) != "wrong!" {
				t.Error("removed existing file")
			}
		})
	}
}

func makeRuntimeTar(t *testing.T, members ...tar.Header) string {
	t.Helper()
	var buf bytes.Buffer
	gz := gzip.NewWriter(&buf)
	tw := tar.NewWriter(gz)
	for _, m := range members {
		if err := tw.WriteHeader(&m); err != nil {
			t.Fatal(err)
		}
	}
	if err := tw.Close(); err != nil {
		t.Fatal(err)
	}
	if err := gz.Close(); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "runtime.tar.gz")
	if err := os.WriteFile(path, buf.Bytes(), 0600); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestRuntimeTar(t *testing.T) {
	binary := tar.Header{Name: "bin/llama-server", Typeflag: tar.TypeReg}
	if runtime.GOOS != "windows" {
		archive := makeRuntimeTar(t, binary,
			tar.Header{Name: "bin/lib.so", Typeflag: tar.TypeSymlink, Linkname: "lib.so.1"},
			tar.Header{Name: "bin/lib.so.1", Typeflag: tar.TypeSymlink, Linkname: "lib.so.1.2"},
			tar.Header{Name: "bin/lib.so.1.2", Typeflag: tar.TypeReg})
		got, err := extractRuntime(archive, t.TempDir())
		if err != nil || !filepath.IsAbs(got) {
			t.Fatalf("extract: %q %v", got, err)
		}
		if info, err := os.Stat(got); err != nil || info.Mode()&0100 == 0 {
			t.Fatal("server not executable")
		}
		if _, err := os.Stat(filepath.Join(filepath.Dir(got), "lib.so")); err != nil {
			t.Fatal(err)
		}
	}
	for _, bad := range []tar.Header{
		{Name: "../outside", Typeflag: tar.TypeReg},
		{Name: "C:/unsafe", Typeflag: tar.TypeReg},
		{Name: "bin/lib.so", Typeflag: tar.TypeSymlink, Linkname: "../evil.so"},
		{Name: "bin/lib.so", Typeflag: tar.TypeSymlink, Linkname: "lib.so"},
		{Name: "bin/lib.so", Typeflag: tar.TypeLink, Linkname: "bin/llama-server"},
		{Name: "other/llama-server.exe", Typeflag: tar.TypeReg},
	} {
		if _, err := extractRuntime(makeRuntimeTar(t, binary, bad), t.TempDir()); err == nil {
			t.Errorf("accepted %+v", bad)
		}
	}
	a := runtimeArchive{root: t.TempDir(), remaining: runtimeLimit}
	if err := a.member("bin/large", 0, runtimeLimit+1, "", nil); err == nil {
		t.Error("accepted oversized extraction")
	}
}

func TestRuntimeZip(t *testing.T) {
	for _, name := range []string{"bin/llama-server.exe", "../llama-server.exe", "bin/other.exe"} {
		var buf bytes.Buffer
		z := zip.NewWriter(&buf)
		if _, err := z.Create(name); err != nil {
			t.Fatal(err)
		}
		if err := z.Close(); err != nil {
			t.Fatal(err)
		}
		path := filepath.Join(t.TempDir(), "runtime.zip")
		if err := os.WriteFile(path, buf.Bytes(), 0600); err != nil {
			t.Fatal(err)
		}
		got, err := extractRuntime(path, t.TempDir())
		if (err == nil) != (name == "bin/llama-server.exe") {
			t.Errorf("%q: %q %v", name, got, err)
		}
	}
}

func TestCachedRuntime(t *testing.T) {
	cache := os.Getenv("LAB_RUNTIME_TEST_CACHE")
	if cache == "" {
		t.Skip("set LAB_RUNTIME_TEST_CACHE to an offline directory containing pinned runtime archives")
	}
	found := false
	for platform, asset := range catalog.Runtimes {
		if runtime.GOOS == "windows" && filepath.Ext(asset.Filename) != ".zip" {
			continue // Unix archives need native symbolic links.
		}
		if _, err := os.Stat(filepath.Join(cache, asset.Filename)); os.IsNotExist(err) {
			continue
		}
		found = true
		t.Run(platform, func(t *testing.T) {
			path, err := fetchAsset(context.Background(), cache, asset, true, nil)
			if err != nil {
				t.Fatal(err)
			}
			if _, err := extractRuntime(path, t.TempDir()); err != nil {
				t.Fatal(err)
			}
		})
	}
	if !found {
		t.Fatal("no matching runtime archives found")
	}
}
