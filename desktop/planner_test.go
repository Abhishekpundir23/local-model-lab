package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func typical() Hardware {
	return Hardware{System: "linux", Machine: "amd64", TotalRAM: 16 * gib, AvailableRAM: 10 * gib, LogicalCPUs: 4, FreeDisk: 20 * gib}
}

func TestHardwarePolicy(t *testing.T) {
	cache := filepath.Join(t.TempDir(), "not-created")
	for _, s := range []struct {
		ram, free, disk int64
		cpu             int
		model           string
		threads, ctx    int
	}{
		{16, 9, 10, 8, "qwen-4b", 4, 2048}, {16, 6, 10, 4, "qwen-4b", 3, 2048},
		{8, 6, 10, 2, "qwen-2b", 2, 2048}, {8, 4, 10, 8, "qwen-2b", 4, 1024},
		{16, 8, 10, 1, "qwen-2b", 1, 1024}, {16, 9, 3, 4, "qwen-2b", 3, 2048},
		{16, 3, 10, 4, "", 0, 0}, {4, 4, 20, 4, "", 0, 0}, {16, 12, 1, 4, "", 0, 0},
		{16, 12, 0, 4, "", 0, 0}, {16, 12, 20, 0, "", 0, 0}, {16, 0, 10, 4, "", 0, 0},
	} {
		h := typical()
		h.TotalRAM, h.AvailableRAM, h.FreeDisk, h.LogicalCPUs = s.ram*gib, s.free*gib, s.disk*gib, s.cpu
		p := recommend(h, cache, false)
		if p.Model != s.model || p.Threads != s.threads || p.Context != s.ctx || p.Reason == "" {
			t.Errorf("%+v got %+v", s, p)
		}
	}
	h := typical()
	h.Machine = "unsupported"
	if recommend(h, cache, false).Model != "" {
		t.Fatal("unavailable runtime")
	}
	if _, err := os.Stat(cache); !os.IsNotExist(err) {
		t.Fatal("side effect during planning")
	}
}

func TestReuseAndOffline(t *testing.T) {
	cache := t.TempDir()
	h := typical()
	small := catalog.Models["qwen-2b"]
	fake := func(a Asset, suffix string, size int64) {
		t.Helper()
		f, err := os.Create(filepath.Join(cache, a.Filename+suffix))
		if err != nil {
			t.Fatal(err)
		}
		defer f.Close()
		if err = f.Truncate(size); err != nil {
			t.Fatal(err)
		}
	}
	if p := recommend(h, cache, true); p.Model != "" || !strings.Contains(p.Reason, "Offline") {
		t.Fatal(p)
	}
	fake(small, "", small.Bytes)
	if p := recommend(h, cache, false); p.Model != "qwen-2b" || p.Download != runtimeFor(h).Bytes {
		t.Fatal(p)
	}
	if p := recommend(h, cache, true); p.Model != "" {
		t.Fatal(p)
	}
	r := runtimeFor(h)
	fake(r, ".part", r.Bytes-71)
	if p := recommend(h, cache, false); p.Download != 71 {
		t.Fatal(p)
	}
	fake(r, ".part", r.Bytes)
	if p := recommend(h, cache, true); p.Model != "qwen-2b" || p.Download != 0 {
		t.Fatal(p)
	}
	h.FreeDisk = diskReserve - 1
	if p := recommend(h, cache, true); p.Model != "" {
		t.Fatal(p)
	}
}
