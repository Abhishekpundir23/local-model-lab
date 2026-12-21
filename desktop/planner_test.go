package main

import (
	"fmt"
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

// The trial does not cover extra threads, other platforms, or the 4B model.
func TestRepackSelection(t *testing.T) {
	cache := t.TempDir()
	for _, s := range []struct {
		system, machine string
		cpu             int
		total           int64
		want            bool
	}{
		{"linux", "amd64", 1, 8 * gib, true},
		{"linux", "amd64", 1, 7 * gib, true},
		{"linux", "amd64", 1, 7*gib - 1, false},
		{"linux", "amd64", 1, 8*gib + 1, false},
		{"linux", "amd64", 2, 8 * gib, false},
		{"linux", "amd64", 4, 16 * gib, false},
		{"windows", "amd64", 1, 8 * gib, false},
		{"darwin", "amd64", 1, 8 * gib, false},
		{"darwin", "arm64", 1, 8 * gib, false},
	} {
		h := typical()
		h.System, h.Machine, h.LogicalCPUs, h.TotalRAM = s.system, s.machine, s.cpu, s.total
		h.AvailableRAM = 6 * gib
		p := recommend(h, cache, false)
		if p.NoRepack != s.want {
			t.Fatalf("%+v got %+v", s, p)
		}
		if p.Model == "" {
			continue
		}
		if s.want && (p.Model != "qwen-2b" || p.Threads != 1 || p.Context != 1024 || p.Batch != 128) {
			t.Fatal("untested configuration", p)
		}
		args := serverArgs(p, "model", "5000", "key")
		got := strings.Count(" "+strings.Join(args, " ")+" ", " --no-repack ")
		if (got == 1) != s.want || got > 1 {
			t.Errorf("%+v got %v", s, args)
		}
	}
}

// Synthetic resource snapshots on the two sides of asset verification.
// The final check may resize execution but cannot switch the approved model.
func TestLaunchPlan(t *testing.T) {
	cache := t.TempDir()
	small := typical()
	small.TotalRAM, small.AvailableRAM = 8*gib, 6*gib
	single := small
	single.LogicalCPUs = 1
	for _, tc := range []struct {
		name                    string
		before                  Hardware
		cpus                    int
		available               int64
		threads, context, batch int
		noRepack                bool
	}{
		{"unchanged-2b", small, 4, 6 * gib, 3, 2048, 256, false},
		{"unchanged-4b", typical(), 4, 10 * gib, 3, 2048, 256, false},
		{"ram-only", small, 4, 4 * gib, 3, 1024, 128, false},
		{"cpu-only", small, 1, 6 * gib, 1, 1024, 128, true},
		{"combined", small, 1, 4 * gib, 1, 1024, 128, true},
		{"cpu-recovered", single, 4, 6 * gib, 3, 2048, 256, false},
		{"4b-fewer-cpus", typical(), 2, 6 * gib, 2, 2048, 256, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			initial := recommend(tc.before, cache, false)
			after := tc.before
			after.LogicalCPUs, after.AvailableRAM = tc.cpus, tc.available
			p, err := launchPlan(initial, after)
			if err != nil {
				t.Fatal(err)
			}
			args := " " + strings.Join(serverArgs(p, "model", "5000", "key"), " ") + " "
			t.Logf("%s threads=%d context=%d batch=%d noRepack=%t", p.Model, p.Threads, p.Context, p.Batch, p.NoRepack)
			if p.Model == "" || p.Model != initial.Model || p.Name != initial.Name || p.Offline != initial.Offline ||
				p.Hardware.LogicalCPUs != tc.cpus || p.Hardware.AvailableRAM != tc.available ||
				p.Threads != tc.threads || p.Context != tc.context || p.Batch != tc.batch || p.NoRepack != tc.noRepack {
				t.Error("launch settings do not match the final snapshot")
			}
			for flag, n := range map[string]int{"--threads": tc.threads, "--threads-batch": tc.threads, "--ctx-size": tc.context, "--ubatch-size": tc.batch} {
				if !strings.Contains(args, fmt.Sprintf(" %s %d ", flag, n)) {
					t.Errorf("expected %s %d", flag, n)
				}
			}
			if strings.Contains(args, " --no-repack ") != tc.noRepack {
				t.Errorf("expected no-repack=%t", tc.noRepack)
			}
		})
	}
}

func TestLaunchPlanBlocks(t *testing.T) {
	cache := t.TempDir()
	for _, tc := range []struct {
		name             string
		total, available int64
		cpus             int
		disk             int64
	}{
		{"no-cpus", 8, 6, 0, diskReserve},
		{"ram-floor", 8, 3, 4, diskReserve},
		{"disk-floor", 8, 6, 4, diskReserve - 1},
		{"4b-memory", 16, 5, 4, diskReserve},
		{"4b-cpu", 16, 8, 1, diskReserve},
	} {
		t.Run(tc.name, func(t *testing.T) {
			h := typical()
			h.TotalRAM, h.AvailableRAM = tc.total*gib, 6*gib
			initial := recommend(h, cache, false)
			h.AvailableRAM, h.LogicalCPUs, h.FreeDisk = tc.available*gib, tc.cpus, tc.disk
			if p, err := launchPlan(initial, h); err == nil || p.Model != "" {
				t.Fatalf("unsafe launch accepted for %s", p.Model)
			}
		})
	}
}

func TestLaunchPlanKeepsApproved2B(t *testing.T) {
	h := typical()
	h.LogicalCPUs = 1
	p := recommend(h, t.TempDir(), false)
	// Simulate a verified local copy. A fresh recommendation could choose 4B.
	p.Offline, p.Download = true, 0
	after := typical()
	after.FreeDisk = diskReserve
	got, err := launchPlan(p, after)
	if err != nil || got.Model != "qwen-2b" || !got.Offline || got.Download != 0 || got.Threads != 3 || got.Hardware.FreeDisk != diskReserve {
		t.Fatalf("approved offline model was lost or failed to resize: %+v, %v", got, err)
	}
}
