package main

import (
	"os"
	"path/filepath"
	"runtime"
	"testing"
)

func TestHardwareHost(t *testing.T) {
	root := t.TempDir()
	cache := filepath.Join(root, "new", "models")
	if existingDirectory(cache) != root {
		t.Fatal("did not find nearest existing cache ancestor")
	}
	h := detectHardware(cache)
	t.Logf("%+v", h)
	if h.System != runtime.GOOS || h.Machine != runtime.GOARCH || h.CPUName == "" ||
		h.LogicalCPUs < 1 || h.LogicalCPUs > runtime.NumCPU() {
		t.Fatal("invalid CPU or OS detection")
	}
	if h.TotalRAM < 0 || h.AvailableRAM < 0 || h.AvailableRAM > h.TotalRAM || h.FreeDisk < 0 {
		t.Fatal("invalid resource estimate")
	}
	if (h.AvailableRAM == 0 || h.FreeDisk == 0) && len(h.Notes) == 0 {
		t.Fatal("missing explanation for unknown resource budget")
	}
	if _, err := os.Stat(filepath.Dir(cache)); !os.IsNotExist(err) {
		t.Fatal("hardware detection created a directory")
	}
}

func TestHardwareCacheInFile(t *testing.T) {
	path := filepath.Join(t.TempDir(), "file")
	if err := os.WriteFile(path, nil, 0600); err != nil {
		t.Fatal(err)
	}
	if existingDirectory(path) != "" || existingDirectory("") != "" {
		t.Fatal("invalid cache location should have unknown disk budget")
	}
}
