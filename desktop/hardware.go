package main

import (
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
)

// Hardware is a point-in-time estimate. Nonpositive byte counts leave no
// verified budget. AvailableRAM excludes swap and can change after detection.
type Hardware struct {
	System       string   `json:"system"`
	Machine      string   `json:"machine"`
	CPUName      string   `json:"cpuName"`
	LogicalCPUs  int      `json:"logicalCPUs"`
	TotalRAM     int64    `json:"totalRAM"`
	AvailableRAM int64    `json:"availableRAM"`
	FreeDisk     int64    `json:"freeDisk"`
	Notes        []string `json:"notes"`
}

func detectHardware(cache string) Hardware {
	h := Hardware{
		System: runtime.GOOS, Machine: runtime.GOARCH, CPUName: runtime.GOARCH,
		LogicalCPUs: runtime.NumCPU(), Notes: []string{},
	}
	probeHardware(&h)
	h.AvailableRAM = min(h.AvailableRAM, h.TotalRAM)
	if h.AvailableRAM <= 0 {
		h.Notes = append(h.Notes, "Could not confirm available physical memory.")
	}
	if dir := existingDirectory(cache); dir != "" {
		h.FreeDisk = diskFree(dir)
	}
	if h.FreeDisk <= 0 {
		h.Notes = append(h.Notes, "Could not confirm free space for the model cache.")
	}
	return h
}

// Check the filesystem of the nearest existing parent without creating a cache.
func existingDirectory(cache string) string {
	path, err := filepath.Abs(cache)
	if err != nil || cache == "" {
		return ""
	}
	for {
		info, err := os.Stat(path)
		if err == nil && info.IsDir() {
			return path
		}
		parent := filepath.Dir(path)
		if !os.IsNotExist(err) || parent == path {
			return ""
		}
		path = parent
	}
}

func readCount(s string) int64 {
	n, err := strconv.ParseInt(strings.TrimSpace(s), 10, 64)
	if err != nil || n < 0 {
		return -1
	}
	return n
}
