package main

import (
	"context"
	"os/exec"
	"strings"
	"time"
)

func probeHardware(h *Hardware) {
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	run := func(cmd string, args ...string) string {
		data, err := exec.CommandContext(ctx, cmd, args...).Output()
		if err != nil {
			return ""
		}
		return strings.TrimSpace(string(data))
	}
	if name := run("/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"); name != "" {
		h.CPUName = name
	}
	if total := readCount(run("/usr/sbin/sysctl", "-n", "hw.memsize")); total > 0 {
		h.TotalRAM = total
	}
	h.AvailableRAM = availableMacRAM(run("/usr/bin/vm_stat"))
	if h.AvailableRAM > 0 {
		h.Notes = append(h.Notes, "macOS available RAM is an estimate from free and inactive pages.")
	}
}

func availableMacRAM(stats string) int64 {
	_, sizeInfo, ok := strings.Cut(stats, "page size of ")
	size, _, found := strings.Cut(sizeInfo, " bytes")
	pageSize := readCount(size)
	if !ok || !found || pageSize <= 0 {
		return 0
	}
	var free, inactive int64 = -1, 0
	for _, line := range strings.Split(stats, "\n") {
		key, value, _ := strings.Cut(line, ":")
		n := readCount(strings.TrimSuffix(strings.TrimSpace(value), "."))
		switch key {
		case "Pages free":
			free = n
		case "Pages inactive":
			if n >= 0 {
				inactive = n
			}
		}
	}
	if free < 0 {
		return 0
	}
	return (free + inactive) * pageSize
}
