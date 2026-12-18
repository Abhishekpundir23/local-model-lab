package main

import (
	"os"
	"path/filepath"
	"strings"
)

func probeHardware(h *Hardware) {
	readLinuxHardware(h, func(name string) string {
		data, _ := os.ReadFile(name)
		return string(data)
	})
}

func kernelCount(data, key string) int64 {
	for _, line := range strings.Split(data, "\n") {
		fields := strings.Fields(line)
		if len(fields) >= 2 && strings.TrimSuffix(fields[0], ":") == key {
			return readCount(fields[1])
		}
	}
	return -1
}

func readLinuxHardware(h *Hardware, read func(string) string) {
	for _, line := range strings.Split(read("/proc/cpuinfo"), "\n") {
		k, v, _ := strings.Cut(line, ":")
		switch strings.TrimSpace(k) {
		case "model name", "Hardware", "Processor":
			if name := strings.TrimSpace(v); name != "" {
				h.CPUName = name
			}
		}
		if strings.TrimSpace(k) == "model name" {
			break
		}
	}
	mem := read("/proc/meminfo")
	total, avail := kernelCount(mem, "MemTotal"), kernelCount(mem, "MemAvailable")
	if avail < 0 {
		avail = kernelCount(mem, "MemFree")
		if avail >= 0 {
			h.Notes = append(h.Notes, "Using Linux MemFree as a conservative RAM estimate.")
		}
	}
	h.TotalRAM = max(0, total) * 1024
	h.AvailableRAM = max(0, avail) * 1024

	// runtime.NumCPU accounts for Linux affinity. CPU quotas and memory
	// limits can be tighter at any visible ancestor of the current group.
	beforeRAM, beforeAvail, beforeCPU := h.TotalRAM, h.AvailableRAM, h.LogicalCPUs
	for _, line := range strings.Split(read("/proc/self/cgroup"), "\n") {
		entry := strings.SplitN(line, ":", 3)
		if len(entry) != 3 || !strings.HasPrefix(entry[2], "/") || strings.Contains(entry[1], "/") {
			continue
		}
		group := filepath.Clean(entry[2])
		for _, controller := range strings.Split(entry[1], ",") {
			var mount string
			switch controller {
			case "":
				mount = "/sys/fs/cgroup"
			case "memory":
				mount = "/sys/fs/cgroup/memory"
			case "cpu":
				mount = "/sys/fs/cgroup/cpu"
				if read(mount+"/cpu.cfs_period_us") == "" {
					mount = "/sys/fs/cgroup/" + entry[1]
				}
			default:
				continue
			}
			for path := filepath.Join(mount, group); ; path = filepath.Dir(path) {
				if controller == "" || controller == "memory" {
					limitRAM(h, path, controller == "", read)
				}
				if controller == "" || controller == "cpu" {
					limitCPU(h, path, controller == "", read)
				}
				if path == mount {
					break
				}
			}
		}
	}
	if h.TotalRAM < beforeRAM || h.AvailableRAM < beforeAvail {
		h.Notes = append(h.Notes, "RAM estimate reflects Linux cgroup limits and usage.")
	}
	if h.LogicalCPUs < beforeCPU {
		h.Notes = append(h.Notes, "CPU count reflects the Linux cgroup quota.")
	}
}

func limitRAM(h *Hardware, path string, v2 bool, read func(string) string) {
	maxFile, currentFile, inactiveKey := "memory.max", "memory.current", "inactive_file"
	if !v2 {
		maxFile, currentFile, inactiveKey = "memory.limit_in_bytes", "memory.usage_in_bytes", "total_inactive_file"
	}
	limit := readCount(read(path + "/" + maxFile))
	if limit < 0 || limit >= 1<<60 { // Includes cgroup v1's unlimited sentinel.
		return
	}
	h.TotalRAM = min(h.TotalRAM, limit)
	used := readCount(read(path + "/" + currentFile))
	if used < 0 {
		h.AvailableRAM = 0
		return
	}
	// Credit only inactive file pages as potentially reclaimable. Never
	// count more than the entire charge or add this to host MemAvailable.
	inactive := kernelCount(read(path+"/memory.stat"), inactiveKey)
	if inactive > 0 && inactive <= used {
		used -= inactive
	}
	h.AvailableRAM = min(h.AvailableRAM, max(0, limit-used))
}

func limitCPU(h *Hardware, path string, v2 bool, read func(string) string) {
	var quota, period int64
	if v2 {
		fields := strings.Fields(read(path + "/cpu.max"))
		if len(fields) != 2 {
			return
		}
		quota, period = readCount(fields[0]), readCount(fields[1])
	} else {
		quota = readCount(read(path + "/cpu.cfs_quota_us"))
		period = readCount(read(path + "/cpu.cfs_period_us"))
	}
	if quota > 0 && period > 0 {
		h.LogicalCPUs = int(min(int64(h.LogicalCPUs), max(1, quota/period)))
	}
}
