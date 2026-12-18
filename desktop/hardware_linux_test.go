package main

import "testing"

func linuxFixture(files map[string]string) Hardware {
	h := Hardware{LogicalCPUs: 8}
	readLinuxHardware(&h, func(path string) string { return files[path] })
	return h
}

func TestHardwareNestedCgroup(t *testing.T) {
	h := linuxFixture(map[string]string{
		"/proc/cpuinfo":                            "processor : 0\nmodel name : CPU test\n",
		"/proc/meminfo":                            "MemTotal: 16777216 kB\nMemAvailable: 10485760 kB\n",
		"/proc/self/cgroup":                        "0::/jobs/model\n",
		"/sys/fs/cgroup/cpu.max":                   "max 100000",
		"/sys/fs/cgroup/jobs/cpu.max":              "250000 100000",
		"/sys/fs/cgroup/jobs/model/cpu.max":        "400000 100000",
		"/sys/fs/cgroup/jobs/memory.max":           "12884901888",
		"/sys/fs/cgroup/jobs/memory.current":       "10737418240",
		"/sys/fs/cgroup/jobs/memory.stat":          "inactive_file 1073741824\nactive_file 1073741824",
		"/sys/fs/cgroup/jobs/model/memory.max":     "8589934592",
		"/sys/fs/cgroup/jobs/model/memory.current": "1073741824",
	})
	// The child limits capacity to 8 GiB. The parent has only 3 GiB of
	// headroom after crediting 1 GiB of inactive file pages.
	if h.CPUName != "CPU test" || h.LogicalCPUs != 2 || h.TotalRAM != 8<<30 ||
		h.AvailableRAM != 3<<30 || len(h.Notes) != 2 {
		t.Fatalf("nested cgroup limits %+v", h)
	}
}

func TestHardwareCgroupV1(t *testing.T) {
	h := linuxFixture(map[string]string{
		"/proc/meminfo":     "MemTotal: 16777216 kB\nMemFree: 8388608 kB",
		"/proc/self/cgroup": "4:cpu,cpuacct:/app\n5:memory:/app",
		"/sys/fs/cgroup/cpu,cpuacct/app/cpu.cfs_quota_us":  "50000",
		"/sys/fs/cgroup/cpu,cpuacct/app/cpu.cfs_period_us": "100000",
		"/sys/fs/cgroup/memory/memory.limit_in_bytes":      "9223372036854771712",
		"/sys/fs/cgroup/memory/app/memory.limit_in_bytes":  "8589934592",
		"/sys/fs/cgroup/memory/app/memory.usage_in_bytes":  "4294967296",
		"/sys/fs/cgroup/memory/app/memory.stat":            "inactive_file 0\ntotal_inactive_file 1073741824",
	})
	if h.LogicalCPUs != 1 || h.TotalRAM != 8<<30 || h.AvailableRAM != 5<<30 {
		t.Fatalf("legacy cgroup limits %+v", h)
	}
}

func TestHardwareLinuxLimits(t *testing.T) {
	const host = "MemTotal: 8388608 kB\nMemAvailable: 2097152 kB"
	for _, test := range []struct {
		name, meminfo, cap, usage string
		want                      int64
	}{
		{"host lower", host, "8589934592", "0", 2 << 30},
		{"old kernel", "MemTotal: 8388608 kB\nMemFree: 1048576 kB", "max", "", 1 << 30},
		{"no estimate", "", "max", "", 0},
		{"unknown usage", host, "4294967296", "", 0},
		{"over cap", host, "4294967296", "5368709120", 0},
	} {
		t.Run(test.name, func(t *testing.T) {
			h := linuxFixture(map[string]string{
				"/proc/meminfo":                 test.meminfo,
				"/proc/self/cgroup":             "0::/",
				"/sys/fs/cgroup/memory.max":     test.cap,
				"/sys/fs/cgroup/memory.current": test.usage,
				"/sys/fs/cgroup/cpu.max":        "2000000 100000",
			})
			if h.AvailableRAM != test.want || h.LogicalCPUs != 8 {
				t.Fatalf("unexpected resource estimate %+v", h)
			}
		})
	}
}
