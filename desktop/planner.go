package main

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
)

const (
	gib         = 1 << 30
	diskReserve = runtimeLimit + 512<<20
)

type Plan struct {
	NoRepack bool     `json:"noRepack,omitempty"`
	Hardware Hardware `json:"hardware"`
	Offline  bool     `json:"offline"`
	Model    string   `json:"model,omitempty"`
	Name     string   `json:"name,omitempty"`
	Threads  int      `json:"threads,omitempty"`
	Context  int      `json:"context,omitempty"`
	Batch    int      `json:"batch,omitempty"`
	Download int64    `json:"download"`
	Reason   string   `json:"reason"`
}

// Size is only a download estimate. Never use it to trust an asset.
func missing(cache string, a Asset) (int64, error) {
	for _, suffix := range []string{"", ".part"} {
		file := filepath.Join(cache, a.Filename+suffix)
		s, err := os.Lstat(file)
		if os.IsNotExist(err) {
			continue
		}
		if err != nil {
			return 0, err
		}
		if !s.Mode().IsRegular() || s.Size() > a.Bytes || (suffix == "" && s.Size() != a.Bytes) {
			return 0, fmt.Errorf("Unexpected cache entry. Move %s aside and rescan.", file)
		}
		return a.Bytes - s.Size(), nil
	}
	return a.Bytes, nil
}

func runtimeFor(h Hardware) Asset { return catalog.Runtimes[h.System+"/"+h.Machine] }

func preferred4B(h Hardware) bool {
	return h.TotalRAM >= 11*gib && h.AvailableRAM >= 6*gib && h.LogicalCPUs >= 2
}

func memoryCheck(h Hardware) string {
	switch {
	case h.TotalRAM <= 0 || h.AvailableRAM <= 0:
		return "Could not confirm available memory. Close other apps and rescan."
	case h.TotalRAM < 7*gib:
		return "This preview needs an 8 GB class computer with at least 7 GiB of usable RAM."
	case h.AvailableRAM < 7*gib/2:
		return "Close other apps until at least 3.5 GiB of RAM is available, then rescan."
	}
	return ""
}

func hardwareCheck(h Hardware) string {
	switch {
	case runtimeFor(h).Filename == "":
		return "There is no tested runtime for this operating system and processor."
	case h.LogicalCPUs <= 0:
		return "Could not detect any available CPU threads."
	case memoryCheck(h) != "":
		return memoryCheck(h)
	case h.FreeDisk <= 0:
		return "Could not confirm free storage. Check the cache location and rescan."
	}
	return ""
}

// Prefer the larger model on roomy machines. Reuse an existing fit before
// asking for another download. Account for partial files and temporary space.
func recommend(h Hardware, cache string, offline bool) Plan {
	p := Plan{Hardware: h, Offline: offline, Reason: hardwareCheck(h)}
	if p.Reason != "" {
		return p
	}
	runtimeBytes, err := missing(cache, runtimeFor(h))
	if err != nil {
		p.Reason = err.Error()
		return p
	}
	order := []string{"qwen-2b"}
	if preferred4B(h) {
		order = []string{"qwen-4b", "qwen-2b"}
	}
	var chosen string
	var issue error
	var needDisk int64
	for _, id := range order {
		n, err := missing(cache, catalog.Models[id])
		if err != nil {
			issue = err
			continue
		}
		if offline && n+runtimeBytes > 0 {
			continue
		}
		if required := n + runtimeBytes + diskReserve; required > h.FreeDisk {
			if needDisk == 0 || required < needDisk {
				needDisk = required
			}
			continue
		}
		if chosen == "" || n == 0 {
			chosen = id
			p.Download = n + runtimeBytes
		}
		if n == 0 {
			break
		}
	}
	if chosen == "" {
		switch {
		case needDisk > 0:
			p.Reason = fmt.Sprintf("Free up space until at least %.2f GiB is available for setup, then rescan.", float64(needDisk)/gib+0.005)
		case issue != nil:
			p.Reason = issue.Error()
		default:
			p.Reason = "Offline mode needs a matching model and runtime. Start once online or copy both files into the cache."
		}
		return p
	}
	p.Model = chosen
	return configureModel(p, p.Download == runtimeBytes)
}

// Recheck resources after verifying both assets. Keep the approved model even
// when a fresh recommendation would now prefer a different download.
func launchPlan(p Plan, h Hardware) (Plan, error) {
	if msg := hardwareCheck(h); msg != "" {
		return Plan{}, errors.New(msg)
	}
	if (p.Model == "qwen-4b" && !preferred4B(h)) || h.FreeDisk < diskReserve {
		return Plan{}, errors.New("Less memory or storage is available now. Review the new recommendation.")
	}
	p.Hardware = h
	p.Download = 0
	return configureModel(p, true), nil
}

func configureModel(p Plan, modelCached bool) Plan {
	h := p.Hardware
	switch p.Model {
	case "qwen-4b":
		p.Name = "Qwen3.5 4B"
		p.Reason = "Fits your available memory with room for other apps."
	case "qwen-2b":
		p.Name = "Qwen3.5 2B"
		p.Reason = "The smaller model leaves more room for your other apps."
		if preferred4B(h) {
			if modelCached {
				p.Reason = "Reuses the smaller model already on this computer."
			} else {
				p.Reason = "The smaller model fits your storage and memory budget."
			}
		}
	}
	// The paired repack trial covered only the 8 GiB Linux single-CPU profile.
	// memoryCheck already requires at least 7 GiB of usable memory.
	p.NoRepack = p.Model == "qwen-2b" && h.System == "linux" && h.Machine == "amd64" &&
		h.LogicalCPUs == 1 && h.TotalRAM <= 8*gib
	if p.NoRepack {
		p.Reason = "Uses the smaller model in its original weight format to save memory."
	}
	p.Threads = min(4, h.LogicalCPUs)
	if h.LogicalCPUs >= 4 {
		p.Threads = min(4, h.LogicalCPUs-1)
	}
	p.Context, p.Batch = 2048, 256
	if h.AvailableRAM < 5*gib || h.LogicalCPUs == 1 {
		p.Context, p.Batch = 1024, 128
	}
	return p
}
