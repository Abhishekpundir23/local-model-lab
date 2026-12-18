package main

import "testing"

func TestHardwareMacPageSize(t *testing.T) {
	const stats = "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n" +
		"Pages free: 128.\nPages inactive: 256.\nPages speculative: 32.\nPages wired down: 512."
	if got := availableMacRAM(stats); got != 384*16384 {
		t.Fatalf("estimated %d bytes", got)
	}
	if availableMacRAM("Pages free: 100.") != 0 || availableMacRAM("page size of 4096 bytes") != 0 {
		t.Fatal("incomplete vm_stat result should be unknown")
	}
}
