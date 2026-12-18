package main

import (
	"os"
	"strings"
	"syscall"
	"unsafe"
)

// MEMORYSTATUSEX from Windows' GlobalMemoryStatusEx.
type memoryStatusEx struct {
	length, load                 uint32
	totalPhysical, availPhysical uint64
	totalPagefile, availPagefile uint64
	totalVirtual, availVirtual   uint64
	availExtendedVirtual         uint64
}

func probeHardware(h *Hardware) {
	if name := windowsCPUName(); name != "" {
		h.CPUName = name
	} else if name := strings.TrimSpace(os.Getenv("PROCESSOR_IDENTIFIER")); name != "" {
		h.CPUName = name
	}
	var status memoryStatusEx
	status.length = uint32(unsafe.Sizeof(status))
	query := syscall.NewLazyDLL("kernel32.dll").NewProc("GlobalMemoryStatusEx")
	if ok, _, _ := query.Call(uintptr(unsafe.Pointer(&status))); ok != 0 {
		h.TotalRAM = int64(status.totalPhysical)
		h.AvailableRAM = int64(status.availPhysical)
	}
}

func windowsCPUName() string {
	path, _ := syscall.UTF16PtrFromString(`HARDWARE\DESCRIPTION\System\CentralProcessor\0`)
	var key syscall.Handle
	if syscall.RegOpenKeyEx(syscall.HKEY_LOCAL_MACHINE, path, 0, syscall.KEY_QUERY_VALUE, &key) != nil {
		return ""
	}
	defer syscall.RegCloseKey(key)
	field, _ := syscall.UTF16PtrFromString("ProcessorNameString")
	var buf [256]uint16
	var kind uint32
	size := uint32(unsafe.Sizeof(buf))
	err := syscall.RegQueryValueEx(key, field, nil, &kind, (*byte)(unsafe.Pointer(&buf[0])), &size)
	if err != nil || kind != syscall.REG_SZ {
		return ""
	}
	return strings.TrimSpace(syscall.UTF16ToString(buf[:]))
}

func diskFree(path string) int64 {
	dir, err := syscall.UTF16PtrFromString(strings.TrimRight(path, "\\/") + "\\")
	if err != nil {
		return 0
	}
	var available uint64
	query := syscall.NewLazyDLL("kernel32.dll").NewProc("GetDiskFreeSpaceExW")
	ok, _, _ := query.Call(uintptr(unsafe.Pointer(dir)), uintptr(unsafe.Pointer(&available)), 0, 0)
	if ok == 0 {
		return 0
	}
	return int64(available)
}
