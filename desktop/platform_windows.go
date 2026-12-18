package main

import (
	"os"
	"os/exec"
	"syscall"
	"unsafe"
)

func lockSetupFile(f *os.File) error {
	const failImmediately, exclusive = 1, 2
	lock := syscall.NewLazyDLL("kernel32.dll").NewProc("LockFileEx")
	// Lock the first byte, like msvcrt.locking in the Python launcher.
	var offset syscall.Overlapped
	ok, _, err := lock.Call(f.Fd(), failImmediately|exclusive, 0, 1, 0, uintptr(unsafe.Pointer(&offset)))
	if ok == 0 {
		return err
	}
	return nil
}

func prepareServer(c *exec.Cmd) {
	if c.SysProcAttr == nil {
		c.SysProcAttr = &syscall.SysProcAttr{}
	}
	c.SysProcAttr.HideWindow = true
}
