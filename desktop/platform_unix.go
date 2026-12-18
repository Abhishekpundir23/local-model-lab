//go:build linux || darwin

package main

import (
	"os"
	"os/exec"
	"syscall"
)

func lockSetupFile(f *os.File) error {
	return syscall.Flock(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB)
}

func prepareServer(*exec.Cmd) {}
