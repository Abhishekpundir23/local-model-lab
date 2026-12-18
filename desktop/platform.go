package main

import (
	"fmt"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
)

// Use the same file and nonblocking lock as start.py. Close releases it.
func lockCache(cache string) (*os.File, error) {
	f, err := os.OpenFile(filepath.Join(cache, ".setup.lock"), os.O_CREATE|os.O_RDWR, 0600)
	if err != nil {
		return nil, err
	}
	if err := lockSetupFile(f); err != nil {
		f.Close()
		return nil, fmt.Errorf("could not lock the cache. Close any other launcher and retry (%w)", err)
	}
	return f, nil
}

func openBrowser(address string) error {
	u, err := url.Parse(address)
	if err != nil || u.Scheme != "http" || u.User != nil || u.Hostname() != "127.0.0.1" || u.Port() == "" {
		return fmt.Errorf("expected a local chat address")
	}
	// Pass the generated address as one argument. No shell interprets it.
	var c *exec.Cmd
	switch runtime.GOOS {
	case "darwin":
		c = exec.Command("/usr/bin/open", address)
	case "windows":
		opener := filepath.Join(os.Getenv("SystemRoot"), "System32", "rundll32.exe")
		c = exec.Command(opener, "url.dll,FileProtocolHandler", address)
	default:
		c = exec.Command("xdg-open", address)
	}
	if err := c.Start(); err != nil {
		return err
	}
	// Some desktop associations keep the opener alive until the browser exits.
	go c.Wait()
	return nil
}
