package main

import "testing"

func TestCacheLockLifetime(t *testing.T) {
	dir := t.TempDir()
	first, err := lockCache(dir)
	if err != nil {
		t.Fatal(err)
	}
	if second, err := lockCache(dir); err == nil {
		second.Close()
		first.Close()
		t.Fatal("two launchers acquired the same cache")
	}
	if err := first.Close(); err != nil {
		t.Fatal(err)
	}
	next, err := lockCache(dir)
	if err != nil {
		t.Fatal(err)
	}
	next.Close()
}

func TestBrowserRejectsOtherDestinations(t *testing.T) {
	for _, address := range []string{"file:///tmp", "http://example.org:90", "http://user@127.0.0.1:90", "--help"} {
		if openBrowser(address) == nil {
			t.Errorf("accepted %q", address)
		}
	}
}
