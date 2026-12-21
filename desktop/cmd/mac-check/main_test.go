//go:build darwin || linux

package main

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestLauncherLink(t *testing.T) {
	token := strings.Repeat("a", 64)
	good := "http://127.0.0.1:8123/#" + token
	if !session.MatchString(good) {
		t.Fatal("valid loopback session rejected")
	}
	for _, bad := range []string{strings.Replace(good, "127.0.0.1", "example.com", 1), good + "x", good[:len(good)-1], "log: " + good} {
		if session.MatchString(bad) {
			t.Fatal("accepted a non-launcher link")
		}
	}
}

func TestPinnedBuildRequired(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "local-model-lab"), []byte("wrong release"), 0600); err != nil {
		t.Fatal(err)
	}
	if err := check(context.Background(), dir, "", &report{Platform: "unknown"}); err == nil {
		t.Fatal("accepted unknown build")
	}
}

func TestStreamChecks(t *testing.T) {
	const answer = "data: {\"choices\":[{\"delta\":{\"content\":\"528\"}}]}\n\n"
	const end = "data: [DONE]\n\n"
	for name, stream := range map[string]string{"valid": answer + end, "missing end": answer,
		"empty": end, "wrong": strings.Replace(answer, "528", "529", 1) + end, "error": "data: {\"error\":\"failed\"}\n\n" + end} {
		t.Run(name, func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
				if req.Method != "POST" || req.URL.Path != "/api/chat" || req.Header.Get("X-Lab-Token") != "test" || req.Header.Get("Origin") != "http://"+req.Host {
					t.Error("invalid request")
				}
				fmt.Fprint(w, stream)
			}))
			defer server.Close()
			a := api{origin: server.URL, key: "test", client: *server.Client()}
			var r report
			err := a.chat(context.Background(), &r)
			if (err == nil) != (name == "valid") {
				t.Fatalf("unexpected status %v", err)
			}
			if err == nil && (!r.Exact || !r.StreamEnded || r.Answer != "528" || r.FirstTextMS > r.CompleteMS) {
				t.Fatal("incorrect report")
			}
		})
	}
}

func TestSetupRequiresExplicitConsent(t *testing.T) {
	for _, raw := range []string{"", "\n", "no\n", "yesterday\n", "yes please\n"} {
		if confirm(context.Background(), strings.NewReader(raw)) {
			t.Fatal("unexpected approval")
		}
	}
	if !confirm(context.Background(), strings.NewReader("yes\n")) {
		t.Fatal("explicit approval rejected")
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if confirm(ctx, strings.NewReader("yes\n")) {
		t.Fatal("approval accepted after cancellation")
	}
}
