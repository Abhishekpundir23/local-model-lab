package main

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"testing"
	"time"
)

func testApp(t *testing.T) *application {
	t.Helper()
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)
	cache := t.TempDir()
	return &application{
		cache: cache, host: "127.0.0.1:3535", token: secret(), ctx: ctx, quit: cancel,
		state: status{Stage: "idle", Plan: recommend(typical(), cache, false)},
	}
}

func perform(a *application, method, path, body, origin, token string) *httptest.ResponseRecorder {
	req := httptest.NewRequest(method, "http://"+a.host+path, strings.NewReader(body))
	req.Header.Set("Origin", origin)
	req.Header.Set("X-Lab-Token", token)
	w := httptest.NewRecorder()
	a.ServeHTTP(w, req)
	return w
}

func TestPrivateConsent(t *testing.T) {
	a := testApp(t)
	origin := "http://" + a.host
	for _, s := range []struct {
		method, path, origin, token, body string
		code                              int
	}{
		{"GET", "/api/status", origin, a.token, "", 200},
		{"GET", "/api/status", origin, "", "", 403},
		{"GET", "/api/status", "https://example.org", a.token, "", 403},
		{"GET", "/api/quit", origin, a.token, "", 405},
		{"POST", "/api/start", origin, a.token, `{"model":"qwen-4b","download":0}`, 409},
		{"POST", "/api/chat", origin, a.token, "{}", 409},
		{"GET", "/manifest.json", origin, a.token, "", 404},
		{"GET", "/", origin, "", "", 200},
	} {
		w := perform(a, s.method, s.path, s.body, s.origin, s.token)
		if w.Code != s.code || strings.Contains(w.Body.String(), a.token) || w.Header().Get("Cache-Control") != "no-store" {
			t.Errorf("unexpected response for %s %s: %d", s.method, s.path, w.Code)
		}
	}
	w := httptest.NewRecorder()
	a.ServeHTTP(w, httptest.NewRequest("GET", "http://example.org/", nil))
	if w.Code != 403 {
		t.Fatal("accepted another host")
	}
	if a.ctx.Err() != nil || a.cancel != nil {
		t.Fatal("unexpected side effect")
	}
}

func TestTextChat(t *testing.T) {
	a := testApp(t)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/chat/completions" || r.Header.Get("Authorization") != "Bearer private" {
			t.Error("incorrect backend connection")
		}
		var body map[string]any
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil || body["model"] != "local" || body["tools"] != nil || body["stream"] != true || body["max_tokens"] != float64(384) {
			t.Errorf("unexpected parameters %v", body)
		}
		fmt.Fprint(w, "data: [DONE]\n\n")
	}))
	defer server.Close()
	a.backend = engine{server.URL, "private"}
	a.state.Stage = "ready"
	chat := func(input string) *httptest.ResponseRecorder {
		return perform(a, "POST", "/api/chat", input, "http://"+a.host, a.token)
	}
	for _, body := range []string{
		`{}`, `{"messages":[{"role":"system","content":"Hello"}]}`,
		`{"messages":[{"role":"user","content":"  "}]}`,
		`{"messages":[{"role":"user","content":"` + strings.Repeat("a", 65<<10) + `"}]}`,
	} {
		if w := chat(body); w.Code != 400 {
			t.Errorf("accepted invalid request, response %d", w.Code)
		}
	}
	w := chat(`{"messages":[{"role":"user","content":"Hello"}],"tools":[1],"model":"other","max_tokens":999}`)
	if w.Code != 200 || w.Body.String() != "data: [DONE]\n\n" || !w.Flushed {
		t.Errorf("stream failure: %v", w)
	}
}

func TestOfflineServerFlags(t *testing.T) {
	p := recommend(typical(), t.TempDir(), false)
	args := " " + strings.Join(serverArgs(p, "model", "5000", "key"), " ") + " "
	for _, want := range []string{"--offline", "--host 127.0.0.1", "--device none", "--parallel 1", "--api-key-file key", "--ctx-size 2048", "--ubatch-size 256", "--threads 3"} {
		if !strings.Contains(args, " "+want+" ") {
			t.Fatalf("missing %s", want)
		}
	}
}

func TestPinsMatchLab(t *testing.T) {
	b, err := os.ReadFile("../sources.json")
	if err != nil {
		t.Fatal(err)
	}
	var sources []Asset
	if err := json.Unmarshal(b, &sources); err != nil {
		t.Fatal(err)
	}
	for _, id := range []string{"qwen-2b", "qwen-4b"} {
		found := false
		for _, src := range sources {
			if catalog.Models[id] == src {
				found = true
			}
		}
		if !found {
			t.Error("missing weight pin", id)
		}
	}
	for _, target := range []string{"linux/amd64", "windows/amd64", "darwin/amd64", "darwin/arm64"} {
		r := catalog.Runtimes[target]
		if r.Bytes <= 0 || len(r.SHA256) != 64 || r.URL != "https://github.com/ggml-org/llama.cpp/releases/download/b12939/"+r.Filename {
			t.Error("missing runtime pin", target)
		}
	}
}

func TestStartupStages(t *testing.T) {
	a := testApp(t)
	snapshot := func() status {
		t.Helper()
		w := perform(a, "GET", "/api/status", "", "http://"+a.host, a.token)
		var s status
		if err := json.Unmarshal(w.Body.Bytes(), &s); err != nil {
			t.Fatal(err)
		}
		return s
	}
	a.progress(a.ctx, "load", "llama.cpp", 0, 0)
	if s := snapshot(); s.Stage != "load" || s.EngineSeconds != 0 {
		t.Fatal(s)
	}
	ctx, cancel := context.WithCancel(a.ctx)
	defer cancel()
	a.cancel = cancel
	a.progress(ctx, "engine", "Qwen3.5 2B", 0, 0)
	if a.state.engineStarted.IsZero() {
		t.Fatal("missing startup time")
	}
	a.state.engineStarted = time.Now().Add(-7 * time.Second)
	if s := snapshot(); s.Stage != "engine" || s.EngineSeconds < 7 || s.Total != 0 {
		t.Fatal(s)
	}
	perform(a, "POST", "/api/stop", "{}", "http://"+a.host, a.token)
	a.progress(ctx, "engine", "Qwen3.5 2B", 0, 0)
	if s := snapshot(); s.Stage != "stopping" || s.EngineSeconds != 0 || s.Label != "" {
		t.Fatal(s)
	}
}
