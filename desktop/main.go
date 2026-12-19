package main

import (
	"bytes"
	"context"
	"embed"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"log"
	"net"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"strings"
	"sync"
	"syscall"
	"time"
)

//go:embed web/*
var web embed.FS

type status struct {
	// Only the engine wait has no byte count and can last several minutes.
	engineStarted time.Time
	EngineSeconds int    `json:"engineSeconds,omitempty"`
	Plan          Plan   `json:"plan"`
	Stage         string `json:"stage"`
	Label         string `json:"label,omitempty"`
	Done          int64  `json:"done,omitempty"`
	Total         int64  `json:"total,omitempty"`
	Error         string `json:"error,omitempty"`
}

type application struct {
	cache, host, token string
	offline            bool
	ctx                context.Context
	quit               context.CancelFunc
	mu                 sync.Mutex
	state              status
	backend            engine
	cancel             context.CancelFunc
	finished           chan struct{}
	lastSeen           time.Time
}

func (a *application) scan() Plan { return recommend(detectHardware(a.cache), a.cache, a.offline) }

func (a *application) progress(ctx context.Context, stage, label string, done, total int64) {
	a.mu.Lock()
	defer a.mu.Unlock()
	if ctx.Err() == nil {
		a.state = status{Plan: a.state.Plan, Stage: stage, Label: label, Done: done, Total: total}
		if stage == "engine" {
			a.state.engineStarted = time.Now()
		}
	}
}

// Caller holds mu. A cancelled setup stays busy until all cleanup completes.
func (a *application) start(p Plan) {
	ctx, cancel := context.WithCancel(a.ctx)
	a.cancel = cancel
	a.finished = make(chan struct{})
	a.state = status{Plan: p, Stage: "prepare"}
	go func() {
		err := a.run(ctx, p)
		newPlan := a.scan()
		a.mu.Lock()
		defer a.mu.Unlock()
		a.backend = engine{}
		a.state = status{Plan: newPlan, Stage: "idle"}
		if ctx.Err() == nil && err != nil {
			a.state.Stage = "error"
			a.state.Error = err.Error()
		}
		cancel()
		a.cancel = nil
		close(a.finished)
	}()
}

func (a *application) control(w http.ResponseWriter, r *http.Request) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.lastSeen = time.Now()
	if r.URL.Path == "/api/status" && r.Method == "GET" {
		// Just return the most recent snapshot.
	} else if r.Method != "POST" {
		http.Error(w, "Use POST for actions.", 405)
		return
	} else {
		switch r.URL.Path {
		case "/api/scan":
			if a.cancel == nil {
				a.state = status{Plan: a.scan(), Stage: "idle"}
			}
		case "/api/start":
			var consent struct {
				Model    string `json:"model"`
				Download int64  `json:"download"`
			}
			p := a.state.Plan
			if a.cancel != nil || p.Model == "" || json.NewDecoder(http.MaxBytesReader(w, r.Body, 1024)).Decode(&consent) != nil || consent.Model != p.Model || consent.Download != p.Download {
				http.Error(w, "Review the current recommendation and try again.", 409)
				return
			}
			a.start(p)
		case "/api/stop":
			if a.cancel != nil {
				a.state = status{Plan: a.state.Plan, Stage: "stopping"}
				a.cancel()
			}
		case "/api/quit":
			a.quit()
		default:
			http.NotFound(w, r)
			return
		}
	}
	w.Header().Set("Content-Type", "application/json")
	snapshot := a.state
	if !snapshot.engineStarted.IsZero() {
		snapshot.EngineSeconds = int(time.Since(snapshot.engineStarted) / time.Second)
	}
	json.NewEncoder(w).Encode(snapshot)
}

type message struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

// Only pass text turns to the pinned model. No tools, files, URLs or user-selected
// inference options cross this boundary.
func (a *application) chat(w http.ResponseWriter, r *http.Request) {
	a.mu.Lock()
	e, ready := a.backend, a.state.Stage == "ready"
	a.lastSeen = time.Now()
	a.mu.Unlock()
	if !ready {
		http.Error(w, "Start the model first.", 409)
		return
	}
	var input struct {
		Messages []message `json:"messages"`
	}
	if r.Method != "POST" || json.NewDecoder(http.MaxBytesReader(w, r.Body, 64<<10)).Decode(&input) != nil || len(input.Messages)%2 != 1 {
		http.Error(w, "Shorten your message or start a new chat.", 400)
		return
	}
	for i, m := range input.Messages {
		if m.Role != []string{"user", "assistant"}[i%2] || strings.TrimSpace(m.Content) == "" {
			http.Error(w, "Invalid chat message.", 400)
			return
		}
	}
	b, _ := json.Marshal(map[string]any{"model": "local", "messages": input.Messages, "stream": true, "max_tokens": 384, "temperature": 0, "chat_template_kwargs": map[string]bool{"enable_thinking": false}})
	ctx, cancel := context.WithTimeout(r.Context(), 10*time.Minute)
	defer cancel()
	res, err := e.request(ctx, "/v1/chat/completions", bytes.NewReader(b))
	if err != nil {
		http.Error(w, "The model did not respond. Try restarting it.", 502)
		return
	}
	defer res.Body.Close()
	if res.StatusCode != 200 {
		if res.StatusCode == 400 || res.StatusCode == 413 {
			http.Error(w, "The conversation may be too long. Try a shorter message or start a new chat.", 400)
		} else {
			http.Error(w, "The local model could not answer. Try again.", 502)
		}
		return
	}
	w.Header().Set("Content-Type", "text/event-stream")
	buf := make([]byte, 8192)
	for {
		n, err := res.Body.Read(buf)
		if n > 0 {
			if _, ex := w.Write(buf[:n]); ex != nil {
				return
			}
			if f, ok := w.(http.Flusher); ok {
				f.Flush()
			}
		}
		if err != nil {
			return
		}
	}
}

func (a *application) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Cache-Control", "no-store")
	w.Header().Set("Content-Security-Policy", "default-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'; object-src 'none'")
	w.Header().Set("Referrer-Policy", "no-referrer")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	if r.Host != a.host || (r.Header.Get("Origin") != "" && r.Header.Get("Origin") != "http://"+a.host) {
		http.Error(w, "Local access only.", 403)
		return
	}
	if strings.HasPrefix(r.URL.Path, "/api/") {
		if r.Header.Get("X-Lab-Token") != a.token || a.token == "" {
			http.Error(w, "Use the link from the launcher.", 403)
			return
		}
		if r.URL.Path == "/api/chat" {
			a.chat(w, r)
		} else {
			a.control(w, r)
		}
		return
	}
	name := r.URL.Path
	if name == "/" {
		name = "/index.html"
	}
	if name != "/index.html" && name != "/app.js" && name != "/style.css" && name != "/icon.svg" {
		http.NotFound(w, r)
		return
	}
	b, err := web.ReadFile("web" + name)
	if err != nil {
		http.NotFound(w, r)
		return
	}
	http.ServeContent(w, r, name, time.Time{}, bytes.NewReader(b))
}

func main() {
	home, err := os.UserHomeDir()
	if err != nil {
		log.Fatal(err)
	}
	cache := flag.String("cache-dir", filepath.Join(home, ".cache", "local-model-lab"), "directory for models and runtime archives")
	planOnly := flag.Bool("plan", false, "print the recommendation and exit without downloading")
	offline := flag.Bool("offline", false, "use cached files only")
	manual := flag.Bool("no-browser", false, "print the address without opening the browser")
	flag.Parse()
	path, err := filepath.Abs(*cache)
	if err != nil {
		log.Fatal(err)
	}
	a := &application{cache: path, offline: *offline, lastSeen: time.Now()}
	a.state = status{Plan: a.scan(), Stage: "idle"}
	if *planOnly {
		json.NewEncoder(os.Stdout).Encode(a.state.Plan)
		return
	}
	listener, err := net.Listen("tcp4", "127.0.0.1:0")
	if err != nil {
		log.Fatal(err)
	}
	a.host, a.token = listener.Addr().String(), secret()
	a.ctx, a.quit = signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer a.quit()
	srv := &http.Server{Handler: a, ReadHeaderTimeout: 5 * time.Second, ReadTimeout: 15 * time.Second, IdleTimeout: 30 * time.Second, MaxHeaderBytes: 16 << 10}
	go func() {
		if err := srv.Serve(listener); !errors.Is(err, http.ErrServerClosed) {
			log.Print(err)
			a.quit()
		}
	}()
	url := "http://" + a.host + "/#" + a.token
	fmt.Println(url)
	if !*manual {
		if err = openBrowser(url); err != nil {
			log.Println("Open the local link above to continue.", err)
		}
		// A tab sends heartbeats. Release memory after it has been closed.
		go func() {
			t := time.NewTicker(time.Minute)
			defer t.Stop()
			for {
				select {
				case <-a.ctx.Done():
					return
				case <-t.C:
					a.mu.Lock()
					if time.Since(a.lastSeen) > 10*time.Minute {
						a.quit()
					}
					a.mu.Unlock()
				}
			}
		}()
	}
	<-a.ctx.Done()
	shutdown, done := context.WithTimeout(context.Background(), 3*time.Second)
	defer done()
	srv.Shutdown(shutdown)
	a.mu.Lock()
	finished := a.finished
	a.mu.Unlock()
	if finished != nil {
		<-finished
	}
}
