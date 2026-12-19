package main

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"time"
)

func secret() string {
	var b [32]byte
	if _, err := rand.Read(b[:]); err != nil {
		panic(err)
	}
	return hex.EncodeToString(b[:])
}

// Never route a prompt through the user's HTTP proxy or follow redirects.
var loopback = &http.Client{
	Transport:     &http.Transport{Proxy: nil},
	CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse },
}

type engine struct{ url, key string }

func (e engine) request(ctx context.Context, path string, body io.Reader) (*http.Response, error) {
	method := http.MethodGet
	if body != nil {
		method = http.MethodPost
	}
	req, err := http.NewRequestWithContext(ctx, method, e.url+path, body)
	if err != nil {
		return nil, err
	}
	req.Header.Set("Authorization", "Bearer "+e.key)
	if body != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	return loopback.Do(req)
}

func (e engine) healthy(ctx context.Context) bool {
	ctx, cancel := context.WithTimeout(ctx, time.Second)
	defer cancel()
	res, err := e.request(ctx, "/health", nil)
	if err != nil {
		return false
	}
	defer res.Body.Close()
	var v struct{ Status string }
	return res.StatusCode == 200 && json.NewDecoder(io.LimitReader(res.Body, 4096)).Decode(&v) == nil && v.Status == "ok"
}

func serverArgs(p Plan, weights, port, keyPath string) []string {
	threads := strconv.Itoa(p.Threads)
	args := []string{"-m", weights, "--alias", "local", "--host", "127.0.0.1", "--port", port,
		"--threads", threads, "--threads-batch", threads, "--ctx-size", strconv.Itoa(p.Context),
		"--ubatch-size", strconv.Itoa(p.Batch), "--parallel", "1", "--device", "none", "-ngl", "0",
		"--offline", "--no-webui", "--api-key-file", keyPath, "--cors-origins", "localhost",
		"--jinja", "--reasoning", "off", "--chat-template-kwargs", `{"enable_thinking":false}`,
		"--temp", "0", "--seed", "42"}
	if p.NoRepack {
		args = append(args, "--no-repack")
	}
	return args
}

// Run once per click. Keep the verified runtime private for this session.
func (a *application) run(ctx context.Context, offered Plan) error {
	if err := os.MkdirAll(a.cache, 0700); err != nil {
		return err
	}
	lock, err := lockCache(a.cache)
	if err != nil {
		return err
	}
	defer lock.Close()
	p := a.scan()
	if offered.Model == "" || p.Model != offered.Model || p.Download > offered.Download {
		return errors.New("Resources changed. Review the updated recommendation before starting.")
	}
	fetch := func(asset Asset, label string) (string, error) {
		update := func(stage string, done, total int64) { a.progress(ctx, stage, label, done, total) }
		update("prepare", 0, asset.Bytes)
		return fetchAsset(ctx, a.cache, asset, a.offline || p.Download == 0, update)
	}
	archive, err := fetch(runtimeFor(p.Hardware), "llama.cpp")
	if err != nil {
		return err
	}
	weights, err := fetch(catalog.Models[p.Model], p.Name)
	if err != nil {
		return err
	}
	if ctx.Err() != nil {
		return ctx.Err()
	}
	// A slow download can outlive the original RAM and storage estimate.
	h := detectHardware(a.cache)
	if msg := memoryCheck(h); msg != "" {
		return errors.New(msg)
	}
	if (p.Model == "qwen-4b" && !preferred4B(h)) || h.FreeDisk < diskReserve {
		return errors.New("Less memory or storage is available now. Review the new recommendation.")
	}
	a.progress(ctx, "load", "llama.cpp", 0, 0)
	dir, err := os.MkdirTemp(a.cache, "session-")
	if err != nil {
		return err
	}
	defer os.RemoveAll(dir)
	server, err := extractRuntime(archive, dir)
	if err != nil {
		return fmt.Errorf("could not unpack the runtime: %w", err)
	}
	port, err := net.Listen("tcp4", "127.0.0.1:0")
	if err != nil {
		return err
	}
	addr := port.Addr().(*net.TCPAddr)
	e := engine{"http://" + addr.String(), secret()}
	keyPath := filepath.Join(dir, "session.key")
	if err = os.WriteFile(keyPath, []byte(e.key+"\n"), 0600); err != nil {
		port.Close()
		return err
	}
	life, stop := context.WithCancel(ctx)
	defer stop()
	c := exec.CommandContext(life, server, serverArgs(p, weights, strconv.Itoa(addr.Port), keyPath)...)
	c.Dir = filepath.Dir(server)
	prepareServer(c)
	port.Close()
	if err = c.Start(); err != nil {
		return fmt.Errorf("could not start the local engine: %w", err)
	}
	a.progress(ctx, "engine", p.Name, 0, 0)
	// One goroutine owns Wait. Reap the child before removing its libraries.
	exit := make(chan struct{})
	go func() { c.Wait(); close(exit) }()
	defer func() { stop(); <-exit }()
	timer := time.NewTimer(5 * time.Minute)
	defer timer.Stop()
	tick := time.NewTicker(250 * time.Millisecond)
	defer tick.Stop()
	for {
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-exit:
			return errors.New("The engine stopped during startup. Check runtime compatibility and free memory.")
		case <-timer.C:
			return errors.New("The engine did not start within five minutes.")
		case <-tick.C:
			if e.healthy(ctx) {
				a.mu.Lock()
				if ctx.Err() == nil {
					a.backend = e
					a.state = status{Plan: p, Stage: "ready"}
				}
				a.mu.Unlock()
				<-exit
				return errors.New("The local engine stopped. Close other apps and try again.")
			}
		}
	}
}
