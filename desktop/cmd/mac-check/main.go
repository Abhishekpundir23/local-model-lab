//go:build darwin || linux

// Check the packaged 0.1.3 desktop launcher. Linux is a control for the checker.
// The report contains the fixed test answer, never the app session link or logs.
package main

import (
	"bufio"
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"regexp"
	"runtime"
	"strconv"
	"strings"
	"syscall"
	"time"
)

const question = "Reply with only the room number. The delivery is in room 528. Which room?"

var digests = map[string]string{
	"darwin/arm64": "4afc7cca8153b9196ecab9685778b423e108bb13ad7931dd9fd4aa66234c1662",
	"darwin/amd64": "81319fb44b33c63b31790faa77e60a989e0757f17f590bbcaced9678cc59c111",
	"linux/amd64":  "118f3b5369950d1ede404ae2fbedd5e369ad224cc1b945023b2f2255943036ef",
}

var session = regexp.MustCompile(`^(http://127\.0\.0\.1:[0-9]{1,5})/#([a-f0-9]{64})$`)

type plan struct {
	Model                   string
	Download                int64
	Offline                 bool
	Threads, Context, Batch int
	Hardware                struct {
		System, Machine        string
		LogicalCPUs            int
		TotalRAM, AvailableRAM int64
	}
}

type status struct {
	Stage string
	Plan  plan
}

type report struct {
	Platform, OSVersion, AppSHA256                           string
	StartedUTC                                               time.Time
	SetupBytesOffered                                        int64
	OfflinePlan                                              plan
	ReadyMS, FirstTextMS, CompleteMS                         int64
	Answer                                                   string
	Exact, StreamEnded, LauncherExited, ServerExited, Passed bool
	Failure                                                  string `json:",omitempty"`
}

type api struct {
	origin, key string
	client      http.Client
}

func (a *api) call(ctx context.Context, action string, payload any) (*http.Response, error) {
	method := "GET"
	var body io.Reader
	if payload != nil {
		b, err := json.Marshal(payload)
		if err != nil {
			return nil, err
		}
		method = "POST"
		body = bytes.NewReader(b)
	}
	req, err := http.NewRequestWithContext(ctx, method, a.origin+"/api/"+action, body)
	if err != nil {
		return nil, errors.New("invalid local request")
	}
	req.Header.Set("X-Lab-Token", a.key)
	req.Header.Set("Origin", a.origin)
	req.Header.Set("Content-Type", "application/json")
	res, err := a.client.Do(req)
	if err != nil {
		return nil, errors.New("no response from local " + action)
	}
	if res.StatusCode != 200 {
		res.Body.Close()
		return nil, fmt.Errorf("local %s failed (HTTP %d)", action, res.StatusCode)
	}
	return res, nil
}

func (a *api) state(ctx context.Context, action string, payload any) (status, error) {
	var s status
	res, err := a.call(ctx, action, payload)
	if err != nil {
		return s, err
	}
	defer res.Body.Close()
	err = json.NewDecoder(res.Body).Decode(&s)
	return s, err
}

func (a *api) chat(ctx context.Context, r *report) error {
	submitted := time.Now()
	body := map[string]any{"messages": []map[string]string{{"role": "user", "content": question}}}
	res, err := a.call(ctx, "chat", body)
	if err != nil {
		return err
	}
	defer res.Body.Close()
	stream := bufio.NewScanner(res.Body)
	first := true
	for stream.Scan() {
		line := stream.Text()
		if !strings.HasPrefix(line, "data:") {
			continue
		}
		data := strings.TrimSpace(line[5:])
		if data == "[DONE]" {
			r.StreamEnded = true
			r.CompleteMS = time.Since(submitted).Milliseconds()
			break
		}
		var event struct {
			Choices []struct{ Delta struct{ Content string } }
			Error   json.RawMessage
		}
		if json.Unmarshal([]byte(data), &event) != nil || len(event.Error) != 0 {
			return errors.New("invalid chat event")
		}
		for _, choice := range event.Choices {
			text := choice.Delta.Content
			if first && strings.TrimSpace(text) != "" {
				first = false
				r.FirstTextMS = time.Since(submitted).Milliseconds()
			}
			r.Answer += text
		}
	}
	if stream.Err() != nil || first || !r.StreamEnded {
		return errors.New("incomplete response stream")
	}
	r.Exact = strings.TrimSpace(r.Answer) == "528"
	if !r.Exact {
		return errors.New("room answer was not exactly 528")
	}
	return nil
}

func run(ctx context.Context, app string, args []string, approved plan, r *report) (err error) {
	cmd := exec.Command(app, append(args, "-no-browser")...)
	stdout, e := cmd.StdoutPipe()
	if e != nil {
		return errors.New("could not read launcher output")
	}
	launch := time.Now()
	if cmd.Start() != nil {
		return errors.New("launch failed. Check the OS version and app permissions")
	}
	link := make(chan string, 1)
	go func() {
		s := bufio.NewScanner(stdout)
		s.Scan()
		link <- s.Text()
	}()
	var client *api
	pid := 0
	defer func() {
		if client != nil {
			quit, cancel := context.WithTimeout(context.Background(), 4*time.Second)
			_, _ = client.state(quit, "quit", struct{}{})
			cancel()
			client.client.CloseIdleConnections()
		} else {
			_ = cmd.Process.Signal(os.Interrupt)
		}
		waited := make(chan error, 1)
		go func() { waited <- cmd.Wait() }()
		select {
		case e := <-waited:
			if approved.Offline {
				r.LauncherExited = e == nil
			}
			if e != nil && err == nil {
				err = errors.New("launcher exited with an error")
			}
		case <-time.After(15 * time.Second):
			_ = cmd.Process.Signal(os.Interrupt)
			select {
			case <-waited:
			case <-time.After(8 * time.Second):
				_ = cmd.Process.Kill()
				<-waited
			}
			if err == nil {
				err = errors.New("launcher did not quit normally")
			}
		}
		if pid > 0 {
			gone := errors.Is(syscall.Kill(pid, 0), syscall.ESRCH)
			if approved.Offline {
				r.ServerExited = gone
			}
			if !gone && err == nil {
				err = errors.New("engine exit could not be confirmed")
			}
		}
	}()
	var line string
	select {
	case line = <-link:
	case <-ctx.Done():
		return ctx.Err()
	case <-time.After(30 * time.Second):
		return errors.New("launcher timed out")
	}
	parts := session.FindStringSubmatch(line)
	if parts == nil {
		return errors.New("launcher did not start a local session")
	}
	client = &api{origin: parts[1], key: parts[2], client: http.Client{
		Transport:     &http.Transport{Proxy: nil},
		Timeout:       3 * time.Minute,
		CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse },
	}}
	s, err := client.state(ctx, "status", nil)
	if err != nil {
		return err
	}
	if s.Stage != "idle" || s.Plan.Model != approved.Model || s.Plan.Download != approved.Download || s.Plan.Offline != approved.Offline {
		return errors.New("recommendation changed. Run the check again")
	}
	s, err = client.state(ctx, "start", map[string]any{"model": approved.Model, "download": approved.Download})
	if err != nil {
		return err
	}
	previous := ""
	for s.Stage != "ready" {
		if s.Stage == "error" || s.Stage == "idle" {
			return errors.New("setup stopped during " + previous + ". Open the app for details")
		}
		if s.Stage != previous {
			fmt.Println("  " + s.Stage)
			previous = s.Stage
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(250 * time.Millisecond):
		}
		s, err = client.state(ctx, "status", nil)
		if err != nil {
			return err
		}
	}
	elapsed := time.Since(launch).Milliseconds()
	if s.Plan.Model != approved.Model || s.Plan.Offline != approved.Offline || s.Plan.Download != 0 {
		return errors.New("loaded model or setup state differed")
	}
	child, e := exec.Command("/usr/bin/pgrep", "-P", strconv.Itoa(cmd.Process.Pid), "-x", "llama-server").Output()
	if e != nil {
		return errors.New("could not identify this launcher's engine process")
	}
	pid, e = strconv.Atoi(strings.TrimSpace(string(child)))
	if e != nil || pid <= 0 {
		return errors.New("expected one engine child")
	}
	if !approved.Offline {
		return nil
	}
	r.ReadyMS = elapsed
	r.OfflinePlan = s.Plan
	fmt.Println("  ready. Checking a fixed room-number question offline.")
	return client.chat(ctx, r)
}

func confirm(ctx context.Context, input io.Reader) bool {
	reply := make(chan bool, 1)
	go func() {
		line, err := bufio.NewReader(input).ReadString('\n')
		reply <- err == nil && strings.EqualFold(strings.TrimSpace(line), "yes")
	}()
	select {
	case <-ctx.Done():
		return false
	case accepted := <-reply:
		return accepted && ctx.Err() == nil
	}
}

func check(ctx context.Context, dir, cache string, r *report) error {
	app := filepath.Join(dir, "local-model-lab")
	if runtime.GOOS == "darwin" {
		version, e := exec.Command("/usr/bin/sw_vers", "-productVersion").Output()
		if e != nil {
			return errors.New("could not determine macOS version")
		}
		r.OSVersion = strings.TrimSpace(string(version))
		var major, minor int
		if _, e = fmt.Sscanf(r.OSVersion, "%d.%d", &major, &minor); e != nil || major < 13 || major == 13 && minor < 3 {
			return errors.New("the model engine requires macOS 13.3 or newer")
		}
		app = filepath.Join(dir, "Local Model Lab.app", "Contents", "MacOS", "local-model-lab")
	}
	data, e := os.ReadFile(app)
	if e != nil {
		return errors.New("extract the entire kit before running the check")
	}
	r.AppSHA256 = fmt.Sprintf("%x", sha256.Sum256(data))
	if r.AppSHA256 != digests[r.Platform] {
		return errors.New("unexpected app build or architecture")
	}
	args := []string{}
	if cache != "" {
		args = append(args, "-cache-dir", cache)
	}
	scan := func(flags []string) (plan, error) {
		var p plan
		data, e := exec.CommandContext(ctx, app, append(flags, "-plan")...).Output()
		if e != nil || json.Unmarshal(data, &p) != nil {
			return p, errors.New("could not read the app recommendation. Check OS compatibility and permissions")
		}
		if p.Hardware.System != runtime.GOOS || p.Hardware.Machine != runtime.GOARCH {
			return p, errors.New("detected platform mismatch")
		}
		return p, nil
	}
	offline := append([]string{"-offline"}, args...)
	p, e := scan(offline)
	if e != nil {
		return e
	}
	if p.Model == "" {
		setup, e := scan(args)
		if e != nil {
			return e
		}
		if setup.Model == "" {
			return errors.New("no safe model recommendation. Check available memory and storage in the app")
		}
		r.SetupBytesOffered = setup.Download
		fmt.Printf("The offline cache needs setup. Download %s and its runtime from Hugging Face and GitHub (estimated %.2f GB)?\nType yes to download and keep these files in the lab cache, or press Return to stop. ", setup.Model, float64(setup.Download)/1e9)
		if !confirm(ctx, os.Stdin) {
			return errors.New("offline files unavailable and setup skipped")
		}
		if e = run(ctx, app, args, setup, r); e != nil {
			return e
		}
		p, e = scan(offline)
		if e != nil {
			return e
		}
		if p.Model != setup.Model {
			return errors.New("offline recommendation changed after setup")
		}
	}
	if !p.Offline || p.Download != 0 || p.Model != "qwen-2b" && p.Model != "qwen-4b" {
		return errors.New("no verified offline plan")
	}
	fmt.Println("Checking", p.Model, "on", r.Platform)
	return run(ctx, app, offline, p, r)
}

func main() {
	cache := flag.String("cache-dir", "", "use an existing lab cache directory")
	flag.Parse()
	exe, e := os.Executable()
	if e != nil {
		fmt.Println("Could not locate the test kit.")
		os.Exit(1)
	}
	ctx, cancel := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer cancel()
	ctx, stop := context.WithTimeout(ctx, time.Hour)
	defer stop()
	r := report{Platform: runtime.GOOS + "/" + runtime.GOARCH, StartedUTC: time.Now().UTC()}
	if err := check(ctx, filepath.Dir(exe), *cache, &r); err != nil {
		r.Failure = err.Error()
	}
	r.Passed = r.Failure == "" && r.Exact && r.StreamEnded && r.LauncherExited && r.ServerExited
	text, _ := json.MarshalIndent(r, "", "  ")
	fmt.Println(string(text))
	f, e := os.CreateTemp(".", "lab-check-*.json")
	if e == nil {
		_, e = f.Write(append(text, '\n'))
		if closeErr := f.Close(); e == nil && closeErr == nil {
			fmt.Println("Saved locally in", f.Name())
		} else {
			fmt.Println("Could not save the report.")
		}
	} else {
		fmt.Println("Could not save a report in the current directory.")
	}
	if !r.Passed {
		os.Exit(1)
	}
}
