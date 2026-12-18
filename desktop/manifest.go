package main

import (
	_ "embed"
	"encoding/json"
)

type Asset struct {
	Filename string `json:"filename"`
	URL      string `json:"url"`
	SHA256   string `json:"sha256"`
	Bytes    int64  `json:"bytes"`
}

//go:embed manifest.json
var manifestJSON []byte

var catalog struct {
	Models   map[string]Asset `json:"models"`
	Runtimes map[string]Asset `json:"runtimes"`
}

func init() {
	if err := json.Unmarshal(manifestJSON, &catalog); err != nil {
		panic(err)
	}
}
