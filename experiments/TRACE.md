# Record expert routes from Kimi-VL-A3B-Instruct

This experiment records the experts that llama.cpp actually selects during CPU inference on the text component of Kimi-VL-A3B-Instruct. Its input is a local GGUF and one user message. It uses the model's text chat format and greedy decoding. Each JSONL row contains the phase, token index within that phase, token ID, layer and six routed expert IDs in gate preference order. Layers 1 through 26 are routed. Layer 0 and the shared experts have fixed weights and generate no routing events.

## Build and run

The source uses the public headers at llama.cpp release b12939 (commit `0df40737c`). Use headers and libraries from this same revision. The following Linux commands assume that `LLAMA_SRC` points to the extracted source tree, `LLAMA_LIB` to the extracted b12939 Ubuntu x64 release directory, and `MODEL` to the full path of the text GGUF. Run them from the root of this kit. [llama.cpp release and binary](https://github.com/ggml-org/llama.cpp/releases/tag/b12939) · [Matching source archive](https://github.com/ggml-org/llama.cpp/archive/0df40737c.tar.gz)

```sh
c++ -std=c++17 -O2 -I"$LLAMA_SRC/include" -I"$LLAMA_SRC/ggml/include" \
    experiments/trace.cpp -L"$LLAMA_LIB" -Wl,-rpath,"$LLAMA_LIB" \
    -lllama -lggml -lggml-base -o trace

TRACE_LLAMA_LIB="$LLAMA_LIB" ./trace "$MODEL" \
    'Give three ways to repair a noisy desk fan.' 32 4 \
    > fan.jsonl.part 2> fan.log && mv fan.jsonl.part fan.jsonl
```

The final arguments cap the generated tokens and set the CPU thread count. A stop token can end the response early. Prompt records include the system text and chat control tokens. Decode records refer to generated tokens fed back through the model, including the final generated token inspected. A failed or interrupted run can leave a partial file. Keep each prompt in its own file.

The callback reads the first six integer entries in each row of the sorted gate decisions. In this version, those values are the six-element view used by the expert feed-forward operation. The code checks the architecture, layer count, routed expert count, tensor shape, uniqueness, range and row count. It requests all prompt logits so the final layer computes a route for every input token. Reading these decisions synchronizes the backend at layers and requesting extra prompt logits adds work. Measure speed with the normal model runner. [Router implementation](https://github.com/ggml-org/llama.cpp/blob/0df40737c/src/llama-graph.cpp) · [GGML top-k view](https://github.com/ggml-org/llama.cpp/blob/0df40737c/ggml/src/ggml.c)
