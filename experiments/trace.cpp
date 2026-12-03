// CPU routing instrument for Kimi-VL-A3B-Instruct text inference, llama.cpp b12939.
// See TRACE.md for build commands and run semantics.
#include "llama.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr int layers = 27, first_moe = 1, experts = 64, top_k = 6, batch_limit = 32;
using Picks = std::array<int32_t, top_k>;
using LayerRows = std::array<std::vector<Picks>, layers>;

struct Capture {
    int batch_size = 0;
    LayerRows rows;
    std::string error;
};

// In build_moe_ffn, ffn_moe_topk is a strided view of the first top_k
// entries of ffn_moe_argsort. Observe its integer source before buffer reuse.
bool capture_routes(ggml_tensor * t, bool ask, void * data) {
    constexpr char prefix[] = "ffn_moe_argsort-";
    const char * name = ggml_get_name(t);
    if (std::strncmp(name, prefix, sizeof(prefix) - 1) != 0) return false;
    if (ask) return true;
    auto & c = *static_cast<Capture *>(data);
    const char * end = name + std::strlen(name);
    int layer = -1;
    const auto parsed = std::from_chars(name + sizeof(prefix) - 1, end, layer);
    if (parsed.ec != std::errc{} || parsed.ptr != end || layer < first_moe || layer >= layers ||
        t->type != GGML_TYPE_I32 || t->ne[0] != experts || t->ne[1] != c.batch_size ||
        t->ne[2] != 1 || t->ne[3] != 1 || t->nb[0] != sizeof(int32_t) || !c.rows[layer].empty()) {
        c.error = std::string("Unexpected router shape, name or duplicate tensor: ") + name;
        return false;
    }
    auto & rows = c.rows[layer];
    rows.resize(c.batch_size);
    for (int i = 0; i < c.batch_size; ++i) {
        auto & ids = rows[i];
        ggml_backend_tensor_get(t, ids.data(), t->nb[1] * i, top_k * sizeof(int32_t));
        std::array<bool, experts> seen{};
        for (const auto id : ids) {
            if (id < 0 || id >= experts || seen[id]) {
                c.error = std::string("Invalid expert IDs in ") + name;
                return false;
            }
            seen[id] = true;
        }
    }
    return true;
}

void validate_model(llama_model * model) {
    char value[128];
    for (const auto & kv : {std::pair{"general.architecture", "deepseek2"},
                           {"deepseek2.block_count", "27"}, {"deepseek2.leading_dense_block_count", "1"},
                           {"deepseek2.expert_count", "64"}, {"deepseek2.expert_used_count", "6"}}) {
        if (llama_model_meta_val_str(model, kv.first, value, sizeof(value)) <= 0 ||
            std::string(value) != kv.second) {
            throw std::runtime_error(std::string("Unexpected Kimi model metadata: ") + kv.first);
        }
    }
    const char * tmpl = llama_model_chat_template(model, nullptr);
    if (!tmpl || !std::strstr(tmpl, "<|im_system|>system<|im_middle|>You are a helpful assistant<|im_end|>")) {
        throw std::runtime_error("Expected the Kimi-VL-A3B-Instruct chat template");
    }
}

int integer(const char * text, int low, int high) {
    int value;
    const char * end = text + std::strlen(text);
    const auto result = std::from_chars(text, end, value);
    if (result.ec != std::errc{} || result.ptr != end || value < low || value > high) {
        throw std::runtime_error(std::string("Invalid integer: ") + text);
    }
    return value;
}

int run(const char * path, const std::string & question, int generate, int threads) {
    if (const char * lib_dir = std::getenv("TRACE_LLAMA_LIB")) ggml_backend_load_all_from_path(lib_dir);
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_load_from_file(path, mp), llama_model_free);
    if (!model) throw std::runtime_error("Could not load GGUF");
    validate_model(model.get());
    const auto * vocab = llama_model_get_vocab(model.get());
    // Literal application of this GGUF's single-user text template.
    const std::string chat = "<|im_system|>system<|im_middle|>You are a helpful assistant<|im_end|>"
                             "<|im_user|>user<|im_middle|>" + question +
                             "<|im_end|><|im_assistant|>assistant<|im_middle|>";
    const int prompt_count = -llama_tokenize(vocab, chat.data(), chat.size(), nullptr, 0, true, true);
    if (prompt_count <= 0 || prompt_count > 4096) throw std::runtime_error("Prompt must fit 4096 tokens");
    std::vector<llama_token> prompt(prompt_count);
    if (llama_tokenize(vocab, chat.data(), chat.size(), prompt.data(), prompt_count, true, true) != prompt_count)
        throw std::runtime_error("Could not tokenize chat template");

    Capture capture;
    auto cp = llama_context_default_params();
    cp.n_ctx = std::max(256, prompt_count + generate);
    cp.n_batch = cp.n_ubatch = batch_limit;
    cp.n_threads = cp.n_threads_batch = threads;
    cp.cb_eval = capture_routes;
    cp.cb_eval_user_data = &capture;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(model.get(), cp), llama_free);
    if (!ctx) throw std::runtime_error("Could not create llama context");
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
            llama_batch_ext_init(ctx.get()), llama_batch_ext_free);
    std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> sampler(llama_sampler_init_greedy(), llama_sampler_free);
    if (!sampler || !batch) throw std::runtime_error("Could not initialize batch or sampler");

    auto process = [&](const llama_token * tokens, int count, int pos, const char * phase, int phase_index) {
        llama_batch_ext_clear(batch.get());
        for (int i = 0; i < count; ++i) {
            const auto idx = llama_batch_ext_add_token(batch.get(), 0, tokens[i]);
            const llama_pos p = pos + i;
            // All prompt logits are requested so the last MoE layer sees every input.
            if (idx < 0 || !llama_batch_ext_set_pos(batch.get(), idx, &p) ||
                !llama_batch_ext_set_output_logits(batch.get(), idx, true)) throw std::runtime_error("Invalid batch");
        }
        capture.rows = {};
        capture.batch_size = count;
        if (llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0)
            throw std::runtime_error("llama_process failed");
        llama_synchronize(ctx.get());
        if (!capture.error.empty()) throw std::runtime_error(capture.error);
        for (int layer = first_moe; layer < layers; ++layer)
            if (static_cast<int>(capture.rows[layer].size()) != count) throw std::runtime_error("Missing router at layer " + std::to_string(layer));

        for (int i = 0; i < count; ++i) {
            for (int layer = first_moe; layer < layers; ++layer) {
                std::cout << "{\"phase\":\"" << phase << "\",\"token_index\":" << phase_index + i
                          << ",\"token_id\":" << tokens[i] << ",\"layer\":" << layer << ",\"experts\":[";
                for (int k = 0; k < top_k; ++k) std::cout << (k ? "," : "") << capture.rows[layer][i][k];
                std::cout << "]}\n";
            }
        }
        std::cout.flush();
        if (!std::cout) throw std::runtime_error("Could not write route trace");
    };

    for (int i = 0; i < prompt_count; i += batch_limit) {
        process(prompt.data() + i, std::min(batch_limit, prompt_count - i), i, "prompt", i);
    }
    int n = 0;
    for (; n < generate; ++n) {
        auto token = llama_sampler_sample(sampler.get(), ctx.get(), -1);
        if (llama_vocab_is_eog(vocab, token)) break;
        process(&token, 1, prompt_count + n, "decode", n);
    }
    std::cerr << "Trace complete: " << prompt_count << " prompt and " << n << " generated tokens\n";
    return 0;
}
} // namespace

int main(int argc, char ** argv) {
    if (argc < 3 || argc > 5) {
        std::cerr << "Usage: trace MODEL.gguf 'user message' [generated tokens=32] [threads=4]\n";
        return 2;
    }
    try {
        return run(argv[1], argv[2], argc > 3 ? integer(argv[3], 0, 4096) : 32,
                   argc > 4 ? integer(argv[4], 1, 1024) : 4);
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
