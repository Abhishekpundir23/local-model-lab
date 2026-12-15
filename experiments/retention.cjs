"use strict";

// Run from any directory with Node.js 18 or newer. No packages or model required.
const { readFileSync } = require("node:fs");
const { resolve } = require("node:path");
const { createHash } = require("node:crypto");

// No model execution. Only the six current router choices enter each transition.
function replay(read, sha256) {
    const planPath = "results/kimi-retention-plan.json";
    const planText = read(planPath);
    const planHash = "defbe13e06dd244da3eaa05d31869acd4e9b03407d92d0a902b8e9b6471fa3ae";
    function check(ok, why) {
        if (!ok) throw new Error(why);
    }
    check(sha256(planText) === planHash, "Plan digest mismatch");
    const plan = JSON.parse(planText);
    const cfg = plan.settings;
    const modes = ["first_two", "current_only", "survive"];

    function input(path) {
        const src = read(path);
        const spec = plan.origin.files[path];
        check(src.length === spec.bytes && sha256(src) === spec.sha256, "Bad input: " + path);
        return src;
    }

    function loadTrace(name) {
        const stem = "results/routes/" + name;
        const model = JSON.parse(input(stem + "-replay.json")).model;
        check(model.file === plan.origin.model.file && model.architecture === "deepseek2" &&
              model.selected_per_layer === cfg.selected && Object.keys(model.layers).length === cfg.layers,
              "Unexpected model geometry");
        const sizes = Array.from({length: cfg.layers}, (_, i) => {
            const layer = model.layers[i + 1];
            const n = layer.bytes_per_expert;
            const parts = Object.values(layer.projection_bytes_per_expert);
            check(layer.expert_count === cfg.experts_per_layer && parts.length === 3 &&
                  parts.reduce((a, b) => a + b, 0) === n && [5226496, 6307840].includes(n),
                  "Wrong expert size");
            return n;
        });
        const one = sizes.reduce((a, b) => a + b, 0);
        check(one * cfg.selected === cfg.expert_payload_bytes_per_step &&
              one * cfg.retained_per_layer === cfg.retained_bytes &&
              one * cfg.experts_per_layer === model.routed_tensor_bytes, "Weight sum mismatch");

        const prompt = [], decode = [];
        let ordinal = 0;
        for (const line of input(stem + ".jsonl").trimEnd().split("\n")) {
            const r = JSON.parse(line);
            const phase = r.phase === "decode" ? decode : prompt;
            check(r.phase === "decode" || (r.phase === "prompt" && !decode.length), "Phase order");
            check(r.layer === ordinal++ % cfg.layers + 1, "Layer order");
            if (r.layer === 1) phase.push({token: r.token_id, layers: []});
            const step = phase[phase.length - 1];
            check(Number.isInteger(r.token_id) && r.token_id >= 0 && r.token_id === step.token &&
                  r.token_index === phase.length - 1, "Token order");
            check(r.experts.length === cfg.selected && new Set(r.experts).size === cfg.selected &&
                  r.experts.every(i => Number.isInteger(i) && i >= 0 && i < cfg.experts_per_layer),
                  "Invalid router choice");
            step.layers.push(r.experts);
        }
        check(prompt.length > 0 && decode.length === cfg.decode_tokens &&
              [...prompt, ...decode].every(t => t.layers.length === cfg.layers), "Incomplete trace");
        return {sizes, prompt, decode};
    }

    function simulate(mode, {sizes, decode}) {
        const state = sizes.map(() => ({
            kept: [], scores: new Uint16Array(cfg.experts_per_layer),
            last: new Int32Array(cfg.experts_per_layer).fill(-1)
        }));
        // Two tags per layer. Four transient slots suffice if both old
        // positions may be overwritten. Survival requires six transient slots.
        const shared = mode === "survive" ? cfg.selected : cfg.selected - cfg.retained_per_layer;
        const span = cfg.layers * cfg.retained_per_layer + shared;
        check(span <= cfg.available_positions, "Work buffer overflow");
        const steps = [];
        let hits = 0, reads = 0, skippedHits = 0, skippedBytes = 0, keptAbsent = 0;
        for (const [index, step] of decode.entries()) {
            let misses = 0, bytes = 0, returns = 0, survivors = 0;
            step.layers.forEach((selected, layer) => {
                const s = state[layer];
                const old = new Set(s.kept);
                const now = new Set(selected);
                // Resolve all hits before reassigning any earlier position.
                for (const id of selected) {
                    if (old.has(id)) {
                        hits++;
                        check(s.last[id] >= 0, "Unpaid hit");
                        if (s.last[id] < index - 1) {
                            returns++;
                            skippedBytes += sizes[layer];
                        }
                    } else {
                        misses++;
                        bytes += sizes[layer];
                    }
                }
                const union = mode === "survive" ? [...new Set([...selected, ...old])] : [...selected];
                check(union.length <= shared + cfg.retained_per_layer, "Layer storage overflow");
                if (mode !== "first_two") {
                    for (let id = 0; id < s.scores.length; id++) {
                        const score = Math.floor(cfg.score_numerator * s.scores[id] / cfg.score_denominator) +
                                      (now.has(id) ? cfg.increment : 0);
                        check(score <= 65535, "Score overflow");
                        s.scores[id] = score;
                    }
                    const rank = id => now.has(id) ? selected.indexOf(id) : cfg.selected;
                    union.sort((a, b) => s.scores[b] - s.scores[a] || rank(a) - rank(b) || a - b);
                }
                s.kept = union.slice(0, cfg.retained_per_layer);
                for (const id of s.kept) {
                    check(now.has(id) || old.has(id), "Uncharged insertion");
                    if (!now.has(id)) survivors++;
                }
                for (const id of selected) s.last[id] = index;
            });
            if (!index) check(bytes === cfg.expert_payload_bytes_per_step, "First step must be cold");
            steps.push([misses, bytes, returns, survivors]);
            reads += bytes;
            skippedHits += returns;
            keptAbsent += survivors;
        }
        const requests = decode.length * cfg.layers * cfg.selected;
        check(requests === hits + steps.reduce((n, row) => n + row[0], 0), "Request mismatch");
        return {
            active_positions: span, active_span_bytes: span * cfg.max_position_bytes,
            requests, hits, hits_after_gap: skippedHits, bytes_served_after_gap: skippedBytes,
            unrequested_retention_events: keptAbsent,
            retention_opportunities: decode.length * cfg.layers * cfg.retained_per_layer,
            requested_bytes: reads, bytes_per_token: reads / decode.length, steps
        };
    }

    const traces = {};
    for (const name of [plan.split.development, ...plan.split.evaluation]) {
        const trace = loadTrace(name);
        const policies = Object.fromEntries(modes.map(m => [m, simulate(m, trace)]));
        function compare(control, minimum) {
            const baseline = policies[control].requested_bytes;
            const delta = baseline - policies.survive.requested_bytes;
            return {saved_bytes: delta, reduction_percent: 100 * delta / baseline,
                    minimum_percent: minimum, passed: 100 * delta >= minimum * baseline};
        }
        traces[name] = {
            evaluation: plan.split.evaluation.includes(name), message: plan.origin.messages[name],
            prompt_tokens: trace.prompt.length, fixed_decode_ids: trace.decode.map(t => t.token), policies,
            primary: compare("first_two", 5), secondary: compare("current_only", 3)
        };
    }
    return {
        schema_version: 1, plan_sha256: planHash, source_revision: plan.origin.revision,
        command: "node experiments/retention.cjs", kind: plan.kind,
        scope: "Modeled encoded expert requests only. Decode cache starts empty and includes the cold first token.",
        unmeasured: ["physical disk bytes", "inference hardware", "peak RSS", "swap", "first visible text",
                     "answer completion", "answer quality", "live token parity"],
        step_columns: ["misses", "requested_bytes", "hits_after_gap", "unrequested_retention_events"],
        primary: plan.split.evaluation.every(name => traces[name].primary.passed),
        secondary: plan.split.evaluation.every(name => traces[name].secondary.passed), traces
    };
}

const read = path => readFileSync(resolve(__dirname, "..", path), "utf8");
const digest = text => createHash("sha256").update(text, "utf8").digest("hex");
const result = replay(read, digest);
process.stdout.write(JSON.stringify(result, null, 2) + "\n");
