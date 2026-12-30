// ok so what's in here: my own encoder+decoder for cohere-transcribe-2.0-nano, raw vulkan compute,
// no stock runtime / ggml at inference time. why: wanted the encoder + decoder under my control so i can
// tune everything for my rx 5500m (4gb, gfx1012, 22 cus, int8 dot yes, f16 packed fma actually slower).
//
// what changed over the rounds (m1 -> m3), all on the rx 5500m:
//   m1: ported the encoder + mel frontend, checked against stock runtime tensor dumps.
//   m2: added the 4-layer gqa decoder, greedy argmax loop and tokenizer -> 12/12 transcripts same as stock.
//   m3: tuned for this exact gpu:
//        - decoder step graph recorded once, token/pos via a mapped params buffer, packed qkv + gate||up,
//          argmax read straight from mapped mem (no extra submit)
//        - split-key cross attn, vec4 attention tiling, per-head norm/rope workgroups, subgroup reductions
//          in gemv/rmsnorm (the 64 wide subgroup + 1 barrier thing was a big win)
//        - encoder linears now Q8xQ8 int8-dot (quant_q8 + gemm_q8a), quantize once per shared input;
//          --f32-gemm keeps the old f32-activation path as fallback / for parity debugging
//   m3 round 2 (encoder + cpu mel, after the heldout wer check):
//        - mel frontend frames run across cpu threads (per-frame f64 math untouched -> bit-identical
//          output): 49 -> 12 ms on the 34.8s clip, 7.3 -> 2.0 ms on Recording_2
//        - fused rmsnorm_q8 + swiglu_q8 shaders quantize straight into qA (f32 copy only written when
//          dumping), quant passes 194 -> 49 per encode, ~7 ms saved
//        - gemm_q8a: K-tile 32 -> 64 (half the barriers), strided 4x4 thread tile + 17-word shared
//          padding so sB has no bank conflicts: encoder gemms 78 -> 61 ms
//   m4/m5 round 3 (memory, decoder structure, measurement):
//        - don't upload the raw decoder self q/k/v + ffn gate/up (packed copies only): arena 484.9 ->
//          450.9 MiB; release the raw gguf file buffer after upload (~503 MiB less host RSS)
//        - group independent dispatches without a barrier (encoder gate/up, q/k/v, cross K/V linears
//          + norms); cross-K/V now quantizes encDec once and uses the Q8xQ8 GEMM path (was 8x f32
//          linears, ~6-7 ms at T=436 -> ~2.3 ms)
//        - batched M-row prompt prefill graph: new gemv_q8_m reuses weight reads across all 6 prompt
//          rows, swiglu_m for the packed gate||up output, row-offset bindings for qk/rope/kv/self/cross,
//          LM head only on the last prompt row -> prefill ~6 -> ~2 ms, one submit
//        - two-step decode graph: step 1 takes its token straight from step 0's argmax buffer and
//          pos+1 from a second params slot; one submit/fence per 2 tokens. --single-step keeps the
//          old 1-step path as reference; tokens verified identical on the 12 parity runs.
//        - --timing-json / --timing-runs emit stage timings (mel, upload, graph record, encode,
//          crosskv, prefill, decode, tokenizer, wall) with fingerprint + p50/p95/min/max.
//        - --pipe-info queries VK_KHR_pipeline_executable_properties stats/ISA if the driver exposes them.
//   measured now (encode+decode+crosskv, warm): Recording_2 ~34 ms (stock 126), Recording_3 ~67 (217),
//   Recording_4 ~125 (307), Recording ~226 (576); + mel 2.6/9.3 ms. encoder parity 48/48, 12/12
//   transcripts byte-identical.
//   round 4 (quick perf): shared-V + shuffle-softmax encoder attention (V loaded per tile, each query
//   8-lane group computes max/sum with shfl_xor, exp once per key); decoder subgroup attn/reduce,
//   fused dec qk norm+rope+kv write, fused residual+rmsnorm(+q8 for encoder), short-clip 32x64 gemm
//   tile, -O3 -ffp-contract=off. --serve = persistent process for the tray app: loads model/weights/
//   pipelines once, pools request buffers, JSON per request, cancel line aborts decode, accepts f32 wav.
//   (earlier numbers: m3 4.67s ~51 ms, 34.8s ~235 ms, r3 37/228 ms; stock 126 / 576 ms)
//   400 heldout clips (monsoon + svarah): wer same as stock (4.25% / 12.33%).
//   --serve used by src/lstt/engine.py; stock transcribe.cpp stays the fallback for >35s / bad models.
// flags: --decode runs the lm loop, --style clean|verbatim, --ref <dir> checks encoder tensors vs dumps,
//        --profile prints per-op gpu ms, --runs N repeats encode, --device picks the vulkan device.
// note: only nano geometry is hardcoded below (d=768, 24 enc layers, 4 dec layers, enc hd 96, dec hd 128),
// single utterance <= ~41s (T <= 512), english only, no timestamp heads, no long-form chunking.
// M1 custom encoder: cohere-transcribe-2.0-nano Q8_0 encoder on Vulkan compute, with
// parity checks against transcribe.cpp reference dumps (TRANSCRIBE_DUMP_DIR / full level).
//
// Usage:
//   engine.exe --model <gguf> --wav <16k mono s16 wav> [--ref <dump_dir>] [--shaders <dir>]
//              [--device 5500M] [--runs N] [--tol X]
//
// Scope: single-utterance encoder only (no decoder, no timestamp heads, no long-form chunking).
// Weights: GGUF Q8_0 for linear layers, F32 for convs/norms/biases/BN; f32 activations throughout
// (matches the stock runtime's precision regime).

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <io.h>
#endif

#include "gguf.h"
#include "mel.h"
#include "tokenizer.h"
#include "vk.h"

struct PC {
    uint32_t v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
};


static std::string hex64(uint64_t v) {
    char b[32];
    std::snprintf(b, sizeof(b), "%016llx", (unsigned long long)v);
    return b;
}
static uint64_t fnv_bytes(const void* data, size_t n, uint64_t h) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}
static uint64_t fnv_file(const std::string& path, uint64_t h) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return h;
    char buf[65536];
    while (f) {
        f.read(buf, sizeof(buf));
        const size_t n = size_t(f.gcount());
        if (n == 0) break;
        h = fnv_bytes(buf, n, h);
    }
    return h;
}
// fingerprint of exe + shader spv set: used to tell engine builds apart in caches/json
static std::string run_fingerprint(const std::string& shaderDir, const std::string& exePath) {
    uint64_t h = 1469598103934665603ULL;
    h = fnv_file(exePath, h);
    const char sep[] = "|shaders|";
    h = fnv_bytes(sep, sizeof(sep) - 1, h);
    std::vector<std::filesystem::path> files;
    std::error_code ec;
    if (std::filesystem::is_directory(shaderDir, ec)) {
        for (const auto& e : std::filesystem::directory_iterator(shaderDir, ec))
            if (e.path().extension() == ".spv") files.push_back(e.path());
    }
    std::sort(files.begin(), files.end());
    for (const auto& f : files) {
        const std::string nm = f.filename().string();
        h = fnv_bytes(nm.data(), nm.size(), h);
        h = fnv_file(f.string(), h);
    }
    return hex64(h);
}

static uint32_t fbits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}
static uint32_t divup(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

static int sub_stage(int l) { return l <= 0 ? 0 : (l - 1) / 2 + 1; }
static int sub_len(int l) {
    for (int i = 0; i < 3; ++i) l = sub_stage(l);
    return l;
}

static std::vector<float> load_wav16k(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open wav " + path);
    std::vector<uint8_t> d((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (d.size() < 44 || std::memcmp(d.data(), "RIFF", 4) || std::memcmp(d.data() + 8, "WAVE", 4))
        throw std::runtime_error("not a wav");
    uint16_t fmt = 0, ch = 0, bits = 0;
    uint32_t rate = 0, data_off = 0, data_len = 0;
    for (size_t p = 12; p + 8 <= d.size();) {
        uint32_t len;
        std::memcpy(&len, d.data() + p + 4, 4);
        if (!std::memcmp(d.data() + p, "fmt ", 4)) {
            std::memcpy(&fmt, d.data() + p + 8, 2);
            std::memcpy(&ch, d.data() + p + 10, 2);
            std::memcpy(&rate, d.data() + p + 12, 4);
            std::memcpy(&bits, d.data() + p + 22, 2);
        } else if (!std::memcmp(d.data() + p, "data", 4)) {
            data_off = uint32_t(p + 8);
            data_len = len;
            break;
        }
        p += 8 + len + (len & 1);
    }
    const bool s16 = fmt == 1 && bits == 16;
    const bool f32 = fmt == 3 && bits == 32;
    if ((!s16 && !f32) || ch != 1 || rate != 16000 || !data_off)
        throw std::runtime_error("wav must be 16 kHz mono s16 PCM or f32 WAV");
    if (f32) {
        const size_t n = data_len / 4;
        std::vector<float> pcm(n);
        std::memcpy(pcm.data(), d.data() + data_off, n * 4);
        return pcm;
    }
    const size_t n = data_len / 2;
    std::vector<float> pcm(n);
    for (size_t i = 0; i < n; ++i) {
        int16_t s;
        std::memcpy(&s, d.data() + data_off + 2 * i, 2);
        pcm[i] = float(s) / 32768.0f;
    }
    return pcm;
}

// arena of all weights (raw GGUF tensor bytes + computed BN alpha/beta + q/k norms)
static Gguf g_gguf;
static std::vector<uint8_t> g_arena;
static std::map<std::string, Bind> g_wt;

static Bind add_tensor(VkCtx& ctx, const std::string& name) {
    const auto& t = g_gguf.find(name);
    while (g_arena.size() % 256) g_arena.push_back(0);
    Bind b{nullptr, g_arena.size(), t.nbytes};
    const uint8_t* p = g_gguf.ptr(t);
    g_arena.insert(g_arena.end(), p, p + t.nbytes);
    g_wt[name] = b;
    (void)ctx;
    return b;
}
static const Bind& W(const std::string& name) {
    auto it = g_wt.find(name);
    if (it == g_wt.end()) throw std::runtime_error("missing weight " + name);
    return it->second;
}

static void append_f32(const std::string& name, const std::vector<float>& v) {
    while (g_arena.size() % 256) g_arena.push_back(0);
    Bind b{nullptr, g_arena.size(), v.size() * 4};
    const uint8_t* p = reinterpret_cast<const uint8_t*>(v.data());
    g_arena.insert(g_arena.end(), p, p + v.size() * 4);
    g_wt[name] = b;
}

static const float* gguf_f32(const std::string& name, size_t expect_count) {
    const auto& t = g_gguf.find(name);
    if (t.type != 0 || t.nbytes != expect_count * 4) throw std::runtime_error("bad f32 tensor " + name);
    return reinterpret_cast<const float*>(g_gguf.ptr(t));
}

struct RefCompare {
    std::string dir;
    // Pass criterion: relative L2 error <= tol. Default 0.15 sits above the control envelope of
    // stock CPU-backend vs stock Vulkan-backend on the same dumps (rel_l2 ~0.02-0.08 on deep layers,
    // ~0.04 on enc.final); mel / early layers stay at 1e-6..1e-3.
    double tol = 0.15;
    int checked = 0, failed = 0;
    void run(const std::string& name, const float* got, size_t count) {
        if (dir.empty()) return;
        std::string path = dir + "/" + name + ".f32";
        std::ifstream f(path, std::ios::binary);
        if (!f) {
            std::printf("[ref] %-28s MISSING\n", name.c_str());
            return;
        }
        std::vector<float> ref(count);
        if (!f.read(reinterpret_cast<char*>(ref.data()), std::streamsize(count * 4))) {
            std::printf("[ref] %-28s SHORT FILE\n", name.c_str());
            ++failed;
            return;
        }
        double max_abs = 0.0, sum_abs = 0.0, ref_max = 0.0, diff_sq = 0.0, ref_sq = 0.0;
        for (size_t i = 0; i < count; ++i) {
            const double a = got[i], b = ref[i], d = std::fabs(a - b);
            max_abs = std::max(max_abs, d);
            sum_abs += d;
            ref_max = std::max(ref_max, std::fabs(b));
            diff_sq += (a - b) * (a - b);
            ref_sq += b * b;
        }
        const double rel = std::sqrt(diff_sq / (ref_sq + 1e-30));
        const bool ok = rel <= tol;
        ++checked;
        if (!ok) ++failed;
        std::printf("[ref] %-28s max_abs=%.3e mean_abs=%.3e rel_l2=%.3e ref_max=%.2f %s\n", name.c_str(), max_abs,
                    sum_abs / double(count), std::sqrt(diff_sq / (ref_sq + 1e-30)), ref_max,
                    ok ? "ok" : "FAIL");
    }
};

static void rope_tables(float theta, int d, int n_pos, std::vector<float>& out) {
    const int half = d / 2;
    std::vector<float> inv(half);
    for (int i = 0; i < half; ++i) {
        const float e = float(2 * i) / float(d);
        const float p = float(std::pow(double(theta), double(e)));
        inv[i] = 1.0f / p;
    }
    out.assign(size_t(2) * n_pos * d, 0.0f);
    for (int t = 0; t < n_pos; ++t) {
        const float pos = float(t);
        for (int i = 0; i < half; ++i) {
            const float f = pos * inv[i];
            const float cv = float(std::cos(double(f)));
            const float sv = float(std::sin(double(f)));
            out[size_t(t) * d + i] = cv;
            out[size_t(t) * d + i + half] = cv;
            out[size_t(n_pos) * d + size_t(t) * d + i] = sv;
            out[size_t(n_pos) * d + size_t(t) * d + i + half] = sv;
        }
    }
}

static bool stdin_line_ready() {
#ifdef _WIN32
    HANDLE h = GetStdHandle(STD_INPUT_HANDLE);
    DWORD avail = 0;
    return h != INVALID_HANDLE_VALUE && h != nullptr &&
           PeekNamedPipe(h, nullptr, 0, nullptr, &avail, nullptr) && avail > 0;
#else
    return false;
#endif
}

static std::string json_escape(const std::string& in) {
    std::string o;
    o.reserve(in.size() + 8);
    for (unsigned char c : in) {
        if (c == '\\' || c == '"') {
            o.push_back('\\');
            o.push_back(char(c));
        } else if (c == '\n') o += "\\n";
        else if (c == '\r') o += "\\r";
        else if (c == '\t') o += "\\t";
        else if (c < 0x20) {
            char b[8];
            std::snprintf(b, sizeof(b), "\\u%04x", unsigned(c));
            o += b;
        } else o.push_back(char(c));
    }
    return o;
}

struct DebugBlock {
    Buf f1norm, f1sw, f1out, anorm, aout, cnorm, cout, f2norm, f2sw, f2out, out;
};

int main(int argc, char** argv) {
    try {
        const auto t_prog0 = std::chrono::steady_clock::now();
        auto mark = [&]() {
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_prog0).count();
        };
        std::map<std::string, std::vector<double>> tstages;
        auto add_time = [&](const std::string& k, double ms) { tstages[k].push_back(ms); };
        std::string model, wav, refDir, shaderDir = "engine/build/shaders", device = "5500M";
        double tol = 0.15;
        int runs = 3, timingRuns = 1;
        bool prof = false, decode = false, f32gemm = false, singleStep = false, pipeInfo = false, serve = false;
        std::string timingJson;
        std::string style = "verbatim";
        for (int i = 1; i < argc;) {
            const std::string k = argv[i];
            if (k == "--profile") {
                prof = true;
                ++i;
                continue;
            }
            if (k == "--decode") {
                decode = true;
                ++i;
                continue;
            }
            if (k == "--f32-gemm") {
                f32gemm = true;
                ++i;
                continue;
            }
            if (k == "--single-step") {
                singleStep = true;
                ++i;
                continue;
            }
            if (k == "--pipe-info") {
                pipeInfo = true;
                ++i;
                continue;
            }
            if (k == "--serve") {
                serve = true;
                ++i;
                continue;
            }
            const std::string v = argv[i + 1];
            if (k == "--model") model = v;
            else if (k == "--wav") wav = v;
            else if (k == "--ref") refDir = v;
            else if (k == "--shaders") shaderDir = v;
            else if (k == "--device") device = v;
            else if (k == "--runs") runs = std::stoi(v);
            else if (k == "--tol") tol = std::stod(v);
            else if (k == "--timing-runs") timingRuns = std::max(1, std::stoi(v));
            else if (k == "--timing-json") timingJson = v;
            else if (k == "--style") style = v;
            else throw std::runtime_error("unknown arg " + k);
            i += 2;
        }
        if (serve) {
            decode = true;
            runs = 1;
            timingRuns = 1;
        }
        const double EPS = double(2.441406243836042e-10f);  // hp.enc_rms_eps (f32 promoted)
        const float EF = float(2.441406243836042e-10f);
        const int D = 768, FF = 2304, NL = 24, NH = 8, HD = 96, CSUB = 256;

        VkCtx ctx;
        if (pipeInfo) {
            ctx.init(shaderDir, device);
            for (const char* s : {"gemm_q8a", "gemv_q8", "attn", "dec_self_attn", "dec_cross_partial"})
                ctx.dumpPipelineInfo(s);
            return 0;
        }
        if (model.empty() || (!serve && wav.empty())) throw std::runtime_error("need --model and --wav (or --serve)");
        double t_stage = mark();
        ctx.init(shaderDir, device);
        add_time("vulkan_init", mark() - t_stage);
        ctx.profile = prof;
        std::printf("device: %s\n", ctx.devName.c_str());

        t_stage = mark();
        g_gguf.load(model);
        add_time("gguf_load", mark() - t_stage);
        t_stage = mark();
        // ---- load weights into host arena ----
        add_tensor(ctx, "enc.pre_encode.conv.0.weight");
        add_tensor(ctx, "enc.pre_encode.conv.0.bias");
        add_tensor(ctx, "enc.pre_encode.conv.2.weight");
        add_tensor(ctx, "enc.pre_encode.conv.2.bias");
        add_tensor(ctx, "enc.pre_encode.conv.3.weight");
        add_tensor(ctx, "enc.pre_encode.conv.3.bias");
        add_tensor(ctx, "enc.pre_encode.conv.5.weight");
        add_tensor(ctx, "enc.pre_encode.conv.5.bias");
        add_tensor(ctx, "enc.pre_encode.conv.6.weight");
        add_tensor(ctx, "enc.pre_encode.conv.6.bias");
        add_tensor(ctx, "enc.pre_encode.out.weight");
        add_tensor(ctx, "enc.pre_encode.out.bias");
        for (int i = 0; i < NL; ++i) {
            const std::string b = "enc.blocks." + std::to_string(i) + ".";
            for (const char* s : {"ff1.gate_proj.weight", "ff1.gate_proj.bias", "ff1.up_proj.weight",
                                  "ff1.up_proj.bias", "ff1.down_proj.weight", "ff1.down_proj.bias",
                                  "ff2.gate_proj.weight", "ff2.gate_proj.bias", "ff2.up_proj.weight",
                                  "ff2.up_proj.bias", "ff2.down_proj.weight", "ff2.down_proj.bias",
                                  "norm_ff1.weight", "norm_ff2.weight", "norm_attn.weight", "norm_conv.weight",
                                  "attn.linear_q.weight", "attn.linear_k.weight", "attn.linear_v.weight",
                                  "attn.linear_out.weight", "attn.linear_out.bias", "attn.q_norm.weight",
                                  "attn.k_norm.weight", "conv.pointwise1.weight", "conv.pointwise1.bias",
                                  "conv.depthwise.weight", "conv.depthwise.bias", "conv.pointwise2.weight",
                                  "conv.pointwise2.bias", "conv.bn.weight", "conv.bn.bias", "conv.bn.running_mean",
                                  "conv.bn.running_var"}) {
                add_tensor(ctx, b + s);
            }
        }
        add_tensor(ctx, "enc.final_norm.weight");
        add_tensor(ctx, "enc_dec_proj.weight");
        // computed per-block buffers: BN alpha/beta [2*D] and q/k norm weights [2*HD]
        const double bn_eps = double(9.999999747378752e-06f);
        for (int i = 0; i < NL; ++i) {
            const std::string b = "enc.blocks." + std::to_string(i) + ".";
            const float* gamma = gguf_f32(b + "conv.bn.weight", D);
            const float* beta = gguf_f32(b + "conv.bn.bias", D);
            const float* mean = gguf_f32(b + "conv.bn.running_mean", D);
            const float* var = gguf_f32(b + "conv.bn.running_var", D);
            std::vector<float> bn(size_t(2) * D);
            for (int c = 0; c < D; ++c) {
                const double alpha = double(gamma[c]) / std::sqrt(double(var[c]) + bn_eps);
                bn[c] = float(alpha);
                bn[D + c] = float(double(beta[c]) - double(mean[c]) * alpha);
            }
            append_f32("bn." + std::to_string(i), bn);
            const float* qn = gguf_f32(b + "attn.q_norm.weight", HD);
            const float* kn = gguf_f32(b + "attn.k_norm.weight", HD);
            std::vector<float> norms(size_t(2) * HD);
            std::memcpy(norms.data(), qn, HD * 4);
            std::memcpy(norms.data() + HD, kn, HD * 4);
            append_f32("qn." + std::to_string(i), norms);
        }
        if (decode) {
            add_tensor(ctx, "dec.embed.token.weight");
            add_tensor(ctx, "dec.final_norm.weight");
            for (int l = 0; l < 4; ++l) {
                const std::string b = "dec.blocks." + std::to_string(l) + ".";
                // self q/k/v and ffn gate/up are only ever read through the packed copies below, so
                // don't upload the raw tensors too (saves ~34 MiB of arena).
                for (const char* s : {"norm_self.weight", "self_attn.out.weight", "self_attn.q_norm.weight",
                                      "self_attn.k_norm.weight", "norm_cross.weight", "cross_attn.q.weight",
                                      "cross_attn.k.weight", "cross_attn.v.weight", "cross_attn.out.weight",
                                      "cross_attn.q_norm.weight", "cross_attn.k_norm.weight", "norm_ff.weight",
                                      "ffn.down_proj.weight"}) {
                    add_tensor(ctx, b + s);
                }
            }
            // packed per-token projections: q||k||v (2048 rows) and gate||up (6144 rows)
            auto pack_tensors = [&](const std::string& name, const std::vector<std::string>& srcs) {
                while (g_arena.size() % 256) g_arena.push_back(0);
                Bind b{nullptr, g_arena.size(), 0};
                for (const auto& nm : srcs) {
                    const auto& t = g_gguf.find(nm);
                    const uint8_t* p = g_gguf.ptr(t);
                    g_arena.insert(g_arena.end(), p, p + t.nbytes);
                    b.range += t.nbytes;
                }
                g_wt[name] = b;
            };
            for (int l = 0; l < 4; ++l) {
                const std::string b = "dec.blocks." + std::to_string(l) + ".";
                pack_tensors("decpack." + std::to_string(l) + ".self_qkv",
                             {b + "self_attn.q.weight", b + "self_attn.k.weight", b + "self_attn.v.weight"});
                pack_tensors("decpack." + std::to_string(l) + ".ff_gu",
                             {b + "ffn.gate_proj.weight", b + "ffn.up_proj.weight"});
            }
        }
        add_time("weight_arena_build", mark() - t_stage);
        t_stage = mark();
        Buf arena = ctx.makeBuf(g_arena.size());
        ctx.upload(arena, g_arena.data(), g_arena.size());
        for (auto& kv : g_wt) kv.second.b = &arena;
        std::printf("weights arena: %.1f MiB\n", double(g_arena.size()) / (1024.0 * 1024.0));
        g_arena.clear();
        g_arena.shrink_to_fit();
        // tokenizer/prompt metadata is already copied out of gguf, so drop the ~503 MiB raw file
        // buffer now instead of keeping it around for the whole process.
        g_gguf.data.clear();
        g_gguf.data.shrink_to_fit();
        add_time("weights_upload", mark() - t_stage);

        FILE* proto = nullptr;
        if (serve) {
#ifdef _WIN32
            const int protoFd = _dup(_fileno(stdout));
            if (protoFd < 0 || !(proto = _fdopen(protoFd, "wb"))) throw std::runtime_error("serve: dup stdout failed");
            _dup2(_fileno(stderr), _fileno(stdout));
#else
            proto = stdout;
#endif
            std::setvbuf(proto, nullptr, _IONBF, 0);
        }
        MelFrontend melFb;
        Tokenizer baseTk;
        baseTk.pieces = g_gguf.tok_tokens;
        baseTk.types = g_gguf.tok_types;
        baseTk.eos = g_gguf.eos_id;
        if (baseTk.pieces.size() != 16384 || baseTk.types.size() != 16384)
            throw std::runtime_error("tokenizer missing/short in GGUF");
        if (serve) {
            std::printf("serve mode: model loaded on %s\n", ctx.devName.c_str());
            std::fprintf(proto, "{\"ready\":true,\"device\":\"%s\"}\n", json_escape(ctx.devName).c_str());
            std::fflush(proto);
        }
        for (;;) {
            std::string reqWav = wav, reqStyle = style;
            if (serve) {
                std::string line;
                if (!std::getline(std::cin, line)) break;
                if (!line.empty() && line.back() == '\r') line.pop_back();
                if (line == "quit") break;
                if (line == "cancel") continue;
                const size_t tab = line.find('\t');
                if (tab == std::string::npos) {
                    std::fprintf(proto, "{\"ok\":false,\"error\":\"bad request\"}\n");
                    std::fflush(proto);
                    continue;
                }
                reqStyle = line.substr(0, tab);
                reqWav = line.substr(tab + 1);
            }
            wav = reqWav;
            style = reqStyle;
            if (wav.empty()) throw std::runtime_error("need --wav (or --serve)");
            tstages.clear();
            ctx.useCmd(0);
            const size_t reqAllocBase = ctx.allocMark();
            const double t_req0 = mark();
            std::string out_text;
            bool cancelled = false;
            auto poll_cancel = [&]() {
                if (!serve || cancelled) return cancelled;
                if (!stdin_line_ready()) return false;
                std::string l;
                if (!std::getline(std::cin, l)) return false;
                if (!l.empty() && l.back() == '\r') l.pop_back();
                if (l == "cancel") cancelled = true;
                return cancelled;
            };
            // ---- wav + mel ----
            t_stage = mark();
            const std::vector<float> pcm = load_wav16k(wav);
            add_time("wav_load", mark() - t_stage);
            std::vector<float> mel;
            int T_mel = 0;
        for (int r = 0; r < timingRuns; ++r) {
            const double tm = mark();
            melFb.compute(pcm.data(), pcm.size(), mel, T_mel);
            add_time("mel", mark() - tm);
        }
        const int L = int(pcm.size() / 160);
        const int T = sub_len(T_mel), T_valid = sub_len(L);
        const int T0 = sub_stage(T_mel), T1 = sub_stage(T0), T2 = sub_stage(T1);
        const int v0 = sub_stage(L), v1 = sub_stage(v0), v2 = sub_stage(v1);
        std::printf("samples=%zu T_mel=%d L=%d | T=%d T_valid=%d | stages T0=%d T1=%d T2=%d valid=%d,%d,%d\n",
                    pcm.size(), T_mel, L, T, T_valid, T0, T1, T2, v0, v1, v2);
        if (T != T2 || T_valid != v2) throw std::runtime_error("subsample dim mismatch");
        if (T > 512) throw std::runtime_error("T > 512 not supported (attention shared memory)");

        RefCompare ref;
        ref.dir = refDir;
        ref.tol = tol;
        if (!refDir.empty()) ref.run("enc.mel.in", mel.data(), size_t(128) * T_mel);

        // ---- activations & uploads ----
        t_stage = mark();
        auto sz = [](size_t floats) { return floats * 4; };
        Buf melT = ctx.makeBuf(sz(size_t(T_mel) * 128));
        Buf subA = ctx.makeBuf(sz(size_t(T0) * 64 * CSUB));
        Buf subB = ctx.makeBuf(sz(size_t(T1) * 32 * CSUB));
        Buf preFlat = ctx.makeBuf(sz(size_t(T) * 4096));
        Buf preEnc = ctx.makeBuf(sz(size_t(T) * D));
        Buf qA = ctx.makeBuf(size_t(T) * 128 * 34 + 64);  // quantized activation blocks (max K=4096)
        const size_t szD = sz(size_t(T) * D);
        const size_t szFF = sz(size_t(T) * FF);
        Buf x = ctx.makeBuf(szD), h = ctx.makeBuf(szD), tmp = ctx.makeBuf(szD);
        Buf qin = ctx.makeBuf(szD), kin = ctx.makeBuf(szD), vin = ctx.makeBuf(szD);
        Buf qo = ctx.makeBuf(szD), ko = ctx.makeBuf(szD), vo = ctx.makeBuf(szD);
        Buf attnO = ctx.makeBuf(szD);
        Buf gate = ctx.makeBuf(szFF), up = ctx.makeBuf(szFF), sw = ctx.makeBuf(szFF);
        Buf c1 = ctx.makeBuf(sz(size_t(T) * 2 * D));
        Buf c2 = ctx.makeBuf(szD), c3 = ctx.makeBuf(szD);
        Buf fin = ctx.makeBuf(szD), encDec = ctx.makeBuf(sz(size_t(T) * 1024));

        std::map<int, DebugBlock> dbg;
        Buf dbgPre, dbgFinal, dbgEncDec;
        const int dbgBlocks[] = {0, 8, 18, 23};
        if (!refDir.empty()) {
            dbgPre = ctx.makeBuf(szD);
            dbgFinal = ctx.makeBuf(szD);
            dbgEncDec = ctx.makeBuf(sz(size_t(T) * 1024));
        }
        for (int bi : dbgBlocks) {
            if (refDir.empty()) break;
            DebugBlock d;
            d.f1norm = ctx.makeBuf(szD);
            d.f1sw = ctx.makeBuf(szFF);
            d.f1out = ctx.makeBuf(szD);
            d.anorm = ctx.makeBuf(szD);
            d.aout = ctx.makeBuf(szD);
            d.cnorm = ctx.makeBuf(szD);
            d.cout = ctx.makeBuf(szD);
            d.f2norm = ctx.makeBuf(szD);
            d.f2sw = ctx.makeBuf(szFF);
            d.f2out = ctx.makeBuf(szD);
            d.out = ctx.makeBuf(szD);
            dbg[bi] = d;
        }

        add_time("alloc", mark() - t_stage);
        t_stage = mark();
        // host -> device inputs
        std::vector<float> melT_h(size_t(T_mel) * 128);
        for (int f = 0; f < 128; ++f)
            for (int t = 0; t < T_mel; ++t) melT_h[size_t(t) * 128 + f] = mel[size_t(f) * T_mel + t];
        ctx.upload(melT, melT_h.data(), melT_h.size() * 4);
        std::vector<float> rope;
        rope_tables(10000.0f, HD, T, rope);
        Buf ropeBuf = ctx.makeBuf(rope.size() * 4);
        ctx.upload(ropeBuf, rope.data(), rope.size() * 4);

        add_time("upload_mel_rope", mark() - t_stage);
        t_stage = mark();
        // ---- record the encoder command buffer ----
        ctx.beginRecord();
        auto do_copy = [&](const Buf& src, const Buf& dst, size_t bytes) {
            if (refDir.empty()) return;
            ctx.copyBuf(src, 0, dst, 0, bytes);
        };
        auto linear_q8_f32 = [&](const Buf& A, const std::string& wname, const std::string& bname, const Buf& Cout,
                                 uint32_t M, uint32_t N, uint32_t K, bool sync = true) {
            PC pc;
            pc.v[0] = M;
            pc.v[1] = N;
            pc.v[2] = K;
            pc.v[3] = bname.empty() ? 0u : 1u;
            std::vector<Bind> binds = {Bind{&A, 0, 0}, W(wname), Bind{&Cout, 0, 0},
                                       bname.empty() ? W(wname) : W(bname)};
            ctx.dispatch("linear_q8", binds, pc.v, 16, divup(N, 64), divup(M, 64), 1, sync);
        };
        auto linear_q8 = [&](const Buf& A, const std::string& wname, const std::string& bname, const Buf& Cout,
                             uint32_t M, uint32_t N, uint32_t K, bool sync = true) {
            if (f32gemm) {
                linear_q8_f32(A, wname, bname, Cout, M, N, K);
                return;
            }
            // M3 path: quantize activations to Q8_0, then int8-dot GEMM (dotPacked4x8EXT)
            if ((K & 63u) != 0) throw std::runtime_error("gemm_q8a needs K % 64 == 0");
            PC qp;
            qp.v[0] = M;
            qp.v[1] = K;
            ctx.dispatch("quant_q8", {Bind{&A, 0, 0}, Bind{&qA, 0, 0}}, qp.v, 8,
                         divup(M * (K >> 5), 8), 1, 1);
            PC pc;
            pc.v[0] = M;
            pc.v[1] = N;
            pc.v[2] = K;
            pc.v[3] = bname.empty() ? 0u : 1u;
            const bool shortM = M <= 64;
            ctx.dispatch(shortM ? "gemm_q8a_m32" : "gemm_q8a",
                         {Bind{&qA, 0, 0}, W(wname), Bind{&Cout, 0, 0}, bname.empty() ? W(wname) : W(bname)}, pc.v, 16,
                         divup(N, 64), shortM ? divup(M, 32) : divup(M, 64), 1, sync);
        };
        auto linear_q8_pre = [&](const Buf& A, const std::string& wname, const std::string& bname, const Buf& Cout,
                                 uint32_t M, uint32_t N, uint32_t K, bool sync = true) {
            if (f32gemm) {
                linear_q8_f32(A, wname, bname, Cout, M, N, K);
                return;
            }
            if ((K & 63u) != 0) throw std::runtime_error("gemm_q8a needs K % 64 == 0");
            PC pc;
            pc.v[0] = M;
            pc.v[1] = N;
            pc.v[2] = K;
            pc.v[3] = bname.empty() ? 0u : 1u;
            const bool shortM = M <= 64;
            ctx.dispatch(shortM ? "gemm_q8a_m32" : "gemm_q8a",
                         {Bind{&qA, 0, 0}, W(wname), Bind{&Cout, 0, 0}, bname.empty() ? W(wname) : W(bname)}, pc.v, 16,
                         divup(N, 64), shortM ? divup(M, 32) : divup(M, 64), 1, sync);
        };
        auto linear_f32 = [&](const Buf& A, const std::string& wname, const std::string& bname, const Buf& Cout,
                              uint32_t M, uint32_t N, uint32_t K) {
            PC pc;
            pc.v[0] = M;
            pc.v[1] = N;
            pc.v[2] = K;
            pc.v[3] = 1u;
            ctx.dispatch("linear_f32", {Bind{&A, 0, 0}, W(wname), Bind{&Cout, 0, 0}, W(bname)}, pc.v, 16, divup(N, 64),
                         divup(M, 64), 1);
        };
        auto rmsnorm = [&](const Buf& X, const std::string& wname, const Buf& Y, uint32_t M, uint32_t C) {
            PC pc;
            pc.v[0] = M;
            pc.v[1] = C;
            pc.v[2] = fbits(EF);
            ctx.dispatch("rmsnorm", {Bind{&X, 0, 0}, W(wname), Bind{&Y, 0, 0}}, pc.v, 12, M, 1, 1);
        };
        auto swiglu = [&](const Buf& G, const Buf& U, const Buf& Out, uint32_t count) {
            PC pc;
            pc.v[0] = count;
            ctx.dispatch("swiglu", {Bind{&G, 0, 0}, Bind{&U, 0, 0}, Bind{&Out, 0, 0}}, pc.v, 4, divup(count, 256), 1, 1);
        };
        // fused norm/swiglu + quantize straight into qA; f32 copy only written when dumping (refDir)
        const uint32_t writeY = refDir.empty() ? 0u : 1u;
        auto rmsnorm_q8 = [&](const Buf& X, const std::string& wname, const Buf& Y, uint32_t M, uint32_t C) {
            PC pc;
            pc.v[0] = M;
            pc.v[1] = C;
            pc.v[2] = fbits(EF);
            pc.v[3] = writeY;
            ctx.dispatch("rmsnorm_q8", {Bind{&X, 0, 0}, W(wname), Bind{&Y, 0, 0}, Bind{&qA, 0, 0}}, pc.v, 16, M, 1, 1);
        };
        auto swiglu_q8 = [&](const Buf& G, const Buf& U, const Buf& Out, uint32_t count) {
            PC pc;
            pc.v[0] = count;
            pc.v[1] = writeY;
            ctx.dispatch("swiglu_q8", {Bind{&G, 0, 0}, Bind{&U, 0, 0}, Bind{&Out, 0, 0}, Bind{&qA, 0, 0}}, pc.v, 8,
                         divup(count, 256), 1, 1);
        };
        auto residual = [&](const Buf& X, const Buf& Y, uint32_t count, float scale) {
            PC pc;
            pc.v[0] = count;
            pc.v[1] = fbits(scale);
            ctx.dispatch("residual", {Bind{&X, 0, 0}, Bind{&Y, 0, 0}}, pc.v, 8, divup(count, 256), 1, 1);
        };
        // residual into x + rmsnorm_q8(y/qA) in one dispatch (f32-gemm keeps the two-op path)
        auto residual_norm_q8 = [&](const Buf& R, float scale, const std::string& wname, const Buf& H, uint32_t M,
                                    uint32_t C) {
            if (f32gemm) {
                residual(x, R, M * C, scale);
                rmsnorm(x, wname, H, M, C);
            } else {
                PC pc;
                pc.v[0] = M;
                pc.v[1] = C;
                pc.v[2] = fbits(EF);
                pc.v[3] = fbits(scale);
                pc.v[4] = writeY;
                ctx.dispatch("residual_rmsnorm_q8",
                             {Bind{&x, 0, 0}, Bind{&R, 0, 0}, W(wname), Bind{&H, 0, 0}, Bind{&qA, 0, 0}}, pc.v, 20, M, 1,
                             1);
            }
        };

        // ---- pre-encode / subsampling ----
        {
            const uint32_t total0 = uint32_t(T0) * 64u * CSUB;
            PC pc;
            pc.v[0] = T_mel;
            pc.v[1] = 128;
            pc.v[2] = T0;
            pc.v[3] = 64;
            pc.v[4] = v0;
            pc.v[5] = CSUB;
            ctx.dispatch("conv0", {Bind{&melT, 0, 0}, W("enc.pre_encode.conv.0.weight"),
                                   W("enc.pre_encode.conv.0.bias"), Bind{&subA, 0, 0}},
                         pc.v, 24, divup(total0, 256), 1, 1);
            // dw stage 0: subA -> subB
            const uint32_t total1 = uint32_t(T1) * 32u * CSUB;
            PC pcd;
            pcd.v[0] = T0;
            pcd.v[1] = 64;
            pcd.v[2] = T1;
            pcd.v[3] = 32;
            pcd.v[4] = v1;
            pcd.v[5] = CSUB;
            ctx.dispatch("dwconv2d", {Bind{&subA, 0, 0}, W("enc.pre_encode.conv.2.weight"),
                                      W("enc.pre_encode.conv.2.bias"), Bind{&subB, 0, 0}},
                         pcd.v, 24, divup(total1, 256), 1, 1);
            linear_f32(subB, "enc.pre_encode.conv.3.weight", "enc.pre_encode.conv.3.bias", subA, uint32_t(T1) * 32, 256,
                       256);
            {
                PC p;
                p.v[0] = total1;
                p.v[1] = 32 * CSUB;
                p.v[2] = v1;
                ctx.dispatch("mask_silu", {Bind{&subA, 0, 0}, Bind{&subB, 0, 0}}, p.v, 12, divup(total1, 256), 1, 1);
            }
            // dw stage 1: subB -> subA
            const uint32_t total2 = uint32_t(T) * 16u * CSUB;
            PC pcd2;
            pcd2.v[0] = T1;
            pcd2.v[1] = 32;
            pcd2.v[2] = T;
            pcd2.v[3] = 16;
            pcd2.v[4] = v2;
            pcd2.v[5] = CSUB;
            ctx.dispatch("dwconv2d", {Bind{&subB, 0, 0}, W("enc.pre_encode.conv.5.weight"),
                                      W("enc.pre_encode.conv.5.bias"), Bind{&subA, 0, 0}},
                         pcd2.v, 24, divup(total2, 256), 1, 1);
            linear_f32(subA, "enc.pre_encode.conv.6.weight", "enc.pre_encode.conv.6.bias", subB, uint32_t(T) * 16, 256,
                       256);
            {
                PC p;
                p.v[0] = total2;
                p.v[1] = 16 * CSUB;
                p.v[2] = v2;
                ctx.dispatch("mask_silu", {Bind{&subB, 0, 0}, Bind{&subA, 0, 0}}, p.v, 12, divup(total2, 256), 1, 1);
            }
            {
                PC p;
                p.v[0] = T;
                p.v[1] = 16;
                p.v[2] = CSUB;
                ctx.dispatch("reorder", {Bind{&subA, 0, 0}, Bind{&preFlat, 0, 0}}, p.v, 12, divup(total2, 256), 1, 1);
            }
            linear_q8(preFlat, "enc.pre_encode.out.weight", "enc.pre_encode.out.bias", preEnc, T, D,
                      4096);
        }
        ctx.copyBuf(preEnc, 0, x, 0, szD);
        do_copy(preEnc, dbgPre, szD);

        // ---- 24 encoder blocks ----
        const float kq_scale = float(std::pow(double(HD), -0.5));
        DebugBlock* prevDbg = nullptr;
        for (int il = 0; il < NL; ++il) {
            const std::string b = "enc.blocks." + std::to_string(il) + ".";
            DebugBlock* d = (!refDir.empty() && dbg.count(il)) ? &dbg[il] : nullptr;
            // FF1: block 0 norms the encoder input; later blocks fuse the previous FF2 residual into it
            if (il == 0) {
                if (f32gemm) rmsnorm(x, b + "norm_ff1.weight", h, T, D);
                else rmsnorm_q8(x, b + "norm_ff1.weight", h, T, D);
            } else {
                residual_norm_q8(tmp, 0.5f, b + "norm_ff1.weight", h, T, D);
                if (prevDbg) do_copy(x, prevDbg->out, szD);
            }
            if (d) do_copy(h, d->f1norm, szD);
            // gate/up are independent (same qA input, different outputs) -> overlap, one barrier at the end
            linear_q8_pre(h, b + "ff1.gate_proj.weight", b + "ff1.gate_proj.bias", gate, T, FF, D, false);
            linear_q8_pre(h, b + "ff1.up_proj.weight", b + "ff1.up_proj.bias", up, T, FF, D);
            if (f32gemm) swiglu(gate, up, sw, uint32_t(T) * FF);
            else swiglu_q8(gate, up, sw, uint32_t(T) * FF);
            if (d) do_copy(sw, d->f1sw, szFF);
            linear_q8_pre(sw, b + "ff1.down_proj.weight", b + "ff1.down_proj.bias", tmp, T, D, FF);
            if (d) do_copy(tmp, d->f1out, szD);
            // attention (residual from FF1 fused into norm_attn)
            residual_norm_q8(tmp, 0.5f, b + "norm_attn.weight", h, T, D);
            if (d) do_copy(h, d->anorm, szD);
            // q/k/v also read the same qA and write disjoint buffers -> one group, one barrier
            linear_q8_pre(h, b + "attn.linear_q.weight", "", qin, T, D, D, false);
            linear_q8_pre(h, b + "attn.linear_k.weight", "", kin, T, D, D, false);
            linear_q8_pre(h, b + "attn.linear_v.weight", "", vin, T, D, D);
            {
                PC p;
                p.v[0] = T;
                p.v[1] = NH;
                p.v[2] = HD;
                p.v[3] = fbits(EF);
                ctx.dispatch("qk_norm_rope",
                             {Bind{&qin, 0, 0}, Bind{&kin, 0, 0}, Bind{&vin, 0, 0}, Bind{&qo, 0, 0}, Bind{&ko, 0, 0},
                              Bind{&vo, 0, 0}, W("qn." + std::to_string(il)), Bind{&ropeBuf, 0, 0}},
                             p.v, 16, NH, T, 1);
            }
            {
                PC p;
                p.v[0] = T;
                p.v[1] = T_valid;
                p.v[2] = NH;
                p.v[3] = HD;
                p.v[4] = fbits(kq_scale);
                ctx.dispatch("attn", {Bind{&qo, 0, 0}, Bind{&ko, 0, 0}, Bind{&vo, 0, 0}, Bind{&attnO, 0, 0}}, p.v,
                             20, NH, divup(T, 16), 1);
            }
            linear_q8(attnO, b + "attn.linear_out.weight", b + "attn.linear_out.bias", tmp, T, D, D);
            if (d) do_copy(tmp, d->aout, szD);
            // conv module (residual from attn fused into norm_conv)
            residual_norm_q8(tmp, 1.0f, b + "norm_conv.weight", h, T, D);
            if (d) do_copy(h, d->cnorm, szD);
            linear_q8_pre(h, b + "conv.pointwise1.weight", b + "conv.pointwise1.bias", c1, T, 2 * D, D);
            {
                PC p;
                p.v[0] = T;
                p.v[1] = D;
                p.v[2] = T_valid;
                ctx.dispatch("glu_mask", {Bind{&c1, 0, 0}, Bind{&c2, 0, 0}}, p.v, 12, divup(uint32_t(T) * D, 256), 1, 1);
            }
            {
                PC p;
                p.v[0] = T;
                p.v[1] = D;
                ctx.dispatch("dwconv1d",
                             {Bind{&c2, 0, 0}, W(b + "conv.depthwise.weight"), W(b + "conv.depthwise.bias"),
                              W("bn." + std::to_string(il)), Bind{&c3, 0, 0}},
                             p.v, 8, divup(uint32_t(T) * D, 256), 1, 1);
            }
            linear_q8(c3, b + "conv.pointwise2.weight", b + "conv.pointwise2.bias", tmp, T, D, D);
            if (d) do_copy(tmp, d->cout, szD);
            // FF2 (residual from conv fused into norm_ff2)
            residual_norm_q8(tmp, 1.0f, b + "norm_ff2.weight", h, T, D);
            if (d) do_copy(h, d->f2norm, szD);
            linear_q8_pre(h, b + "ff2.gate_proj.weight", b + "ff2.gate_proj.bias", gate, T, FF, D, false);
            linear_q8_pre(h, b + "ff2.up_proj.weight", b + "ff2.up_proj.bias", up, T, FF, D);
            if (f32gemm) swiglu(gate, up, sw, uint32_t(T) * FF);
            else swiglu_q8(gate, up, sw, uint32_t(T) * FF);
            if (d) do_copy(sw, d->f2sw, szFF);
            linear_q8_pre(sw, b + "ff2.down_proj.weight", b + "ff2.down_proj.bias", tmp, T, D, FF);
            if (d) do_copy(tmp, d->f2out, szD);
            prevDbg = d;  // residual + next norm_ff1 (or final norm) fuses at the top of the next step
        }
        // final residual + norm + encoder->decoder projection
        if (f32gemm) {
            residual(x, tmp, uint32_t(T) * D, 0.5f);
            if (prevDbg) do_copy(x, prevDbg->out, szD);
            rmsnorm(x, "enc.final_norm.weight", fin, T, D);
            do_copy(fin, dbgFinal, szD);
            linear_q8(fin, "enc_dec_proj.weight", "", encDec, T, 1024, D);
        } else {
            residual_norm_q8(tmp, 0.5f, "enc.final_norm.weight", fin, T, D);
            if (prevDbg) do_copy(x, prevDbg->out, szD);
            do_copy(fin, dbgFinal, szD);
            linear_q8_pre(fin, "enc_dec_proj.weight", "", encDec, T, 1024, D);
        }
        ctx.endRecord();
        add_time("encoder_graph_record", mark() - t_stage);
        double total_wall = 0.0;
        size_t out_tokens = 0;

        // ---- run + timing ----
        if (!serve) ctx.submit();  // warmup submit only for standalone timing
        std::vector<double> gm, hm;
        for (int i = 0; i < runs; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            ctx.submit();
            const auto t1 = std::chrono::steady_clock::now();
            gm.push_back(ctx.lastGpuMs());
            hm.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        std::sort(gm.begin(), gm.end());
        std::sort(hm.begin(), hm.end());
        std::printf("encode: gpu_median=%.3f ms host_median=%.3f ms (runs=%d, T=%d)\n", gm[gm.size() / 2],
                    hm[hm.size() / 2], runs, T);
        tstages["encode_gpu"] = gm;
        tstages["encode_host"] = hm;
        if (prof && ctx.qidx) {
            const auto ts = ctx.readTs(ctx.qidx);
            std::map<std::string, std::pair<double, int>> agg;
            for (uint32_t i = 0; i < ctx.qidx / 2; ++i) {
                auto& a = agg[ctx.profNames[i]];
                a.first += ts[2 * i + 1] - ts[2 * i];
                a.second += 1;
            }
            std::vector<std::pair<double, std::string>> rows;
            double total = 0;
            for (const auto& kv : agg) {
                total += kv.second.first;
                rows.push_back({kv.second.first, kv.first + " x" + std::to_string(kv.second.second)});
            }
            std::sort(rows.begin(), rows.end(), [](auto& a, auto& b) { return a.first > b.first; });
            std::printf("profile (sum %.2f ms):\n", total);
            for (size_t i = 0; i < rows.size() && i < 12; ++i)
                std::printf("  %-24s %8.2f ms\n", rows[i].second.c_str(), rows[i].first);
        }

        // ---- parity checks vs reference dumps ----
        if (!refDir.empty()) {
            auto dlCheck = [&](const Buf& b, const std::string& name, size_t count) {
                std::vector<float> host(count);
                ctx.download(b, host.data(), count * 4);
                ref.run(name, host.data(), count);
            };
            dlCheck(preEnc, "enc.pre_encode.out", size_t(T) * D);
            for (int bi : dbgBlocks) {
                const DebugBlock& d = dbg[bi];
                const std::string p = "enc.block." + std::to_string(bi) + ".";
                dlCheck(d.f1norm, p + "ff1.norm", size_t(T) * D);
                dlCheck(d.f1sw, p + "ff1.swiglu", size_t(T) * FF);
                dlCheck(d.f1out, p + "ff1.out", size_t(T) * D);
                dlCheck(d.anorm, p + "attn.norm", size_t(T) * D);
                dlCheck(d.aout, p + "attn.out", size_t(T) * D);
                dlCheck(d.cnorm, p + "conv.norm", size_t(T) * D);
                dlCheck(d.cout, p + "conv.out", size_t(T) * D);
                dlCheck(d.f2norm, p + "ff2.norm", size_t(T) * D);
                dlCheck(d.f2sw, p + "ff2.swiglu", size_t(T) * FF);
                dlCheck(d.f2out, p + "ff2.out", size_t(T) * D);
                dlCheck(d.out, p + "out", size_t(T) * D);
            }
            dlCheck(fin, "enc.final", size_t(T) * D);
            dlCheck(encDec, "enc_dec_proj.out", size_t(T) * 1024);
            std::printf("parity: %d/%d tensors within tol=%.3g\n", ref.checked - ref.failed, ref.checked, tol);
            if (ref.failed) return 1;
        }

        // ================= M2: decoder + greedy loop + tokenizer =================
        if (decode && !cancelled) poll_cancel();
        if (decode && !cancelled) {
            const Tokenizer& tk = baseTk;
            auto find_str = [](const std::vector<std::string>& v, const std::string& s) {
                for (size_t i = 0; i < v.size(); ++i)
                    if (v[i] == s) return int(i);
                return -1;
            };
            const int si = find_str(g_gguf.prompt_styles, style);
            const int li = find_str(g_gguf.prompt_languages, "en");
            if (si < 0 || li < 0 || g_gguf.prompt_prefix.empty() || size_t(si) >= g_gguf.prompt_style_ids.size() ||
                size_t(li) >= g_gguf.prompt_lang_ids.size())
                throw std::runtime_error("prompt metadata missing in GGUF (style=" + style + ")");
            std::vector<int32_t> prompt = g_gguf.prompt_prefix;
            prompt.push_back(g_gguf.prompt_style_ids[size_t(si)]);
            prompt.push_back(g_gguf.prompt_lang_ids[size_t(li)]);
            const int cap = g_gguf.max_length > 0 ? g_gguf.max_length : 512;

            const int decH = 8, decHkv = 4, decHd = 128, decD = 1024, decFF = 3072, vocab = 16384;
            const float kq_dec_scale = float(std::pow(double(decHd), -0.5));
            auto bsz = [](size_t floats) { return floats * 4; };
            const int npos = std::max(cap, 512);
            std::vector<float> decRopeH;
            rope_tables(10000.0f, decHd, npos, decRopeH);
            Buf decRope = ctx.makeBuf(bsz(decRopeH.size()));
            ctx.upload(decRope, decRopeH.data(), bsz(decRopeH.size()));

            // cross-attention K/V caches derived from the encoder output (T rows, first T_valid used)
            const size_t crossLayer = size_t(decH) * T * decHd;
            Buf crossK = ctx.makeBuf(bsz(4 * crossLayer));
            Buf crossV = ctx.makeBuf(bsz(4 * crossLayer));
            const int nchunks = std::max(1, int(divup(uint32_t(T_valid), 64)));
            Buf crossPartO = ctx.makeBuf(bsz(size_t(decH) * nchunks * decHd));
            Buf crossStats = ctx.makeBuf(bsz(size_t(2) * decH * nchunks));
            Buf crossTmpK = ctx.makeBuf(bsz(size_t(T) * decD));
            Buf crossTmpV = ctx.makeBuf(bsz(size_t(T) * decD));
            // self-attention caches [layer][Hkv][cap][hd]
            const size_t selfLayer = size_t(decHkv) * npos * decHd;
            Buf selfK = ctx.makeBuf(bsz(4 * selfLayer));
            Buf selfV = ctx.makeBuf(bsz(4 * selfLayer));
            // per-token working buffers
            Buf decX = ctx.makeBuf(bsz(decD));
            Buf decHbuf = ctx.makeBuf(bsz(decD));
            Buf decTmp = ctx.makeBuf(bsz(decD));
            Buf selfO = ctx.makeBuf(bsz(decD));
            Buf qin = ctx.makeBuf(bsz(decD));
            Buf kin = ctx.makeBuf(bsz(decHkv * decHd));
            Buf vin = ctx.makeBuf(bsz(decHkv * decHd));
            Buf qproc = ctx.makeBuf(bsz(decD));
            Buf kproc = ctx.makeBuf(bsz(decHkv * decHd));
            Buf dgate = ctx.makeBuf(bsz(decFF));
            Buf dup = ctx.makeBuf(bsz(decFF));
            Buf dsw = ctx.makeBuf(bsz(decFF));
            Buf dlogits = ctx.makeBuf(bsz(vocab));
            Buf dargmax = ctx.makeBuf(4);

            const double t_xrec = mark();
            ctx.resetDescPool();
            ctx.beginRecord();
            // encDec is shared by all 8 cross K/V projections: quantize it once and reuse the Q8xQ8
            // GEMM path (was 8x f32-dequant linears ~7 ms at T=436). --f32-gemm keeps the old path.
            if (!f32gemm) {
                PC qp;
                qp.v[0] = T;
                qp.v[1] = decD;
                ctx.dispatch("quant_q8", {Bind{&encDec, 0, 0}, Bind{&qA, 0, 0}}, qp.v, 8,
                             divup(uint32_t(T) * (decD >> 5), 8), 1, 1);
            }
            for (int l = 0; l < 4; ++l) {
                const std::string b = "dec.blocks." + std::to_string(l) + ".";
                // k and v projections read the same input -> overlap, then the two norms overlap too
                if (f32gemm) {
                    linear_q8_f32(encDec, b + "cross_attn.k.weight", "", crossTmpK, T, decD, decD, false);
                    linear_q8_f32(encDec, b + "cross_attn.v.weight", "", crossTmpV, T, decD, decD);
                } else {
                    linear_q8_pre(encDec, b + "cross_attn.k.weight", "", crossTmpK, T, decD, decD, false);
                    linear_q8_pre(encDec, b + "cross_attn.v.weight", "", crossTmpV, T, decD, decD);
                }
                {
                    PC p;
                    p.v[0] = T;
                    p.v[1] = decH;
                    p.v[2] = decHd;
                    p.v[3] = 1;
                    p.v[4] = fbits(EF);
                    ctx.dispatch("dec_heads_norm",
                                 {Bind{&crossTmpK, 0, 0}, W(b + "cross_attn.k_norm.weight"),
                                  Bind{&crossK, l * crossLayer * 4, crossLayer * 4}},
                                 p.v, 20, divup(uint32_t(T) * decH * decHd, 256), 1, 1, false);
                }
                {
                    PC p;
                    p.v[0] = T;
                    p.v[1] = decH;
                    p.v[2] = decHd;
                    p.v[3] = 0;
                    p.v[4] = fbits(EF);
                    ctx.dispatch("dec_heads_norm",
                                 {Bind{&crossTmpV, 0, 0}, W(b + "cross_attn.q_norm.weight"),
                                  Bind{&crossV, l * crossLayer * 4, crossLayer * 4}},
                                 p.v, 20, divup(uint32_t(T) * decH * decHd, 256), 1, 1);
                }
            }
            ctx.endRecord();
            add_time("crosskv_record", mark() - t_xrec);
            std::vector<double> xg, xh;
            for (int r = 0; r < timingRuns; ++r) {
                const double ta = mark();
                ctx.submit();
                const double tb = mark();
                xh.push_back(tb - ta);
                xg.push_back(ctx.lastGpuMs());
            }
            tstages["crosskv_host"] = xh;
            tstages["crosskv_gpu"] = xg;

            // ---- record decode graphs once; token id / position come from mapped param buffers ----
            Buf decQKV = ctx.makeBuf(bsz(decD + 2 * decHkv * decHd));
            Buf dgu = ctx.makeBuf(bsz(2 * decFF));
            void* paramsPtr = nullptr;
            void* argmaxPtr = nullptr;
            void* params1Ptr = nullptr;
            void* argmax1Ptr = nullptr;
            Buf paramsBuf = ctx.makeMappedBuf(16, &paramsPtr);
            Buf argmaxOut = ctx.makeMappedBuf(16, &argmaxPtr);
            Buf paramsBuf1 = ctx.makeMappedBuf(16, &params1Ptr);
            Buf argmaxOut1 = ctx.makeMappedBuf(16, &argmax1Ptr);
            int32_t* paramsHost = reinterpret_cast<int32_t*>(paramsPtr);
            int32_t* argmaxHost = reinterpret_cast<int32_t*>(argmaxPtr);
            int32_t* paramsHost1 = reinterpret_cast<int32_t*>(params1Ptr);
            int32_t* argmaxHost1 = reinterpret_cast<int32_t*>(argmax1Ptr);

            auto gemv = [&](const Buf& A, const std::string& wname, const Buf& Y, uint32_t N, uint32_t K) {
                PC p;
                p.v[0] = N;
                p.v[1] = K;
                ctx.dispatch("gemv_q8", {Bind{&A, 0, 0}, W(wname), Bind{&Y, 0, 0}}, p.v, 8, N, 1, 1);
            };
            auto dec_head_norm = [&](const Buf& X, const std::string& normName, const Buf& OutB, uint32_t H,
                                      bool sync = true) {
                PC p;
                p.v[0] = H;
                p.v[1] = decHd;
                p.v[2] = fbits(EF);
                ctx.dispatch("dec_head_norm", {Bind{&X, 0, 0}, W(normName), Bind{&OutB, 0, 0}}, p.v, 12, H, 1, 1, sync);
            };
            // fused q/k norm+rope + KV-cache append; QKV window layout q[H*hd], k[Hkv*hd], v[Hkv*hd]
            auto qk_kv = [&](const Buf& qkv, size_t qkvOff, const std::string& b, const Buf& kc, size_t kOff,
                             const Buf& vc, size_t vOff, const Buf& qout, size_t qOutOff, const Buf& pbuf, size_t pOff,
                             bool sync = true) {
                PC p;
                p.v[0] = decH;
                p.v[1] = decHkv;
                p.v[2] = decHd;
                p.v[3] = uint32_t(npos);
                p.v[4] = fbits(EF);
                p.v[5] = uint32_t(npos);
                ctx.dispatch("dec_qk_norm_rope_kv",
                             {Bind{&qkv, qkvOff, 0}, W(b + "self_attn.q_norm.weight"),
                              W(b + "self_attn.k_norm.weight"), Bind{&decRope, 0, 0}, Bind{&pbuf, pOff, 0},
                              Bind{&qout, qOutOff, 0}, Bind{&kc, kOff, 0}, Bind{&vc, vOff, 0}},
                             p.v, 24, decH + decHkv, 1, 1, sync);
            };
            auto residual_rmsnorm = [&](const Buf& X, const Buf& R, const std::string& wname, const Buf& H, uint32_t M) {
                PC p;
                p.v[0] = M;
                p.v[1] = decD;
                p.v[2] = fbits(EF);
                p.v[3] = fbits(1.0f);
                ctx.dispatch("residual_rmsnorm", {Bind{&X, 0, 0}, Bind{&R, 0, 0}, W(wname), Bind{&H, 0, 0}}, p.v, 16, M,
                             1, 1);
            };
            auto cross_attn = [&](const Buf& qsrc, size_t qOff, int l, const Buf& out, size_t outOff) {
                PC p;
                p.v[0] = decH;
                p.v[1] = T;
                p.v[2] = T_valid;
                p.v[3] = uint32_t(nchunks);
                p.v[4] = fbits(kq_dec_scale);
                if (nchunks == 1) {
                    ctx.dispatch("dec_cross_partial",
                                 {Bind{&qsrc, qOff, 0}, Bind{&crossK, size_t(l) * crossLayer * 4, 0},
                                  Bind{&crossV, size_t(l) * crossLayer * 4, 0}, Bind{&out, outOff, 0},
                                  Bind{&crossStats, 0, 0}},
                                 p.v, 20, decH, 1, 1);
                } else {
                    ctx.dispatch("dec_cross_partial",
                                 {Bind{&qsrc, qOff, 0}, Bind{&crossK, size_t(l) * crossLayer * 4, 0},
                                  Bind{&crossV, size_t(l) * crossLayer * 4, 0}, Bind{&crossPartO, 0, 0},
                                  Bind{&crossStats, 0, 0}},
                                 p.v, 20, decH, uint32_t(nchunks), 1);
                    PC q;
                    q.v[0] = decH;
                    q.v[1] = uint32_t(nchunks);
                    ctx.dispatch("dec_cross_reduce",
                                 {Bind{&crossPartO, 0, 0}, Bind{&crossStats, 0, 0}, Bind{&out, outOff, 0}}, q.v, 8, decH,
                                 1, 1);
                }
            };
            // one full decoder step: shows token from tokbuf, reads position from pbuf, writes argmax to argbuf
            auto record_step = [&](const Buf& pbuf, const Buf& tokbuf, const Buf& argbuf) {
                {
                    PC p;
                    p.v[0] = decD;
                    ctx.dispatch("embed_q8", {W("dec.embed.token.weight"), Bind{&decX, 0, 0}, Bind{&tokbuf, 0, 0}},
                                 p.v, 4, divup(decD, 256), 1, 1);
                }
                for (int l = 0; l < 4; ++l) {
                    const std::string b = "dec.blocks." + std::to_string(l) + ".";
                    const std::string bn = "dec.blocks." + std::to_string(l + 1) + ".";
                    if (l == 0) rmsnorm(decX, b + "norm_self.weight", decHbuf, 1, decD);
                    gemv(decHbuf, "decpack." + std::to_string(l) + ".self_qkv", decQKV, decD + 2 * decHkv * decHd,
                         decD);
                    qk_kv(decQKV, 0, b, selfK, size_t(l) * selfLayer * 4, selfV, size_t(l) * selfLayer * 4, qproc, 0,
                          pbuf, 0);
                    {
                        PC p;
                        p.v[0] = decH;
                        p.v[1] = decHkv;
                        p.v[2] = 0;
                        p.v[3] = uint32_t(npos);
                        p.v[4] = fbits(kq_dec_scale);
                        ctx.dispatch("dec_self_attn",
                                     {Bind{&qproc, 0, 0}, Bind{&selfK, size_t(l) * selfLayer * 4, 0},
                                      Bind{&selfV, size_t(l) * selfLayer * 4, 0}, Bind{&selfO, 0, 0},
                                      Bind{&pbuf, 0, 0}},
                                     p.v, 20, decH, 1, 1);
                    }
                    gemv(selfO, b + "self_attn.out.weight", decTmp, decD, decD);
                    residual_rmsnorm(decX, decTmp, b + "norm_cross.weight", decHbuf, 1);
                    gemv(decHbuf, b + "cross_attn.q.weight", qin, decD, decD);
                    dec_head_norm(qin, b + "cross_attn.q_norm.weight", qproc, decH);
                    cross_attn(qproc, 0, l, selfO, 0);
                    gemv(selfO, b + "cross_attn.out.weight", decTmp, decD, decD);
                    residual_rmsnorm(decX, decTmp, b + "norm_ff.weight", decHbuf, 1);
                    gemv(decHbuf, "decpack." + std::to_string(l) + ".ff_gu", dgu, 2 * decFF, decD);
                    {
                        PC p;
                        p.v[0] = decFF;
                        ctx.dispatch("swiglu", {Bind{&dgu, 0, 0}, Bind{&dgu, decFF * 4, 0}, Bind{&dsw, 0, 0}}, p.v, 4,
                                     divup(decFF, 256), 1, 1);
                    }
                    gemv(dsw, b + "ffn.down_proj.weight", decTmp, decD, decFF);
                    if (l < 3) residual_rmsnorm(decX, decTmp, bn + "norm_self.weight", decHbuf, 1);
                    else residual_rmsnorm(decX, decTmp, "dec.final_norm.weight", decHbuf, 1);
                }
                gemv(decHbuf, "dec.embed.token.weight", dlogits, vocab, decD);
                {
                    PC p;
                    p.v[0] = vocab;
                    ctx.dispatch("argmax", {Bind{&dlogits, 0, 0}, Bind{&argbuf, 0, 0}}, p.v, 4, 1, 1, 1);
                }
            };

            // ---- batched prefill workspace (M = prompt length, fixed per style/model) ----
            const int preM = int(prompt.size());
            if (preM > 8) throw std::runtime_error("prompt too long for batched prefill");
            const size_t qkvW = size_t(decD + 2 * decHkv * decHd);
            Buf pXp = ctx.makeBuf(bsz(size_t(preM) * decD));
            Buf pHp = ctx.makeBuf(bsz(size_t(preM) * decD));
            Buf pTmpp = ctx.makeBuf(bsz(size_t(preM) * decD));
            Buf pQKVp = ctx.makeBuf(bsz(size_t(preM) * qkvW));
            Buf pDgup = ctx.makeBuf(bsz(size_t(preM) * 2 * decFF));
            Buf pSwp = ctx.makeBuf(bsz(size_t(preM) * decFF));
            Buf pOp = ctx.makeBuf(bsz(size_t(preM) * decD));
            Buf pQp = ctx.makeBuf(bsz(size_t(preM) * decD));
            Buf pQinp = ctx.makeBuf(bsz(size_t(preM) * decD));
            void* preParamsPtr = nullptr;
            Buf preParams = ctx.makeMappedBuf(size_t(preM) * 16, &preParamsPtr);
            int32_t* preHost = reinterpret_cast<int32_t*>(preParamsPtr);
            for (int r = 0; r < preM; ++r) {
                preHost[r * 4 + 0] = prompt[size_t(r)];
                preHost[r * 4 + 1] = r;
                preHost[r * 4 + 2] = 0;
                preHost[r * 4 + 3] = 0;
            }
            auto gemv_m = [&](const Buf& A, const std::string& wname, const Buf& Y, uint32_t N, uint32_t K, uint32_t M,
                              bool sync = true) {
                PC p;
                p.v[0] = N;
                p.v[1] = K;
                p.v[2] = M;
                ctx.dispatch("gemv_q8_m", {Bind{&A, 0, 0}, W(wname), Bind{&Y, 0, 0}}, p.v, 12, N, 1, 1, sync);
            };
            const double t_drec = mark();
            ctx.resetDescPool();
            // slot 4: batched M-row prefill graph (fixed prompt tokens/positions in preParams)
            if (!singleStep) {
                ctx.useCmd(4);
                ctx.beginRecord();
                for (int r = 0; r < preM; ++r) {
                    PC p;
                    p.v[0] = decD;
                    ctx.dispatch("embed_q8",
                                 {W("dec.embed.token.weight"), Bind{&pXp, size_t(r) * decD * 4, 0},
                                  Bind{&preParams, size_t(r) * 16, 0}},
                                 p.v, 4, divup(decD, 256), 1, 1, false);
                }
                ctx.barrier();
                for (int l = 0; l < 4; ++l) {
                    const std::string b = "dec.blocks." + std::to_string(l) + ".";
                    const std::string bn = "dec.blocks." + std::to_string(l + 1) + ".";
                    if (l == 0) rmsnorm(pXp, b + "norm_self.weight", pHp, uint32_t(preM), decD);
                    gemv_m(pHp, "decpack." + std::to_string(l) + ".self_qkv", pQKVp, decD + 2 * decHkv * decHd, decD,
                           uint32_t(preM));
                    for (int r = 0; r < preM; ++r) {
                        qk_kv(pQKVp, size_t(r) * qkvW * 4, b, selfK, size_t(l) * selfLayer * 4, selfV,
                              size_t(l) * selfLayer * 4, pQp, size_t(r) * decD * 4, preParams, size_t(r) * 16, false);
                    }
                    ctx.barrier();
                    for (int r = 0; r < preM; ++r) {
                        PC p;
                        p.v[0] = decH;
                        p.v[1] = decHkv;
                        p.v[2] = 0;
                        p.v[3] = uint32_t(npos);
                        p.v[4] = fbits(kq_dec_scale);
                        ctx.dispatch("dec_self_attn",
                                     {Bind{&pQp, size_t(r) * decD * 4, 0}, Bind{&selfK, size_t(l) * selfLayer * 4, 0},
                                      Bind{&selfV, size_t(l) * selfLayer * 4, 0}, Bind{&pOp, size_t(r) * decD * 4, 0},
                                      Bind{&preParams, size_t(r) * 16, 0}},
                                     p.v, 20, decH, 1, 1, false);
                    }
                    ctx.barrier();
                    gemv_m(pOp, b + "self_attn.out.weight", pTmpp, decD, decD, uint32_t(preM));
                    residual_rmsnorm(pXp, pTmpp, b + "norm_cross.weight", pHp, uint32_t(preM));
                    gemv_m(pHp, b + "cross_attn.q.weight", pQinp, decD, decD, uint32_t(preM));
                    for (int r = 0; r < preM; ++r) {
                        PC p;
                        p.v[0] = decH;
                        p.v[1] = decHd;
                        p.v[2] = fbits(EF);
                        ctx.dispatch("dec_head_norm",
                                     {Bind{&pQinp, size_t(r) * decD * 4, 0}, W(b + "cross_attn.q_norm.weight"),
                                      Bind{&pQp, size_t(r) * decD * 4, 0}},
                                     p.v, 12, decH, 1, 1, false);
                    }
                    ctx.barrier();
                    for (int r = 0; r < preM; ++r) {
                        cross_attn(pQp, size_t(r) * decD * 4, l, pOp, size_t(r) * decD * 4);
                    }
                    gemv_m(pOp, b + "cross_attn.out.weight", pTmpp, decD, decD, uint32_t(preM));
                    residual_rmsnorm(pXp, pTmpp, b + "norm_ff.weight", pHp, uint32_t(preM));
                    gemv_m(pHp, "decpack." + std::to_string(l) + ".ff_gu", pDgup, 2 * decFF, decD, uint32_t(preM));
                    {
                        PC p;
                        p.v[0] = decFF;
                        p.v[1] = uint32_t(preM) * decFF;
                        ctx.dispatch("swiglu_m", {Bind{&pDgup, 0, 0}, Bind{&pSwp, 0, 0}}, p.v, 8,
                                     divup(uint32_t(preM) * decFF, 256), 1, 1);
                    }
                    gemv_m(pSwp, b + "ffn.down_proj.weight", pTmpp, decD, decFF, uint32_t(preM));
                    if (l < 3) residual_rmsnorm(pXp, pTmpp, bn + "norm_self.weight", pHp, uint32_t(preM));
                    else residual_rmsnorm(pXp, pTmpp, "dec.final_norm.weight", pHp, uint32_t(preM));
                }
                {
                    PC p;
                    p.v[0] = vocab;
                    p.v[1] = decD;
                    ctx.dispatch("gemv_q8",
                                 {Bind{&pHp, size_t(preM - 1) * decD * 4, 0}, W("dec.embed.token.weight"),
                                  Bind{&dlogits, 0, 0}},
                                 p.v, 8, vocab, 1, 1);
                }
                {
                    PC p;
                    p.v[0] = vocab;
                    ctx.dispatch("argmax", {Bind{&dlogits, 0, 0}, Bind{&argmaxOut, 0, 0}}, p.v, 4, 1, 1, 1);
                }
                ctx.endRecord();
            }
            // slot 2: single-step graph (prefill + --single-step reference path)
            ctx.useCmd(2);
            ctx.beginRecord();
            record_step(paramsBuf, paramsBuf, argmaxOut);
            ctx.endRecord();
            // slot 3: two-step graph; step 1's token comes straight from step 0's argmax output
            ctx.useCmd(3);
            ctx.beginRecord();
            record_step(paramsBuf, paramsBuf, argmaxOut);
            record_step(paramsBuf1, argmaxOut, argmaxOut1);
            ctx.endRecord();
            add_time("decode_graph_record", mark() - t_drec);

            std::printf("style=%s prompt:", style.c_str());
            for (int32_t t : prompt) std::printf(" %d", t);
            std::printf(" cap=%d\n", cap);
            std::vector<int32_t> gen_ref;
            std::string text_ref;
            std::vector<double> pre_v, gen_v, tok_v, dec_v;
            auto single_step = [&](int32_t token, int pos) -> int32_t {
                paramsHost[0] = token;
                paramsHost[1] = pos;
                ctx.submit();
                return argmaxHost[0];
            };
            for (int rep = 0; rep < timingRuns; ++rep) {
                const double td0 = mark();
                int pos = 0;
                int32_t next = -1;
                if (singleStep) {
                    ctx.useCmd(2);
                    for (int32_t t : prompt) {
                        if (poll_cancel()) break;
                        next = single_step(t, pos);
                        ++pos;
                    }
                } else if (!poll_cancel()) {
                    ctx.useCmd(4);
                    ctx.submit();
                    next = argmaxHost[0];
                    pos = preM;
                }
                const double td1 = mark();
                std::vector<int32_t> gen;
                if (singleStep) {
                    while (!cancelled && next != tk.eos && int(prompt.size() + gen.size()) < cap) {
                        gen.push_back(next);
                        if (int(prompt.size() + gen.size()) >= cap) break;
                        if (poll_cancel()) break;
                        next = single_step(next, pos);
                        ++pos;
                    }
                } else {
                    // two steps per submit: step0 consumes `pending` at pos, step1 consumes its argmax at pos+1
                    ctx.useCmd(3);
                    int32_t pending = next;
                    while (!cancelled && pending != tk.eos && int(prompt.size() + gen.size()) < cap) {
                        gen.push_back(pending);
                        if (int(prompt.size() + gen.size()) >= cap) break;
                        if (poll_cancel()) break;
                        paramsHost[0] = pending;
                        paramsHost[1] = pos;
                        paramsHost1[1] = pos + 1;
                        ctx.submit();
                        const int32_t y0 = argmaxHost[0];
                        const int32_t y1 = argmaxHost1[0];
                        pos += 2;
                        if (y0 == tk.eos) break;
                        gen.push_back(y0);
                        if (int(prompt.size() + gen.size()) >= cap) break;
                        pending = y1;
                    }
                }
                const double td2 = mark();
                std::string text = tk.decode(gen);
                const double td3 = mark();
                if (rep == 0) {
                    gen_ref = gen;
                    text_ref = text;
                    out_text = text;
                } else if (gen != gen_ref) {
                    throw std::runtime_error("decode repeat produced different tokens");
                }
                pre_v.push_back(td1 - td0);
                gen_v.push_back(td2 - td1);
                tok_v.push_back(td3 - td2);
                dec_v.push_back(td2 - td0);
            }
            tstages["prefill_host"] = pre_v;
            tstages["decode_gen_host"] = gen_v;
            tstages["tokenize_host"] = tok_v;
            tstages["decode_total_host"] = dec_v;
            out_tokens = gen_ref.size();
            auto median = [](std::vector<double> v) {
                std::sort(v.begin(), v.end());
                return v.empty() ? 0.0 : v[v.size() / 2];
            };
            const double dec_ms = median(dec_v);
            std::printf("decoded: tokens=%zu ms=%.1f ms_per_token=%.3f\n", out_tokens, dec_ms,
                        out_tokens ? dec_ms / double(out_tokens) : 0.0);
            std::printf("token_ids:");
            for (int32_t id : gen_ref) std::printf(" %d", id);
            std::printf("\ntext: %s\n", text_ref.c_str());
            if (prof && ctx.qidx) {
                const auto ts = ctx.readTs(ctx.qidx);
                std::map<std::string, std::pair<double, int>> agg;
                for (uint32_t i = 0; i < ctx.qidx / 2; ++i) {
                    auto& a = agg[ctx.profNames[i]];
                    a.first += ts[2 * i + 1] - ts[2 * i];
                    a.second += 1;
                }
                std::vector<std::pair<double, std::string>> rows;
                double total = 0;
                for (const auto& kv : agg) {
                    total += kv.second.first;
                    rows.push_back({kv.second.first, kv.first + " x" + std::to_string(kv.second.second)});
                }
                std::sort(rows.begin(), rows.end(), [](auto& a, auto& b) { return a.first > b.first; });
                std::printf("decode step profile (sum %.3f ms):\n", total);
                for (size_t i = 0; i < rows.size() && i < 10; ++i)
                    std::printf("  %-24s %8.3f ms\n", rows[i].second.c_str(), rows[i].first);
            }
        }
        total_wall = mark();
        add_time("total_wall", total_wall);
        if (!timingJson.empty()) {
            auto stats_json = [](const std::vector<double>& in) {
                if (in.empty()) return std::string("null");
                std::vector<double> v = in;
                std::sort(v.begin(), v.end());
                auto pct = [&](double q) {
                    const double idx = q * double(v.size() - 1);
                    const size_t i = size_t(idx);
                    const double frac = idx - double(i);
                    const double b = i + 1 < v.size() ? v[i + 1] : v[i];
                    return v[i] + (b - v[i]) * frac;
                };
                char buf[256];
                std::snprintf(buf, sizeof(buf), "{\"n\":%zu,\"min\":%.3f,\"p50\":%.3f,\"p95\":%.3f,\"max\":%.3f}",
                              v.size(), v.front(), pct(0.5), pct(0.95), v.back());
                return std::string(buf);
            };
            auto jesc = [](const std::string& in) {
                std::string o;
                for (char c : in) {
                    if (c == '\\' || c == '"') o.push_back('\\');
                    o.push_back(c);
                }
                return o;
            };
            std::string j = "{";
            j += "\"engine\":\"lstt_engine\",";
            j += "\"fingerprint\":\"" + run_fingerprint(shaderDir, argc > 0 ? argv[0] : "") + "\",";
            j += "\"device\":\"" + jesc(ctx.devName) + "\",";
            j += "\"driver\":\"" + jesc(ctx.driverName) + "\",";
            j += "\"driver_version\":" + std::to_string(ctx.driverVersion) + ",";
            j += "\"clip\":\"" + jesc(wav) + "\",";
            j += "\"style\":\"" + jesc(style) + "\",";
            j += "\"variant\":\"" + std::string(f32gemm ? "f32gemm" : "q8") + "\",";
            j += "\"tokens\":" + std::to_string(out_tokens) + ",";
            j += "\"encode_runs\":" + std::to_string(runs) + ",";
            j += "\"timing_runs\":" + std::to_string(timingRuns) + ",";
            j += "\"stages_ms\":{";
            bool first = true;
            for (const auto& kv : tstages) {
                if (!first) j += ",";
                first = false;
                j += "\"" + kv.first + "\":" + stats_json(kv.second);
            }
            j += "}}";
            if (timingJson == "-") {
                std::printf("timing_json: %s\n", j.c_str());
            } else {
                std::ofstream f(timingJson);
                if (!f) throw std::runtime_error("cannot write " + timingJson);
                f << j << "\n";
                std::printf("timing_json: %s\n", timingJson.c_str());
            }
        }
        if (serve) {
            if (cancelled) {
                std::fprintf(proto, "{\"ok\":false,\"aborted\":true}\n");
                std::fflush(proto);
                ctx.resetDescPool();
                ctx.freeBufsFrom(reqAllocBase);
                continue;
            }
            auto stage_last = [&](const std::string& k) {
                    auto it = tstages.find(k);
                    return (it != tstages.end() && !it->second.empty()) ? it->second.back() : 0.0;
                };
                const double mel_ms = stage_last("mel");
                const double enc_ms = stage_last("encode_gpu") + stage_last("crosskv_gpu");
                const double dec_ms = stage_last("decode_total_host");
                const double wall_ms = mark() - t_req0;
                std::fprintf(proto,
                             "{\"ok\":true,\"text\":\"%s\",\"tokens\":%zu,\"mel_ms\":%.3f,\"encode_ms\":%.3f,"
                             "\"decode_ms\":%.3f,\"wall_ms\":%.3f}\n",
                             json_escape(out_text).c_str(), out_tokens, mel_ms, enc_ms, dec_ms, wall_ms);
                std::fflush(proto);
                ctx.resetDescPool();
                ctx.freeBufsFrom(reqAllocBase);
                continue;
            }
            return 0;
        }
        if (proto) std::fclose(proto);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FATAL: %s\n", e.what());
        return 1;
    }
}
