// minimal gguf v3 reader for the nano model: loads the file in memory, exposes tensors by name (raw
// bytes + dims) and grabs the tokenizer + prompt kv fields we need for decoding. no ggml dependency.
// Minimal GGUF v3 reader for the cohere-transcribe-2.0-nano Q8_0 model.
// Loads the whole file into memory and exposes tensors by name (raw bytes + dims).
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

struct GgufTensor {
    std::string name;
    std::vector<uint64_t> ne;  // ggml dimension order: ne[0] is contiguous
    uint32_t type = 0;
    uint64_t offset = 0;       // byte offset into the data section
    uint64_t nbytes = 0;
};

struct Gguf {
    std::vector<uint8_t> data;
    uint64_t data_start = 0;
    std::unordered_map<std::string, GgufTensor> tensors;
    // tokenizer / prompt metadata captured from GGUF KVs
    std::vector<std::string> tok_tokens;
    std::vector<int32_t> tok_types;
    int32_t eos_id = 3;
    int32_t bos_id = 4;
    int32_t pad_id = 2;
    std::vector<int32_t> prompt_prefix, prompt_style_ids, prompt_lang_ids;
    std::vector<std::string> prompt_styles, prompt_languages;
    int32_t max_length = 512;

    // GGML_TYPE_F32 = 0, F16 = 1, Q8_0 = 8
    static uint64_t tensor_bytes(uint32_t type, const std::vector<uint64_t>& ne) {
        uint64_t n = 1;
        for (auto d : ne) n *= d;
        if (type == 0) return n * 4;
        if (type == 1) return n * 2;
        if (type == 8) {
            if (n % 32) throw std::runtime_error("Q8_0 tensor size not multiple of 32");
            return (n / 32) * 34;
        }
        throw std::runtime_error("unsupported ggml type " + std::to_string(type));
    }

    void load(const std::string& path) {
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) throw std::runtime_error("cannot open model " + path);
        std::fseek(f, 0, SEEK_END);
        const long sz = std::ftell(f);
        std::fseek(f, 0, SEEK_SET);
        data.resize(size_t(sz));
        if (std::fread(data.data(), 1, data.size(), f) != data.size()) {
            std::fclose(f);
            throw std::runtime_error("short read on model");
        }
        std::fclose(f);

        size_t p = 0;
        auto u32 = [&]() {
            uint32_t v;
            std::memcpy(&v, data.data() + p, 4);
            p += 4;
            return v;
        };
        auto u64 = [&]() {
            uint64_t v;
            std::memcpy(&v, data.data() + p, 8);
            p += 8;
            return v;
        };
        auto str = [&]() {
            const uint64_t n = u64();
            std::string s(reinterpret_cast<const char*>(data.data() + p), size_t(n));
            p += size_t(n);
            return s;
        };
        auto skip_scalar = [&](uint32_t t) {
            switch (t) {
                case 0: case 1: case 7: p += 1; break;
                case 2: case 3: p += 2; break;
                case 4: case 5: case 6: p += 4; break;
                case 10: case 11: case 12: p += 8; break;
                default: throw std::runtime_error("bad gguf scalar type " + std::to_string(t));
            }
        };
        std::function<void(uint32_t)> skip_value = [&](uint32_t t) {
            if (t == 8) {
                const uint64_t n = u64();
                p += size_t(n);
            } else if (t == 9) {
                const uint32_t et = u32();
                const uint64_t n = u64();
                for (uint64_t i = 0; i < n; ++i) skip_value(et);
            } else {
                skip_scalar(t);
            }
        };
        auto read_i32 = [&]() {
            int32_t v;
            std::memcpy(&v, data.data() + p, 4);
            p += 4;
            return v;
        };
        auto read_u32_raw = [&]() { return u32(); };

        if (u32() != 0x46554747u) throw std::runtime_error("not a GGUF file");
        const uint32_t version = u32();
        if (version != 3) throw std::runtime_error("unsupported GGUF version");
        const uint64_t n_tensors = u64();
        const uint64_t n_kv = u64();
        uint64_t alignment = 32;
        for (uint64_t i = 0; i < n_kv; ++i) {
            const std::string key = str();
            const uint32_t t = u32();
            const bool want_strs = (key == "tokenizer.ggml.tokens" || key == "stt.cohere_v2.prompt.languages" ||
                                    key == "stt.cohere_v2.prompt.transcript_styles");
            const bool want_i32s = (key == "tokenizer.ggml.token_type" ||
                                    key == "stt.cohere_v2.prompt.prefix_token_ids" ||
                                    key == "stt.cohere_v2.prompt.language_token_ids" ||
                                    key == "stt.cohere_v2.prompt.transcript_style_token_ids");
            const bool want_u32 = (key == "tokenizer.ggml.eos_token_id" || key == "tokenizer.ggml.bos_token_id" ||
                                   key == "tokenizer.ggml.padding_token_id" || key == "stt.cohere_v2.generation.max_length");
            if (key == "general.alignment" && t == 4) {
                alignment = u32();
            } else if (want_strs && t == 9) {
                const uint32_t et = u32();
                const uint64_t n = u64();
                if (et != 8) throw std::runtime_error("expected string array for " + key);
                std::vector<std::string> arr;
                arr.reserve(size_t(n));
                for (uint64_t k = 0; k < n; ++k) arr.push_back(str());
                if (key == "tokenizer.ggml.tokens") tok_tokens = std::move(arr);
                else if (key == "stt.cohere_v2.prompt.languages") prompt_languages = std::move(arr);
                else prompt_styles = std::move(arr);
            } else if (want_i32s && t == 9) {
                const uint32_t et = u32();
                const uint64_t n = u64();
                if (et != 5 && et != 4) throw std::runtime_error("expected int array for " + key);
                std::vector<int32_t> arr;
                arr.reserve(size_t(n));
                for (uint64_t k = 0; k < n; ++k) arr.push_back(read_i32());
                if (key == "tokenizer.ggml.token_type") tok_types = std::move(arr);
                else if (key == "stt.cohere_v2.prompt.prefix_token_ids") prompt_prefix = std::move(arr);
                else if (key == "stt.cohere_v2.prompt.language_token_ids") prompt_lang_ids = std::move(arr);
                else prompt_style_ids = std::move(arr);
            } else if (want_u32 && (t == 4 || t == 5)) {
                const int32_t v = int32_t(read_u32_raw());
                if (key == "tokenizer.ggml.eos_token_id") eos_id = v;
                else if (key == "tokenizer.ggml.bos_token_id") bos_id = v;
                else if (key == "tokenizer.ggml.padding_token_id") pad_id = v;
                else max_length = v;
            } else {
                skip_value(t);
            }
        }
        std::vector<GgufTensor> list;
        list.reserve(size_t(n_tensors));
        for (uint64_t i = 0; i < n_tensors; ++i) {
            GgufTensor t;
            t.name = str();
            const uint32_t nd = u32();
            t.ne.resize(nd);
            for (uint32_t d = 0; d < nd; ++d) t.ne[d] = u64();
            t.type = u32();
            t.offset = u64();
            t.nbytes = tensor_bytes(t.type, t.ne);
            list.push_back(std::move(t));
        }
        data_start = (p + size_t(alignment) - 1) / size_t(alignment) * size_t(alignment);
        for (auto& t : list) {
            if (data_start + t.offset + t.nbytes > data.size())
                throw std::runtime_error("tensor out of range: " + t.name);
            tensors.emplace(t.name, std::move(t));
        }
    }

    const GgufTensor& find(const std::string& name) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) throw std::runtime_error("missing tensor: " + name);
        return it->second;
    }
    const uint8_t* ptr(const GgufTensor& t) const { return data.data() + data_start + t.offset; }
    size_t offset(const GgufTensor& t) const { return size_t(data_start + t.offset); }
};
