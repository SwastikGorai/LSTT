// tokenizer decode for the custom engine: replaces the sentencepiece word-start char with a space,
// handles <0xXX> byte fallback, fuses bytes, skips control/unknown specials and does a python str.strip.
// same behaviour as transcribe.cpp's TextProcessor::decode (checked against stock transcripts).
// Minimal tokenizer decode for cohere-transcribe-2.0-nano: the HF decoder pipeline
// (Replace U+2581 -> ' ', ByteFallback, Fuse, Strip one leading space), skip special tokens
// (control/unknown), then Python str.strip() - same as transcribe.cpp's TextProcessor::decode.
#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

struct Tokenizer {
    std::vector<std::string> pieces;
    std::vector<int32_t> types;
    int32_t eos = 3;
    static constexpr int32_t kUnknown = 2, kControl = 3;
    static constexpr const char* kWordStart = "\xE2\x96\x81";  // U+2581

    bool is_special(int32_t id) const {
        return id >= 0 && size_t(id) < types.size() && (types[size_t(id)] == kControl || types[size_t(id)] == kUnknown);
    }

    static bool utf8_valid(const uint8_t* s, size_t n) {
        size_t i = 0;
        while (i < n) {
            const uint8_t c = s[i];
            int len;
            uint32_t cp;
            if (c < 0x80) {
                ++i;
                continue;
            } else if ((c & 0xE0) == 0xC0) {
                len = 2;
                cp = c & 0x1F;
            } else if ((c & 0xF0) == 0xE0) {
                len = 3;
                cp = c & 0x0F;
            } else if ((c & 0xF8) == 0xF0) {
                len = 4;
                cp = c & 0x07;
            } else {
                return false;
            }
            if (i + len > n) return false;
            for (int k = 1; k < len; ++k) {
                if ((s[i + k] & 0xC0) != 0x80) return false;
                cp = (cp << 6) | (s[i + k] & 0x3F);
            }
            if ((len == 2 && cp < 0x80) || (len == 3 && cp < 0x800) || (len == 4 && cp < 0x10000) || cp > 0x10FFFF ||
                (cp >= 0xD800 && cp <= 0xDFFF))
                return false;
            i += len;
        }
        return true;
    }

    static bool py_isspace(uint32_t cp) {
        if (cp < 0x80) return cp == ' ' || (cp >= 0x09 && cp <= 0x0D) || (cp >= 0x1C && cp <= 0x1F);
        if (cp == 0x85 || cp == 0xA0 || cp == 0x1680 || cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F ||
            cp == 0x3000)
            return true;
        return cp >= 0x2000 && cp <= 0x200A;
    }

    // decode one UTF-8 code point at s[i], advance i
    static uint32_t cp_next(const std::string& s, size_t& i) {
        const uint8_t c = uint8_t(s[i]);
        if (c < 0x80) {
            ++i;
            return c;
        }
        int len = 2;
        uint32_t cp = c & 0x1F;
        if ((c & 0xF0) == 0xE0) {
            len = 3;
            cp = c & 0x0F;
        } else if ((c & 0xF8) == 0xF0) {
            len = 4;
            cp = c & 0x07;
        }
        if (i + size_t(len) > s.size()) {
            i = s.size();
            return 0xFFFD;
        }
        for (int k = 1; k < len; ++k) cp = (cp << 6) | (uint8_t(s[i + k]) & 0x3F);
        i += size_t(len);
        return cp;
    }

    static std::string py_strip(const std::string& s) {
        size_t begin = 0;
        while (begin < s.size()) {
            size_t i = begin;
            if (!py_isspace(cp_next(s, i))) break;
            begin = i;
        }
        size_t last = begin;
        size_t i = begin;
        while (i < s.size()) {
            const size_t at = i;
            if (!py_isspace(cp_next(s, i))) last = i;
            (void)at;
        }
        return s.substr(begin, last - begin);
    }

    static bool byte_token_value(const std::string& t, uint8_t& value) {
        if (t.size() != 6 || t.compare(0, 3, "<0x") != 0 || t[5] != '>') return false;
        auto hex = [](char c, int& v) {
            if (c >= '0' && c <= '9') v = c - '0';
            else if (c >= 'a' && c <= 'f') v = c - 'a' + 10;
            else if (c >= 'A' && c <= 'F') v = c - 'A' + 10;
            else return false;
            return true;
        };
        int hi = 0, lo = 0;
        if (t[3] == '+') {
            if (!hex(t[4], lo)) return false;
            value = uint8_t(lo);
            return true;
        }
        if (!hex(t[3], hi) || !hex(t[4], lo)) return false;
        value = uint8_t(hi * 16 + lo);
        return true;
    }

    static std::string run_decoder(const std::vector<const std::string*>& toks) {
        std::string fused;
        std::vector<uint8_t> bytes;
        auto flush = [&]() {
            if (bytes.empty()) return;
            if (utf8_valid(bytes.data(), bytes.size())) {
                fused.append(reinterpret_cast<const char*>(bytes.data()), bytes.size());
            } else {
                for (size_t k = 0; k < bytes.size(); ++k) fused += "\xEF\xBF\xBD";
            }
            bytes.clear();
        };
        std::string replaced;
        for (const std::string* t : toks) {
            replaced.clear();
            for (size_t k = 0; k < t->size();) {
                if (t->compare(k, 3, kWordStart) == 0) {
                    replaced.push_back(' ');
                    k += 3;
                } else {
                    replaced.push_back((*t)[k++]);
                }
            }
            uint8_t b = 0;
            if (byte_token_value(replaced, b)) {
                bytes.push_back(b);
                continue;
            }
            flush();
            fused += replaced;
        }
        flush();
        if (!fused.empty() && fused[0] == ' ') fused.erase(0, 1);
        return fused;
    }

    std::string decode(const std::vector<int32_t>& ids) const {
        std::vector<const std::string*> toks;
        for (int32_t id : ids)
            if (id >= 0 && size_t(id) < pieces.size() && !is_special(id)) toks.push_back(&pieces[size_t(id)]);
        return py_strip(run_decoder(toks));
    }
};
