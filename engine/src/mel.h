// cpu log-mel frontend, ported from transcribe.cpp so the numbers line up with stock: 16k, 128 slaney
// mels, n_fft 512, win 400 hann, hop 160, constant pad, f64 radix-2 fft, log(x + 2^-24), per-feature
// normalize (bessel) and the last frame zeroed. output layout [128][T] same as the reference dump.
// CPU log-mel front-end, bit-level port of transcribe.cpp's MelFrontend for the Cohere config:
// 16 kHz, 128 slaney mels (0..8000 Hz), n_fft 512, win 400 symmetric Hann (zero-padded), hop 160,
// constant zero padding 256 each side, f32 pre-emphasis 0.97 promoted to f64, f64 radix-2 FFT,
// power -> double mel sum with float filterbank/power -> log(x + 2^-24),
// per-feature normalize over the first n_frames-1 frames (Bessel variance, eps 1e-5), last frame zero.
// Output layout: [128][n_frames] row-major (mel bin outer, time inner) = same as the reference dump.
// m3 tuning: frames are independent so they get split across CPU threads (per-frame math untouched,
// output is bit-identical to serial; mel went ~50 ms -> ~7 ms on the 34.8 s clip).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

struct MelFrontend {
    static constexpr int kSampleRate = 16000;
    static constexpr int kNumMels = 128;
    static constexpr int kNFft = 512;
    static constexpr int kWin = 400;
    static constexpr int kHop = 160;
    static constexpr int kNFreq = kNFft / 2 + 1;
    static constexpr float kLogEps = 5.9604644775390625e-08f;
    static constexpr double kNormEps = 1.0e-05;
    static constexpr double kPi = 3.14159265358979323846;

    std::vector<double> window;  // 512
    std::vector<float> fb;       // [128][257]
    std::vector<int> fb_lo, fb_hi;

    static double hz_to_mel(double hz) {
        const double min_log_mel = 1000.0 / (200.0 / 3.0);
        const double logstep = std::log(6.4) / 27.0;
        if (hz < 1000.0) return hz / (200.0 / 3.0);
        return min_log_mel + std::log(hz / 1000.0) / logstep;
    }
    static double mel_to_hz(double mel) {
        const double min_log_mel = 1000.0 / (200.0 / 3.0);
        const double logstep = std::log(6.4) / 27.0;
        if (mel < min_log_mel) return mel * (200.0 / 3.0);
        return 1000.0 * std::exp(logstep * (mel - min_log_mel));
    }

    MelFrontend() {
        // symmetric Hann zero-padded from 400 to 512, both sides (pad 56)
        window.assign(kNFft, 0.0);
        const int pad = (kNFft - kWin) / 2;
        for (int k = 0; k < kWin; ++k) window[pad + k] = 0.5 - 0.5 * std::cos(2.0 * kPi * k / double(kWin - 1));

        // slaney mel filterbank (matches transcribe-mel.cpp build_mel_filterbank_slaney)
        fb.assign(size_t(kNumMels) * kNFreq, 0.0f);
        std::vector<double> freq(kNFreq);
        for (int k = 0; k < kNFreq; ++k) freq[k] = double(kSampleRate) * k / double(kNFft);
        const double mel_min = hz_to_mel(0.0), mel_max = hz_to_mel(8000.0);
        std::vector<double> hz(kNumMels + 2);
        for (int m = 0; m < kNumMels + 2; ++m)
            hz[m] = mel_to_hz(mel_min + (mel_max - mel_min) * m / double(kNumMels + 1));
        std::vector<double> fdiff(kNumMels + 1);
        for (int m = 0; m < kNumMels + 1; ++m) fdiff[m] = hz[m + 1] - hz[m];
        for (int m = 0; m < kNumMels; ++m) {
            const double enorm = 2.0 / (hz[m + 2] - hz[m]);
            int lo = kNFreq, hi = 0;
            for (int k = 0; k < kNFreq; ++k) {
                const double lower = (freq[k] - hz[m]) / fdiff[m];
                const double upper = (hz[m + 2] - freq[k]) / fdiff[m + 1];
                const double w = std::max(0.0, std::min(lower, upper));
                const float fw = float(w * enorm);
                fb[size_t(m) * kNFreq + k] = fw;
                if (fw != 0.0f) {
                    lo = std::min(lo, k);
                    hi = k + 1;
                }
            }
            fb_lo.push_back(lo < hi ? lo - lo % 4 : 0);
            fb_hi.push_back(lo < hi ? hi : 0);
        }
    }

    static void fft_radix2(double* d, int n) {
        int j = 0;
        for (int i = 1; i < n; ++i) {
            int bit = n >> 1;
            for (; j & bit; bit >>= 1) j ^= bit;
            j ^= bit;
            if (i < j) {
                std::swap(d[2 * i], d[2 * j]);
                std::swap(d[2 * i + 1], d[2 * j + 1]);
            }
        }
        for (int len = 2; len <= n; len <<= 1) {
            const double ang = -2.0 * kPi / double(len);
            const double wr = std::cos(ang), wi = std::sin(ang);
            for (int i = 0; i < n; i += len) {
                double cwr = 1.0, cwi = 0.0;
                for (int k = 0; k < len / 2; ++k) {
                    const int a = 2 * (i + k), b = 2 * (i + k + len / 2);
                    const double ur = d[a], ui = d[a + 1];
                    const double vr = d[b] * cwr - d[b + 1] * cwi;
                    const double vi = d[b] * cwi + d[b + 1] * cwr;
                    d[a] = ur + vr;
                    d[a + 1] = ui + vi;
                    d[b] = ur - vr;
                    d[b + 1] = ui - vi;
                    const double tr = cwr * wr - cwi * wi;
                    const double ti = cwr * wi + cwi * wr;
                    cwr = tr;
                    cwi = ti;
                }
            }
        }
    }

    // pcm: f32 mono 16 kHz in [-1, 1]. out: [128][n_frames] row-major.
    void compute(const float* pcm, size_t n, std::vector<float>& out, int& n_frames) const {
        n_frames = int(n / kHop) + 1;
        const int pad = kNFft / 2;
        std::vector<double> emph(n);
        const double alpha = double(0.97f);
        emph[0] = double(pcm[0]);
        for (size_t i = 1; i < n; ++i) emph[i] = double(pcm[i]) - alpha * double(pcm[i - 1]);
        std::vector<double> padded(n + 2 * size_t(pad), 0.0);
        std::memcpy(padded.data() + pad, emph.data(), n * sizeof(double));

        const int nn = n_frames - 1;
        out.resize(size_t(kNumMels) * n_frames);
        std::vector<float> logmel(size_t(kNumMels) * n_frames);

        unsigned hc = std::thread::hardware_concurrency();
        const int nthreads = std::max(1, std::min(int(hc ? hc : 1u), n_frames));
        auto run_frames = [&](int t0, int t1) {
            std::vector<float> power(kNFreq);
            std::vector<double> frame(2 * kNFft);
            for (int t = t0; t < t1; ++t) {
                const size_t start = size_t(t) * kHop;
                for (int k = 0; k < kNFft; ++k) {
                    frame[2 * k] = padded[start + k] * window[k];
                    frame[2 * k + 1] = 0.0;
                }
                fft_radix2(frame.data(), kNFft);
                for (int k = 0; k < kNFreq; ++k) {
                    const double re = frame[2 * k], im = frame[2 * k + 1];
                    power[k] = float(re * re + im * im);
                }
                for (int m = 0; m < kNumMels; ++m) {
                    const float* row = fb.data() + size_t(m) * kNFreq;
                    double sum = 0.0;
                    int k = fb_lo[m];
                    const int hi = fb_hi[m];
                    for (; k < hi && k < kNFreq - 3; k += 4) {
                        sum += double(row[k]) * double(power[k]) + double(row[k + 1]) * double(power[k + 1]) +
                               double(row[k + 2]) * double(power[k + 2]) + double(row[k + 3]) * double(power[k + 3]);
                    }
                    for (; k < hi; ++k) sum += double(row[k]) * double(power[k]);
                    logmel[size_t(m) * n_frames + t] = float(std::log(sum + double(kLogEps)));
                }
            }
        };
        // contiguous frame ranges per thread (avoids false sharing on neighbouring logmel columns)
        if (nthreads <= 1) {
            run_frames(0, n_frames);
        } else {
            std::vector<std::thread> workers;
            workers.reserve(size_t(nthreads - 1));
            for (int th = 1; th < nthreads; ++th) {
                const int t0 = int(int64_t(n_frames) * th / nthreads);
                const int t1 = int(int64_t(n_frames) * (th + 1) / nthreads);
                workers.emplace_back(run_frames, t0, t1);
            }
            run_frames(0, int(int64_t(n_frames) / nthreads));
            for (auto& w : workers) w.join();
        }

        for (int m = 0; m < kNumMels; ++m) {
            const float* src = logmel.data() + size_t(m) * n_frames;
            float* dst = out.data() + size_t(m) * n_frames;
            double sum = 0.0;
            for (int t = 0; t < nn; ++t) sum += double(src[t]);
            const double mean = sum / double(nn);
            double sumsq = 0.0;
            for (int t = 0; t < nn; ++t) {
                const double d = double(src[t]) - mean;
                sumsq += d * d;
            }
            const double stddev = std::sqrt(sumsq / double(nn - 1));
            const double inv = 1.0 / (stddev + kNormEps);
            for (int t = 0; t < nn; ++t) dst[t] = float((double(src[t]) - mean) * inv);
            dst[nn] = 0.0f;
        }
    }
};
