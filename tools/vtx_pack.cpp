#include "vortex_contracts.h"
#include "vortex_format.h"
#include "kernels/gguf_quants.cuh"
#include "tokenizer/llama3_tokenizer.hpp"

#include <Windows.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

using namespace vortex;
using namespace vortex::kernels;

namespace {

constexpr uint32_t GGUF_MAGIC = 0x46554747U;

enum GgufMetaType : uint32_t {
    MT_UINT8 = 0, MT_INT8 = 1, MT_UINT16 = 2, MT_INT16 = 3,
    MT_UINT32 = 4, MT_INT32 = 5, MT_FLOAT32 = 6, MT_BOOL = 7,
    MT_STRING = 8, MT_ARRAY = 9, MT_UINT64 = 10, MT_INT64 = 11, MT_FLOAT64 = 12
};

inline float fp16_to_fp32_host(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000U) << 16;
    const uint32_t exp  = (h >> 10) & 0x1FU;
    const uint32_t mant = h & 0x03FFU;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) bits = sign;
        else {
            uint32_t m = mant, e = 113U;
            while ((m & 0x0400U) == 0) { m <<= 1; --e; }
            bits = sign | (e << 23) | ((m & 0x03FFU) << 13);
        }
    } else if (exp == 31U) bits = sign | 0x7F800000U | (mant << 13);
    else bits = sign | ((exp + 112U) << 23) | (mant << 13);
    float f = 0.0f; std::memcpy(&f, &bits, 4); return f;
}

class BufferedReader {
public:
    explicit BufferedReader(HANDLE h) : h_(h), buf_(4ULL * 1024ULL * 1024ULL), pos_(0), len_(0), fpos_(0) {}
    bool read(void* dst, size_t n) {
        uint8_t* p = static_cast<uint8_t*>(dst);
        while (n > 0) {
            if (pos_ == len_) {
                DWORD got = 0;
                if (!ReadFile(h_, buf_.data(), static_cast<DWORD>(buf_.size()), &got, nullptr) || got == 0) return false;
                pos_ = 0; len_ = got;
            }
            const size_t take = std::min(len_ - pos_, n);
            std::memcpy(p, buf_.data() + pos_, take);
            pos_ += take; fpos_ += take; p += take; n -= take;
        }
        return true;
    }
    bool skip(uint64_t n) {
        if (n <= len_ - pos_) { pos_ += static_cast<size_t>(n); fpos_ += n; return true; }
        LARGE_INTEGER li{}; li.QuadPart = static_cast<LONGLONG>(fpos_ + n);
        if (!SetFilePointerEx(h_, li, nullptr, FILE_BEGIN)) return false;
        pos_ = len_ = 0; fpos_ += n; return true;
    }
    template <typename T> bool val(T& v) { return read(&v, sizeof(T)); }
    bool str(std::string& s) {
        uint64_t n = 0; if (!val(n)) return false;
        s.resize(static_cast<size_t>(n));
        return n == 0 || read(s.data(), static_cast<size_t>(n));
    }
    uint64_t tell() const { return fpos_; }
private:
    HANDLE h_; std::vector<uint8_t> buf_; size_t pos_, len_; uint64_t fpos_;
};

size_t meta_sz(uint32_t t) {
    switch (t) {
        case MT_UINT8: case MT_INT8: case MT_BOOL: return 1;
        case MT_UINT16: case MT_INT16: return 2;
        case MT_UINT32: case MT_INT32: case MT_FLOAT32: return 4;
        case MT_UINT64: case MT_INT64: case MT_FLOAT64: return 8;
        default: return 0;
    }
}

bool skip_meta(BufferedReader& r, uint32_t t) {
    if (t == MT_STRING) { uint64_t n = 0; return r.val(n) && r.skip(n); }
    if (t == MT_ARRAY) {
        uint32_t et = 0; uint64_t cnt = 0;
        if (!r.val(et) || !r.val(cnt)) return false;
        const size_t s = meta_sz(et);
        if (s > 0) return r.skip(cnt * s);
        for (uint64_t i = 0; i < cnt; ++i) if (!skip_meta(r, et)) return false;
        return true;
    }
    const size_t s = meta_sz(t);
    return s > 0 && r.skip(s);
}

struct GgufTensorInfo {
    uint32_t n_dims = 0;
    uint64_t dims[4]{};
    uint32_t type = 0;
    uint64_t rel_offset = 0;

    uint64_t total_elems() const {
        uint64_t elems = 1;
        for (uint32_t d = 0; d < n_dims; ++d) elems *= dims[d];
        return elems;
    }

    size_t total_bytes() const {
        const size_t be = ggml_type_block_elems(type);
        const size_t bb = ggml_type_block_bytes(type);
        if (be == 0ULL || bb == 0ULL) return 0ULL;
        return static_cast<size_t>((total_elems() / be) * bb);
    }
};

struct GgufFile {
    uint32_t alignment = 32;
    uint64_t data_offset = 0;
    int32_t  bos_id = 128000;
    int32_t  eos_id = 128001;
    std::vector<std::string> tokens;
    std::vector<uint8_t>     token_types;
    std::vector<std::string> merges;
    std::unordered_map<std::string, GgufTensorInfo> tensors;
    std::map<uint32_t, int>  type_hist;
};

bool parse_gguf(HANDLE h, GgufFile& out) {
    BufferedReader r(h);
    uint32_t magic = 0, ver = 0; uint64_t n_tensors = 0, n_kv = 0;
    if (!r.val(magic) || !r.val(ver) || !r.val(n_tensors) || !r.val(n_kv) || magic != GGUF_MAGIC) return false;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key; uint32_t vt = 0;
        if (!r.str(key) || !r.val(vt)) return false;
        if (key == "general.alignment" && vt == MT_UINT32) { r.val(out.alignment); }
        else if (key == "tokenizer.ggml.bos_token_id" && vt == MT_UINT32) { uint32_t v = 0; r.val(v); out.bos_id = static_cast<int32_t>(v); }
        else if (key == "tokenizer.ggml.eos_token_id" && vt == MT_UINT32) { uint32_t v = 0; r.val(v); out.eos_id = static_cast<int32_t>(v); }
        else if (key == "tokenizer.ggml.tokens" && vt == MT_ARRAY) {
            uint32_t et = 0; uint64_t cnt = 0; r.val(et); r.val(cnt);
            out.tokens.resize(static_cast<size_t>(cnt));
            for (uint64_t k = 0; k < cnt; ++k) r.str(out.tokens[static_cast<size_t>(k)]);
        } else if (key == "tokenizer.ggml.token_type" && vt == MT_ARRAY) {
            uint32_t et = 0; uint64_t cnt = 0; r.val(et); r.val(cnt);
            out.token_types.resize(static_cast<size_t>(cnt));
            for (uint64_t k = 0; k < cnt; ++k) { int32_t tv = 1; r.val(tv); out.token_types[static_cast<size_t>(k)] = static_cast<uint8_t>(tv); }
        } else if (key == "tokenizer.ggml.merges" && vt == MT_ARRAY) {
            uint32_t et = 0; uint64_t cnt = 0; r.val(et); r.val(cnt);
            out.merges.resize(static_cast<size_t>(cnt));
            for (uint64_t k = 0; k < cnt; ++k) r.str(out.merges[static_cast<size_t>(k)]);
        } else {
            if (!skip_meta(r, vt)) return false;
        }
    }
    for (uint64_t i = 0; i < n_tensors; ++i) {
        std::string name; GgufTensorInfo ti{};
        if (!r.str(name) || !r.val(ti.n_dims)) return false;
        for (uint32_t d = 0; d < ti.n_dims; ++d) r.val(ti.dims[d]);
        if (!r.val(ti.type) || !r.val(ti.rel_offset)) return false;
        out.type_hist[ti.type]++;
        out.tensors[name] = ti;
    }
    const uint64_t align = std::max<uint32_t>(out.alignment, 32U);
    out.data_offset = (r.tell() + align - 1ULL) & ~(align - 1ULL);
    return true;
}

bool write_all(HANDLE h, const void* data, size_t bytes) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    size_t rem = bytes;
    while (rem > 0) {
        const DWORD c = static_cast<DWORD>(std::min<size_t>(rem, 64ULL * 1024ULL * 1024ULL));
        DWORD w = 0;
        if (!WriteFile(h, p, c, &w, nullptr) || w != c) return false;
        p += c; rem -= c;
    }
    return true;
}

bool read_at(HANDLE h, uint64_t off, void* dst, size_t bytes) {
    LARGE_INTEGER li{}; li.QuadPart = static_cast<LONGLONG>(off);
    if (!SetFilePointerEx(h, li, nullptr, FILE_BEGIN)) return false;
    uint8_t* p = static_cast<uint8_t*>(dst);
    size_t rem = bytes;
    while (rem > 0) {
        const DWORD c = static_cast<DWORD>(std::min<size_t>(rem, 64ULL * 1024ULL * 1024ULL));
        DWORD g = 0;
        if (!ReadFile(h, p, c, &g, nullptr) || g != c) return false;
        p += c; rem -= c;
    }
    return true;
}

bool read_norm_as_f32(HANDLE h_in, uint64_t abs_off, const GgufTensorInfo& ti, uint8_t* dst_f32) {
    const size_t n = static_cast<size_t>(ti.total_elems());
    if (ti.type == kQuantF32) {
        return read_at(h_in, abs_off, dst_f32, n * sizeof(float));
    }
    if (ti.type == kQuantF16) {
        std::vector<uint16_t> f16(n);
        if (!read_at(h_in, abs_off, f16.data(), n * sizeof(uint16_t))) return false;
        auto* out = reinterpret_cast<float*>(dst_f32);
        for (size_t i = 0; i < n; ++i) out[i] = fp16_to_fp32_host(f16[i]);
        return true;
    }
    std::fprintf(stderr, "[vtx_pack] Norm khong ho tro kieu %u (%s)!\n", ti.type, ggml_type_name(ti.type));
    return false;
}

bool copy_raw_stream(HANDLE h_in, uint64_t src_off, HANDLE h_out, size_t bytes, uint64_t& cur_out_off) {
    std::vector<uint8_t> buf(32ULL * 1024ULL * 1024ULL);
    size_t done = 0;
    while (done < bytes) {
        const size_t cur = std::min(buf.size(), bytes - done);
        if (!read_at(h_in, src_off + done, buf.data(), cur) || !write_all(h_out, buf.data(), cur)) return false;
        done += cur;
    }
    cur_out_off += bytes;
    return true;
}

bool pad_to_4096(HANDLE h_out, uint64_t& cur_off) {
    const uint64_t aligned = (cur_off + 4095ULL) & ~4095ULL;
    if (aligned == cur_off) return true;
    std::vector<uint8_t> z(static_cast<size_t>(aligned - cur_off), 0);
    if (!write_all(h_out, z.data(), z.size())) return false;
    cur_off = aligned;
    return true;
}

inline uint32_t align_up_256_u32(uint32_t v) { return (v + 255U) & ~255U; }
inline size_t   align_up_4096_sz(size_t v)   { return (v + 4095ULL) & ~4095ULL; }

bool save_tokenizer(const GgufFile& g, const std::wstring& tok_path) {
    HANDLE h = CreateFileW(tok_path.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;
    const uint64_t magic = tokenizer::kVtxTokMagic;
    const uint32_t ver = tokenizer::kVtxTokVersion;
    const uint32_t vsz = static_cast<uint32_t>(g.tokens.size());
    const uint32_t msz = static_cast<uint32_t>(g.merges.size());
    bool ok = write_all(h, &magic, 8) && write_all(h, &ver, 4) && write_all(h, &vsz, 4)
           && write_all(h, &msz, 4) && write_all(h, &g.bos_id, 4) && write_all(h, &g.eos_id, 4);
    for (uint32_t i = 0; ok && i < vsz; ++i) {
        const uint32_t len = static_cast<uint32_t>(g.tokens[i].size());
        const uint8_t tt = (i < g.token_types.size()) ? g.token_types[i] : 1;
        ok = write_all(h, &len, 4) && write_all(h, &tt, 1) && (len == 0 || write_all(h, g.tokens[i].data(), len));
    }
    for (uint32_t i = 0; ok && i < msz; ++i) {
        const uint32_t len = static_cast<uint32_t>(g.merges[i].size());
        ok = write_all(h, &len, 4) && (len == 0 || write_all(h, g.merges[i].data(), len));
    }
    CloseHandle(h);
    return ok;
}

std::wstring utf8_to_wide(const char* s) {
    const int n = MultiByteToWideChar(CP_UTF8, 0, s, -1, nullptr, 0);
    std::wstring w(static_cast<size_t>(n > 0 ? n - 1 : 0), L'\0');
    if (n > 1) MultiByteToWideChar(CP_UTF8, 0, s, -1, w.data(), n);
    return w;
}

bool check_supported(const std::string& name, const GgufTensorInfo& ti) {
    if (ti.total_bytes() == 0ULL) {
        std::fprintf(stderr, "\n[vtx_pack] LOI: Tensor '%s' dung ggml_type=%u (%s) chua duoc ho tro!\n",
                     name.c_str(), ti.type, ggml_type_name(ti.type));
        return false;
    }
    return true;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::printf("Cach dung:\n");
        std::printf("  vtx_pack.exe --extract-tokenizer <in.gguf> <out_tok.vtx>\n");
        std::printf("  vtx_pack.exe <in_70b.gguf> <out.vtx70b> <out_tok.vtx>\n");
        return 1;
    }

    const bool tok_only = (std::strcmp(argv[1], "--extract-tokenizer") == 0);
    const std::wstring in_path = utf8_to_wide(tok_only ? argv[2] : argv[1]);
    const std::wstring out_vtx = tok_only ? L"" : utf8_to_wide(argv[2]);
    const std::wstring out_tok = utf8_to_wide(argv[3]);

    const auto t0 = std::chrono::steady_clock::now();
    HANDLE h_in = CreateFileW(in_path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h_in == INVALID_HANDLE_VALUE) { std::fprintf(stderr, "[vtx_pack] Khong mo duoc file GGUF.\n"); return 1; }

    GgufFile g{};
    if (!parse_gguf(h_in, g)) { CloseHandle(h_in); return 1; }
    std::printf("[vtx_pack V2 ZERO-REQUANT (K+IQ)] Vocab=%zu | Merges=%zu | Tensors=%zu\n",
                g.tokens.size(), g.merges.size(), g.tensors.size());
    std::printf("  Histogram ggml_type: ");
    for (const auto& [tp, cnt] : g.type_hist) {
        std::printf("%s(%u)=%d  ", ggml_type_name(tp), tp, cnt);
    }
    std::printf("\n");

    if (!save_tokenizer(g, out_tok)) { CloseHandle(h_in); return 1; }
    if (tok_only) { CloseHandle(h_in); return 0; }

    HANDLE h_out = CreateFileW(out_vtx.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h_out == INVALID_HANDLE_VALUE) { CloseHandle(h_in); return 1; }

    const auto& ti_emb  = g.tensors.at("token_embd.weight");
    const auto& ti_norm = g.tensors.at("output_norm.weight");
    const auto& ti_lm   = g.tensors.at("output.weight");
    if (!check_supported("token_embd.weight", ti_emb) ||
        !check_supported("output_norm.weight", ti_norm) ||
        !check_supported("output.weight", ti_lm)) {
        CloseHandle(h_out); CloseHandle(h_in); return 1;
    }

    Vtx70bHeader hdr{};
    hdr.magic            = kVtx70bMagic;
    hdr.version          = kVtx70bVersion;
    hdr.vocab_size       = static_cast<uint32_t>(g.tokens.size());
    hdr.hidden_dim       = kHiddenDim;
    hdr.intermediate_dim = kIntermediateDim;
    hdr.num_layers       = kNumLayers;
    hdr.num_q_heads      = kNumQHeads;
    hdr.num_kv_heads     = kNumKvHeads;
    hdr.head_dim         = kHeadDim;
    hdr.tok_emb_type     = ti_emb.type;
    hdr.lm_head_type     = ti_lm.type;

    uint64_t cur_off = sizeof(hdr);
    if (!write_all(h_out, &hdr, sizeof(hdr))) { CloseHandle(h_out); CloseHandle(h_in); return 1; }

    // 1. Raw copy token_embd.weight (K-Quants & IQ-Quants)
    pad_to_4096(h_out, cur_off);
    hdr.tok_emb_offset = cur_off;
    hdr.tok_emb_bytes  = ti_emb.total_bytes();
    std::printf("  -> Raw Copy token_embd.weight (%s, %.2f MiB)\n", ggml_type_name(ti_emb.type), hdr.tok_emb_bytes / 1048576.0);
    if (!copy_raw_stream(h_in, g.data_offset + ti_emb.rel_offset, h_out, hdr.tok_emb_bytes, cur_off)) {
        CloseHandle(h_out); CloseHandle(h_in); return 1;
    }

    // 2. output_norm.weight (FP32)
    pad_to_4096(h_out, cur_off);
    hdr.output_norm_offset = cur_off;
    hdr.output_norm_bytes  = static_cast<uint64_t>(kHiddenDim) * sizeof(float);
    {
        std::vector<uint8_t> norm_buf(static_cast<size_t>(hdr.output_norm_bytes));
        if (!read_norm_as_f32(h_in, g.data_offset + ti_norm.rel_offset, ti_norm, norm_buf.data()) ||
            !write_all(h_out, norm_buf.data(), norm_buf.size())) {
            CloseHandle(h_out); CloseHandle(h_in); return 1;
        }
        cur_off += hdr.output_norm_bytes;
    }

    // 3. Raw copy output.weight (lm_head)
    pad_to_4096(h_out, cur_off);
    hdr.lm_head_offset = cur_off;
    hdr.lm_head_bytes  = ti_lm.total_bytes();
    std::printf("  -> Raw Copy output.weight     (%s, %.2f MiB)\n", ggml_type_name(ti_lm.type), hdr.lm_head_bytes / 1048576.0);
    if (!copy_raw_stream(h_in, g.data_offset + ti_lm.rel_offset, h_out, hdr.lm_head_bytes, cur_off)) {
        CloseHandle(h_out); CloseHandle(h_in); return 1;
    }

    // 4. Raw copy 80 layers (moi tensor can le 256B, moi layer can le 4096B)
    pad_to_4096(h_out, cur_off);
    std::vector<uint8_t> layer_buf(kStagingSlotBytes);
    uint64_t max_l_bytes = 0;

    for (uint32_t l = 0; l < kNumLayers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const auto& t_an = g.tensors.at(p + "attn_norm.weight");
        const auto& t_fn = g.tensors.at(p + "ffn_norm.weight");
        const auto& t_q  = g.tensors.at(p + "attn_q.weight");
        const auto& t_k  = g.tensors.at(p + "attn_k.weight");
        const auto& t_v  = g.tensors.at(p + "attn_v.weight");
        const auto& t_o  = g.tensors.at(p + "attn_output.weight");
        const auto& t_g  = g.tensors.at(p + "ffn_gate.weight");
        const auto& t_u  = g.tensors.at(p + "ffn_up.weight");
        const auto& t_d  = g.tensors.at(p + "ffn_down.weight");

        if (!check_supported(p + "attn_q.weight", t_q) || !check_supported(p + "attn_k.weight", t_k) ||
            !check_supported(p + "attn_v.weight", t_v) || !check_supported(p + "attn_output.weight", t_o) ||
            !check_supported(p + "ffn_gate.weight", t_g) || !check_supported(p + "ffn_up.weight", t_u) ||
            !check_supported(p + "ffn_down.weight", t_d)) {
            CloseHandle(h_out); CloseHandle(h_in); return 1;
        }

        uint32_t off = 0;
        auto& e = hdr.layers[l];
        e.file_offset   = cur_off;
        e.off_attn_norm = off; off = align_up_256_u32(off + static_cast<uint32_t>(kHiddenDim * sizeof(float)));
        e.off_ffn_norm  = off; off = align_up_256_u32(off + static_cast<uint32_t>(kHiddenDim * sizeof(float)));
        e.off_wq        = off; off = align_up_256_u32(off + static_cast<uint32_t>(t_q.total_bytes()));
        e.off_wk        = off; off = align_up_256_u32(off + static_cast<uint32_t>(t_k.total_bytes()));
        e.off_wv        = off; off = align_up_256_u32(off + static_cast<uint32_t>(t_v.total_bytes()));
        e.off_wo        = off; off = align_up_256_u32(off + static_cast<uint32_t>(t_o.total_bytes()));
        e.off_wgate     = off; off = align_up_256_u32(off + static_cast<uint32_t>(t_g.total_bytes()));
        e.off_wup       = off; off = align_up_256_u32(off + static_cast<uint32_t>(t_u.total_bytes()));
        e.off_wdown     = off; off = align_up_256_u32(off + static_cast<uint32_t>(t_d.total_bytes()));

        e.type_wq = static_cast<uint8_t>(t_q.type); e.type_wk = static_cast<uint8_t>(t_k.type);
        e.type_wv = static_cast<uint8_t>(t_v.type); e.type_wo = static_cast<uint8_t>(t_o.type);
        e.type_wgate = static_cast<uint8_t>(t_g.type); e.type_wup = static_cast<uint8_t>(t_u.type);
        e.type_wdown = static_cast<uint8_t>(t_d.type);

        const size_t l_bytes = align_up_4096_sz(off);
        if (l_bytes > layer_buf.size()) {
            layer_buf.resize(l_bytes);
        }
        e.size_bytes = l_bytes;
        if (l_bytes > max_l_bytes) max_l_bytes = l_bytes;

        std::memset(layer_buf.data(), 0, l_bytes);
        bool ok = read_norm_as_f32(h_in, g.data_offset + t_an.rel_offset, t_an, layer_buf.data() + e.off_attn_norm)
               && read_norm_as_f32(h_in, g.data_offset + t_fn.rel_offset, t_fn, layer_buf.data() + e.off_ffn_norm)
               && read_at(h_in, g.data_offset + t_q.rel_offset,  layer_buf.data() + e.off_wq,        t_q.total_bytes())
               && read_at(h_in, g.data_offset + t_k.rel_offset,  layer_buf.data() + e.off_wk,        t_k.total_bytes())
               && read_at(h_in, g.data_offset + t_v.rel_offset,  layer_buf.data() + e.off_wv,        t_v.total_bytes())
               && read_at(h_in, g.data_offset + t_o.rel_offset,  layer_buf.data() + e.off_wo,        t_o.total_bytes())
               && read_at(h_in, g.data_offset + t_g.rel_offset,  layer_buf.data() + e.off_wgate,     t_g.total_bytes())
               && read_at(h_in, g.data_offset + t_u.rel_offset,  layer_buf.data() + e.off_wup,       t_u.total_bytes())
               && read_at(h_in, g.data_offset + t_d.rel_offset,  layer_buf.data() + e.off_wdown,     t_d.total_bytes())
               && write_all(h_out, layer_buf.data(), l_bytes);

        if (!ok) { CloseHandle(h_out); CloseHandle(h_in); return 1; }
        cur_off += l_bytes;
        std::printf("\r  [Zero-Requant Raw Copy] Layer %2u / %u (%.2f MiB)...", l + 1, kNumLayers, l_bytes / 1048576.0);
        std::fflush(stdout);
    }

    hdr.max_layer_bytes = max_l_bytes;
    LARGE_INTEGER zero{};
    SetFilePointerEx(h_out, zero, nullptr, FILE_BEGIN);
    write_all(h_out, &hdr, sizeof(hdr));
    CloseHandle(h_out); CloseHandle(h_in);

    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("\n[vtx_pack V2] HOAN TAT 100%% RAW COPY! Size=%.2f GiB | MaxLayer=%.2f MiB | Time=%.1f giay!\n",
                cur_off / 1073741824.0, max_l_bytes / 1048576.0, secs);
    return 0;
}