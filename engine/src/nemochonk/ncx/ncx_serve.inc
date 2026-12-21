// ncx_serve.inc - `ncx serve`: the Strata engine line protocol (stdin/stdout) on the ncx runtime, with conversation prefix reuse.
// Included by ncx_main.cu after the Engine definition.
//
// Protocol (same lines as strata-nemochonk --serve):
//   out:  INFO ...            once, then  READY <max_ctx> stop
//   in :  GEN <max_new> [temperature=F] [top_p=F] [min_p=F] [top_k=N] [seed=N] [prefill=1] <comma separated token ids>
//         STOP | QUIT
//   out:  RESUME <n>          prompt tokens served from the cache (only when n > 0)
//         PP <done> <total> <ms> <tok/s>
//         T <id>              one per generated token
//         DONE <gen> <prompt_tokens> <pp_ms> <tg_ms> <finish> <mtp_acc> <mtp_drafted> <reused> <expert_hits> <expert_lookups>
//
// Prefix reuse. The attention KV (DSA k/v/indexer keys) is positional and append-only, so a prefix of length L is reused by
// setting pos = L. The recurrent GDP state (conv tails + SSM, ~28 MiB for all 32 layers) cannot be rolled back, so the engine keeps
// checkpoints of it (host RAM) at: every 4096 prompt tokens, the end of each prompt, and the end of each generation. A request
// resumes from the checkpoint with the longest token prefix common to the new prompt (it must leave >= 1 token to forward, to get
// logits). Every checkpoint is also validated against the tokens that currently occupy the live KV, because a later request that
// diverged overwrote the KV beyond its common prefix.

struct NcxImgSig {
    uint64_t hash = 0;
    uint64_t bytes = 0;
    int n_tokens = 0;
};

static bool ncx_hash_file(const std::string& path, uint64_t& hash_out, uint64_t& bytes_out) {
    std::FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) return false;
    uint64_t h = 14695981039346656037ull;
    uint64_t tot = 0;
    uint8_t buf[65536];
    for (;;) {
        const size_t n = std::fread(buf, 1, sizeof(buf), fp);
        if (n == 0) break;
        tot += n;
        for (size_t i = 0; i < n; ++i) { h ^= buf[i]; h *= 1099511628211ull; }
    }
    const bool ok = !std::ferror(fp);
    std::fclose(fp);
    if (!ok) return false;
    hash_out = h;
    bytes_out = tot;
    return true;
}

static bool ncx_imgs_prefix_match(const std::vector<NcxImgSig>& c_imgs, const std::vector<uint64_t>& req_h, const std::vector<uint64_t>& req_b) {
    if (c_imgs.size() > req_h.size()) return false;
    for (size_t i = 0; i < c_imgs.size(); ++i) {
        if (c_imgs[i].hash != req_h[i] || c_imgs[i].bytes != req_b[i]) return false;
    }
    return true;
}

static bool ncx_imgs_match_live(const std::vector<NcxImgSig>& c_imgs, const std::vector<NcxImgSig>& live_imgs) {
    if (c_imgs.size() > live_imgs.size()) return false;
    for (size_t i = 0; i < c_imgs.size(); ++i) {
        if (c_imgs[i].hash != live_imgs[i].hash || c_imgs[i].bytes != live_imgs[i].bytes || c_imgs[i].n_tokens != live_imgs[i].n_tokens) return false;
    }
    return true;
}

struct NcxCkpt {
    std::vector<int> toks;      // tokens covered by the state (size == pos)
    std::vector<uint8_t> blob;  // per GDP layer: q_conv, k_conv, v_conv, ssm
    std::vector<NcxImgSig> imgs;  // complete images whose [IMG] placeholders lie inside toks
    uint64_t used = 0;
    // MTP drafter state (sp-draft): its K/V cells are positional like the trunk KV (cell j = token j+1 paired with the hidden of j), so a
    // checkpoint only needs the hidden of its last token. mtp_ok == the MTP cells cover exactly [0, toks.size()-1) when it was saved.
    bool mtp_ok = false;
    std::vector<uint16_t> hprev;
};

static size_t ncx_ckpt_layer_bytes() { return (size_t)(DQ + DK + DV) * 3 * 2 + (size_t)GDP_HEADS * GDP_V * GDP_QK * 4; }

static void ncx_ckpt_save(Engine& e, NcxCkpt& c) {
    c.blob.resize(ncx_ckpt_layer_bytes() * 32);
    size_t off = 0;
    for (auto& l : e.L) {
        if (l.mixer != 1) continue;
        if (off + ncx_ckpt_layer_bytes() > c.blob.size()) c.blob.resize(off + ncx_ckpt_layer_bytes());
        uint8_t* b = c.blob.data() + off;
        CK(cudaMemcpyAsync(b, l.gdp.q_conv, (size_t)DQ * 6, cudaMemcpyDeviceToHost, e.st));
        CK(cudaMemcpyAsync(b + (size_t)DQ * 6, l.gdp.k_conv, (size_t)DK * 6, cudaMemcpyDeviceToHost, e.st));
        CK(cudaMemcpyAsync(b + (size_t)(DQ + DK) * 6, l.gdp.v_conv, (size_t)DV * 6, cudaMemcpyDeviceToHost, e.st));
        CK(cudaMemcpyAsync(b + (size_t)(DQ + DK + DV) * 6, l.gdp.ssm, (size_t)GDP_HEADS * GDP_V * GDP_QK * 4, cudaMemcpyDeviceToHost, e.st));
        off += ncx_ckpt_layer_bytes();
    }
    c.blob.resize(off);
    c.mtp_ok = e.mtp.loaded && e.mtp.mpos == e.pos - 1 && e.mtp.mpos >= 0;
    if (c.mtp_ok) {
        c.hprev.resize((size_t)H);
        CK(cudaMemcpyAsync(c.hprev.data(), e.mtp.h_prev, (size_t)H * 2, cudaMemcpyDeviceToHost, e.st));
    } else c.hprev.clear();
    CK(cudaStreamSynchronize(e.st));
}

static void ncx_ckpt_restore(Engine& e, const NcxCkpt& c) {
    size_t off = 0;
    for (auto& l : e.L) {
        if (l.mixer != 1) continue;
        const uint8_t* b = c.blob.data() + off;
        CK(cudaMemcpyAsync(l.gdp.q_conv, b, (size_t)DQ * 6, cudaMemcpyHostToDevice, e.st));
        CK(cudaMemcpyAsync(l.gdp.k_conv, b + (size_t)DQ * 6, (size_t)DK * 6, cudaMemcpyHostToDevice, e.st));
        CK(cudaMemcpyAsync(l.gdp.v_conv, b + (size_t)(DQ + DK) * 6, (size_t)DV * 6, cudaMemcpyHostToDevice, e.st));
        CK(cudaMemcpyAsync(l.gdp.ssm, b + (size_t)(DQ + DK + DV) * 6, (size_t)GDP_HEADS * GDP_V * GDP_QK * 4, cudaMemcpyHostToDevice, e.st));
        off += ncx_ckpt_layer_bytes();
    }
    if (e.mtp.loaded && c.mtp_ok && c.hprev.size() == (size_t)H) {
        CK(cudaMemcpyAsync(e.mtp.h_prev, c.hprev.data(), (size_t)H * 2, cudaMemcpyHostToDevice, e.st));
        e.mtp.mpos = (int)c.toks.size() - 1;
        e.mtp.mpos_lo = std::min(e.mtp.mpos, std::max(e.mtp.mpos_lo, e.mtp.ring_max_written - e.mtp.W_mtp));
    }
    CK(cudaStreamSynchronize(e.st));
    e.pos = (int)c.toks.size();
}

static size_t ncx_lcp(const std::vector<int>& a, const std::vector<int>& b, size_t lim) {
    size_t n = std::min(std::min(a.size(), b.size()), lim), i = 0;
    while (i < n && a[i] == b[i]) ++i;
    return i;
}

// Opt-in host-RAM conversation parking (--conversation-cache-mib): snapshots all live GDP recurrent checkpoints
// (NcxCkpt) and the 8 DSA attention KV layers [0, saved_len) + Fast Partial-MTP INT8 ring so switching chats
// restores any matching checkpoint prefix over PCIe instead of re-prefilling from token 0.
struct NcxParkedConv {
    std::vector<int> toks;
    std::vector<NcxImgSig> imgs;
    std::vector<NcxCkpt> ckpts;
    std::vector<uint8_t> dsa_kv;  // per DSA layer: kc [saved_len, kv_rb], vc [saved_len, kv_rb], ikc [saved_len, IDX_HD * 2]
    std::vector<uint8_t> mtp_ring;  // Fast Partial-MTP bounded INT8 KV ring (kc_i8, vc_i8, ks_f32, vs_f32)
    int saved_len = 0;
    int mtp_mpos = 0, mtp_mpos_lo = 0, mtp_ring_max = 0, mtp_w = 0;
    uint64_t used = 0;
    size_t total_bytes() const {
        size_t bytes = dsa_kv.size() + mtp_ring.size() + toks.size() * sizeof(int);
        for (const auto& c : ckpts) bytes += c.blob.size() + c.hprev.size() * 2 + c.toks.size() * sizeof(int);
        return bytes;
    }
};

static size_t ncx_dsa_kv_layer_bytes(const Engine& e, int len) {
    const size_t kv_rb = nc_kv_row_bytes(ATT_HD, e.kv_type);
    return (size_t)len * (2 * kv_rb + (size_t)IDX_HD * 2);
}

static size_t ncx_mtp_ring_bytes(const Engine& e) {
    if (!e.mtp.loaded || !e.mtp.kc_i8 || e.mtp.W_mtp <= 0) return 0;
    return (size_t)e.mtp.W_mtp * ((size_t)ATT_HD * 2 + 8);
}

static size_t ncx_park_need_bytes(const Engine& e, int len, const std::vector<int>& live, const std::vector<NcxImgSig>& live_imgs,
                                  const std::vector<NcxCkpt>& cks) {
    size_t n_dsa = 0;
    for (const auto& l : e.L) if (l.mixer == 2) ++n_dsa;
    size_t bytes = n_dsa * ncx_dsa_kv_layer_bytes(e, len) + (size_t)len * sizeof(int);
    bool has_end = false;
    bool need_mtp = false;
    for (const auto& c : cks) {
        if (c.toks.size() < 16 || c.toks.size() > (size_t)len) continue;
        if (ncx_lcp(c.toks, live, c.toks.size()) < c.toks.size() || !ncx_imgs_match_live(c.imgs, live_imgs)) continue;
        bytes += c.blob.size() + c.hprev.size() * 2 + c.toks.size() * sizeof(int);
        if (c.toks.size() == (size_t)len) has_end = true;
        if (c.mtp_ok) need_mtp = true;
    }
    const bool mtp_valid = e.mtp.loaded && e.mtp.mpos == len - 1 && len > 1;
    if (!has_end) {
        bytes += ncx_ckpt_layer_bytes() * 32 + (size_t)len * sizeof(int);
        if (mtp_valid) { need_mtp = true; bytes += (size_t)H * 2; }
    }
    if (mtp_valid && need_mtp) bytes += ncx_mtp_ring_bytes(e);
    return bytes;
}

static void ncx_park_save(Engine& e, NcxParkedConv& p, const std::vector<int>& live, const std::vector<NcxImgSig>& live_imgs,
                          const std::vector<NcxCkpt>& cks) {
    const int len = e.pos;
    p.saved_len = len;
    p.toks.assign(live.begin(), live.begin() + len);
    p.imgs = live_imgs;
    p.ckpts.clear();
    bool has_end = false;
    for (const auto& c : cks) {
        if (c.toks.size() < 16 || c.toks.size() > (size_t)len) continue;
        if (ncx_lcp(c.toks, p.toks, c.toks.size()) < c.toks.size() || !ncx_imgs_match_live(c.imgs, live_imgs)) continue;
        p.ckpts.push_back(c);
        if (c.toks.size() == (size_t)len) has_end = true;
    }
    if (!has_end) {
        NcxCkpt end_c;
        end_c.toks = p.toks;
        end_c.imgs = live_imgs;
        ncx_ckpt_save(e, end_c);
        p.ckpts.push_back(std::move(end_c));
    }
    size_t n_dsa = 0;
    for (const auto& l : e.L) if (l.mixer == 2) ++n_dsa;
    const size_t kv_rb = nc_kv_row_bytes(ATT_HD, e.kv_type);
    const size_t kc_b = (size_t)len * kv_rb;
    const size_t vc_b = kc_b;
    const size_t ikc_b = (size_t)len * IDX_HD * 2;
    const size_t lb = kc_b + vc_b + ikc_b;
    p.dsa_kv.resize(n_dsa * lb);
    size_t off = 0;
    if (e.kv_host) CK(cudaStreamSynchronize(e.st));
    for (const auto& l : e.L) {
        if (l.mixer != 2) continue;
        uint8_t* b = p.dsa_kv.data() + off;
        if (l.dsa.h_kc) {
            std::memcpy(b, l.dsa.h_kc, kc_b);
            std::memcpy(b + kc_b, l.dsa.h_vc, vc_b);
        } else {
            CK(cudaMemcpyAsync(b, l.dsa.kc, kc_b, cudaMemcpyDeviceToHost, e.st));
            CK(cudaMemcpyAsync(b + kc_b, l.dsa.vc, vc_b, cudaMemcpyDeviceToHost, e.st));
        }
        CK(cudaMemcpyAsync(b + kc_b + vc_b, l.dsa.ikc, ikc_b, cudaMemcpyDeviceToHost, e.st));
        off += lb;
    }
    const bool mtp_valid = e.mtp.loaded && e.mtp.mpos == len - 1 && len > 1 && e.mtp.kc_i8 != nullptr;
    bool any_mtp = false;
    if (mtp_valid) {
        for (const auto& c : p.ckpts) if (c.mtp_ok) { any_mtp = true; break; }
    } else {
        for (auto& c : p.ckpts) { c.mtp_ok = false; c.hprev.clear(); }
    }
    if (mtp_valid && any_mtp) {
        p.mtp_mpos = e.mtp.mpos;
        p.mtp_mpos_lo = e.mtp.mpos_lo;
        p.mtp_ring_max = e.mtp.ring_max_written;
        p.mtp_w = e.mtp.W_mtp;
        const size_t kb = (size_t)p.mtp_w * ATT_HD;
        const size_t sb = (size_t)p.mtp_w * sizeof(float);
        p.mtp_ring.resize(2 * kb + 2 * sb);
        CK(cudaMemcpyAsync(p.mtp_ring.data(), e.mtp.kc_i8, kb, cudaMemcpyDeviceToHost, e.st));
        CK(cudaMemcpyAsync(p.mtp_ring.data() + kb, e.mtp.vc_i8, kb, cudaMemcpyDeviceToHost, e.st));
        CK(cudaMemcpyAsync(p.mtp_ring.data() + 2 * kb, e.mtp.ks_f32, sb, cudaMemcpyDeviceToHost, e.st));
        CK(cudaMemcpyAsync(p.mtp_ring.data() + 2 * kb + sb, e.mtp.vs_f32, sb, cudaMemcpyDeviceToHost, e.st));
    } else {
        p.mtp_ring.clear();
        p.mtp_w = 0;
    }
    CK(cudaStreamSynchronize(e.st));
}

static size_t ncx_park_restore(Engine& e, const NcxParkedConv& p, const NcxCkpt& ck) {
    const int pc = (int)ck.toks.size();
    e.reset();
    e.mtp.reset_ring(0);
    if (e.kv_elastic) {
        if (!e.ensure_kv_for(pc)) { std::fprintf(stderr, "elastic KV: out of memory restoring %d tokens\n", pc); std::exit(5); }
    }
    e.kv_ensure(pc);
    const size_t kv_rb = nc_kv_row_bytes(ATT_HD, e.kv_type);
    const size_t saved_kc_b = (size_t)p.saved_len * kv_rb;
    const size_t saved_vc_b = saved_kc_b;
    const size_t saved_ikc_b = (size_t)p.saved_len * IDX_HD * 2;
    const size_t saved_lb = saved_kc_b + saved_vc_b + saved_ikc_b;
    const size_t copy_kc_b = (size_t)pc * kv_rb;
    const size_t copy_vc_b = copy_kc_b;
    const size_t copy_ikc_b = (size_t)pc * IDX_HD * 2;
    size_t h2d_bytes = 0;
    size_t off = 0;
    for (auto& l : e.L) {
        if (l.mixer != 2) continue;
        const uint8_t* b = p.dsa_kv.data() + off;
        if (l.dsa.h_kc) {
            std::memcpy(l.dsa.h_kc, b, copy_kc_b);
            std::memcpy(l.dsa.h_vc, b + saved_kc_b, copy_vc_b);
        } else {
            CK(cudaMemcpyAsync(l.dsa.kc, b, copy_kc_b, cudaMemcpyHostToDevice, e.st));
            CK(cudaMemcpyAsync(l.dsa.vc, b + saved_kc_b, copy_vc_b, cudaMemcpyHostToDevice, e.st));
        }
        CK(cudaMemcpyAsync(l.dsa.ikc, b + saved_kc_b + saved_vc_b, copy_ikc_b, cudaMemcpyHostToDevice, e.st));
        h2d_bytes += copy_kc_b + copy_vc_b + copy_ikc_b;
        off += saved_lb;
    }
    if (e.mtp.loaded && ck.mtp_ok && p.mtp_w == e.mtp.W_mtp && !p.mtp_ring.empty()) {
        const size_t kb = (size_t)p.mtp_w * ATT_HD;
        const size_t sb = (size_t)p.mtp_w * sizeof(float);
        CK(cudaMemcpyAsync(e.mtp.kc_i8, p.mtp_ring.data(), kb, cudaMemcpyHostToDevice, e.st));
        CK(cudaMemcpyAsync(e.mtp.vc_i8, p.mtp_ring.data() + kb, kb, cudaMemcpyHostToDevice, e.st));
        CK(cudaMemcpyAsync(e.mtp.ks_f32, p.mtp_ring.data() + 2 * kb, sb, cudaMemcpyHostToDevice, e.st));
        CK(cudaMemcpyAsync(e.mtp.vs_f32, p.mtp_ring.data() + 2 * kb + sb, sb, cudaMemcpyHostToDevice, e.st));
        e.mtp.mpos_lo = p.mtp_mpos_lo;
        e.mtp.ring_max_written = p.mtp_ring_max;
        h2d_bytes += p.mtp_ring.size();
    }
    ncx_ckpt_restore(e, ck);
    h2d_bytes += ck.blob.size() + (ck.mtp_ok ? ck.hprev.size() * 2 : 0);
    return h2d_bytes;
}

// host sampler over the top candidates of one logits row (temperature, top_k, top_p, min_p)
static int ncx_sample(const std::vector<float>& lg, float temp, float top_p, float min_p, int top_k, std::mt19937_64& rng) {
    const int NC = 512;
    auto safe_lg = [&](int id) -> float {
        const float v = lg[(size_t)id];
        return std::isfinite(v) ? v : -1e30f;
    };
    std::vector<int> idx(lg.size());
    for (size_t i = 0; i < idx.size(); ++i) idx[i] = (int)i;
    std::partial_sort(idx.begin(), idx.begin() + NC, idx.end(), [&](int a, int b) { return safe_lg(a) > safe_lg(b); });
    int n = NC;
    if (top_k > 0) n = std::min(n, top_k);
    std::vector<double> p((size_t)n);
    const double mx = safe_lg(idx[0]);
    double sum = 0;
    for (int i = 0; i < n; ++i) { p[(size_t)i] = std::exp((safe_lg(idx[(size_t)i]) - mx) / temp); sum += p[(size_t)i]; }
    if (!(sum > 0.0) || !std::isfinite(sum)) return idx[0];
    for (auto& v : p) v /= sum;
    int keep = n;
    if (min_p > 0) { for (int i = 0; i < n; ++i) if (p[(size_t)i] < min_p * p[0]) { keep = i; break; } }
    if (top_p < 1.0f) { double c = 0; for (int i = 0; i < keep; ++i) { c += p[(size_t)i]; if (c >= top_p) { keep = i + 1; break; } } }
    double tot = 0;
    for (int i = 0; i < keep; ++i) tot += p[(size_t)i];
    if (!(tot > 0.0) || !std::isfinite(tot)) return idx[0];
    double r = std::uniform_real_distribution<double>(0.0, tot)(rng), c = 0;
    for (int i = 0; i < keep; ++i) { c += p[(size_t)i]; if (r <= c) return idx[(size_t)i]; }
    return idx[0];
}

static std::string ncx_pct_decode(const std::string& s) {
    std::string o;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == (char)37 && i + 2 < s.size() + 0 && std::isxdigit((unsigned char)s[i + 1]) && std::isxdigit((unsigned char)s[i + 2])) { o.push_back((char)std::strtol(s.substr(i + 1, 2).c_str(), nullptr, 16)); i += 2; }
        else o.push_back(s[i]);
    }
    return o;
}

#include <filesystem>

// SSD spill persistence (--conversation-spill-dir / --conversation-spill-mib) for NcxParkedConv.
struct NcxSpillEntry {
    std::string path;
    std::vector<int> toks;
    std::vector<NcxImgSig> imgs;
    std::vector<int> ckpt_lens;
    std::vector<std::vector<NcxImgSig>> ckpt_imgs;
    size_t file_bytes = 0;
    uint64_t used = 0;
};

static constexpr uint64_t kNcxSpillMagic = 0x31564E4F4358434Eull;  // "NCXCONV1"

static bool ncx_write_all(std::FILE* fp, const void* p, size_t n) {
    return n == 0 || std::fwrite(p, 1, n, fp) == n;
}
static bool ncx_read_all(std::FILE* fp, void* p, size_t n) {
    return n == 0 || std::fread(p, 1, n, fp) == n;
}

static uint64_t ncx_conv_hash(const std::vector<int>& toks, const std::vector<NcxImgSig>& imgs) {
    uint64_t h = 14695981039346656037ull;
    auto mix = [&](uint64_t v) { h ^= v; h *= 1099511628211ull; };
    mix(toks.size());
    for (int t : toks) mix((uint32_t)t);
    for (const auto& im : imgs) { mix(im.hash); mix(im.bytes); mix((uint32_t)im.n_tokens); }
    return h;
}

static bool ncx_spill_write(const std::string& path, int kv_type, const NcxParkedConv& p, size_t& out_bytes) {
    const std::string tmp = path + ".tmp";
    std::FILE* fp = std::fopen(tmp.c_str(), "wb");
    if (!fp) return false;
    bool ok = true;
    auto wr = [&](const auto& v) { if (ok) ok = ncx_write_all(fp, &v, sizeof(v)); };
    auto wr_vec = [&](const auto& v) {
        uint64_t n = v.size();
        wr(n);
        if (ok && n) ok = ncx_write_all(fp, v.data(), n * sizeof(v[0]));
    };
    const uint64_t magic = kNcxSpillMagic;
    const int32_t kvt = kv_type, slen = p.saved_len, mm = p.mtp_mpos, mlo = p.mtp_mpos_lo, mrm = p.mtp_ring_max, mw = p.mtp_w;
    wr(magic); wr(kvt); wr(slen); wr(mm); wr(mlo); wr(mrm); wr(mw);
    wr_vec(p.toks);
    wr_vec(p.imgs);
    const uint64_t nck = p.ckpts.size();
    wr(nck);
    for (const auto& c : p.ckpts) {
        const int32_t clen = (int32_t)c.toks.size();
        wr(clen);
        wr_vec(c.imgs);
    }
    for (const auto& c : p.ckpts) {
        const uint8_t mok = c.mtp_ok ? 1u : 0u;
        wr(mok);
        wr_vec(c.blob);
        wr_vec(c.hprev);
    }
    wr_vec(p.dsa_kv);
    wr_vec(p.mtp_ring);
    if (ok) ok = (std::fflush(fp) == 0);
    const long pos = std::ftell(fp);
    std::fclose(fp);
    if (!ok || pos < 0) { std::remove(tmp.c_str()); return false; }
    std::error_code ec;
    std::filesystem::rename(tmp, path, ec);
    if (ec) { std::remove(tmp.c_str()); return false; }
    out_bytes = (size_t)pos;
    return true;
}

static bool ncx_spill_read(const std::string& path, int want_kv_type, bool header_only, NcxSpillEntry& idx, NcxParkedConv* full) {
    std::FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) return false;
    bool ok = true;
    auto rd = [&](auto& v) { if (ok) ok = ncx_read_all(fp, &v, sizeof(v)); };
    auto rd_vec = [&](auto& v, size_t max_n) {
        uint64_t n = 0;
        rd(n);
        if (!ok || n > max_n) { ok = false; return; }
        v.resize((size_t)n);
        if (n) ok = ncx_read_all(fp, v.data(), (size_t)n * sizeof(v[0]));
    };
    uint64_t magic = 0;
    int32_t kvt = 0, slen = 0, mm = 0, mlo = 0, mrm = 0, mw = 0;
    rd(magic); rd(kvt); rd(slen); rd(mm); rd(mlo); rd(mrm); rd(mw);
    if (!ok || magic != kNcxSpillMagic || kvt != want_kv_type || slen <= 0) { std::fclose(fp); return false; }
    idx.path = path;
    rd_vec(idx.toks, 1u << 22);
    rd_vec(idx.imgs, 4096);
    uint64_t nck = 0;
    rd(nck);
    if (!ok || nck == 0 || nck > 1024 || (int)idx.toks.size() != slen) { std::fclose(fp); return false; }
    idx.ckpt_lens.resize((size_t)nck);
    idx.ckpt_imgs.resize((size_t)nck);
    for (size_t i = 0; i < (size_t)nck; ++i) {
        int32_t clen = 0;
        rd(clen);
        if (!ok || clen < 16 || clen > slen) { std::fclose(fp); return false; }
        idx.ckpt_lens[i] = clen;
        rd_vec(idx.ckpt_imgs[i], 4096);
    }
    if (!ok) { std::fclose(fp); return false; }
    if (!header_only && full) {
        *full = NcxParkedConv{};
        full->saved_len = slen;
        full->mtp_mpos = mm;
        full->mtp_mpos_lo = mlo;
        full->mtp_ring_max = mrm;
        full->mtp_w = mw;
        full->toks = idx.toks;
        full->imgs = idx.imgs;
        full->ckpts.resize((size_t)nck);
        for (size_t i = 0; i < (size_t)nck; ++i) {
            auto& c = full->ckpts[i];
            c.toks.assign(idx.toks.begin(), idx.toks.begin() + idx.ckpt_lens[i]);
            c.imgs = idx.ckpt_imgs[i];
            uint8_t mok = 0;
            rd(mok);
            c.mtp_ok = (mok != 0);
            rd_vec(c.blob, 1ull << 31);
            rd_vec(c.hprev, 1u << 20);
        }
        rd_vec(full->dsa_kv, 1ull << 34);
        rd_vec(full->mtp_ring, 1ull << 30);
    }
    std::fseek(fp, 0, SEEK_END);
    const long fsz = std::ftell(fp);
    std::fclose(fp);
    if (!ok || fsz <= 0) return false;
    idx.file_bytes = (size_t)fsz;
    return true;
}

static int run_serve_ncx(Engine& e, int tmax, bool prefix_cache, int max_ckpts, NcxVision* vis,
                         int conv_cache_mib = 0, int conv_cache_slots = 12, int conv_min_tokens = 1024,
                         const std::string& conv_spill_dir = "", int64_t conv_spill_mib = 0) {
    struct Q {
        std::mutex mu;
        std::condition_variable cv;
        std::deque<std::string> cmds;
        bool eof = false;
        // STOP cancels the GEN it follows: stop_for = number of GEN lines queued when the STOP arrived (a later GEN has a higher number and is not cancelled)
        std::atomic<uint64_t> stop_for{0};
    };
    // the reader thread is detached (it can sit in getline after QUIT), so the queue lives as long as the longer of the two
    const std::shared_ptr<Q> qp = std::make_shared<Q>();
    Q& q = *qp;
    std::thread rd([qp]() {
        Q& q = *qp;
        uint64_t nq = 0;
        std::string ln;
        while (std::getline(std::cin, ln)) {
            while (!ln.empty() && (ln.back() == '\r' || ln.back() == '\n')) ln.pop_back();
            if (ln.empty()) continue;
            if (ln == "STOP") { q.stop_for.store(nq); continue; }
            if (ln.rfind("GEN ", 0) == 0) ++nq;
            { std::lock_guard<std::mutex> lk(q.mu); q.cmds.push_back(ln); }
            q.cv.notify_one();
            if (ln == "QUIT" || ln == "EXIT") { q.stop_for.store(UINT64_MAX); break; }
        }
        { std::lock_guard<std::mutex> lk(q.mu); q.eof = true; }
        q.cv.notify_all();
    });
    const bool has_vis = (vis != nullptr) || !e.vision_swap_pack.empty();
    const bool conv_on_info = prefix_cache && conv_cache_mib > 0;
    const bool spill_on_info = prefix_cache && !conv_spill_dir.empty() && conv_spill_mib > 0;
    const int info_conv_slots = (conv_on_info || spill_on_info) ? std::max(1, conv_cache_slots) : 0;
    std::printf("INFO engine=ncx-serve-0 arch=nemochonk backend=cuda gpus=1 blocks=44 vocab=%d chunk=%d vram_experts=%d/%d expert_slots=%d experts=%d "
                "expert_cache_mib=%d mtp=%d images=%d prefix_cache=%d conversation_cache_mib=%d conversation_cache_slots=%d\n",
                VOCAB, tmax, e.tier.full ? (int)e.pack.experts.size() : e.tier.nslots, (int)e.pack.experts.size(), e.tier.full ? (int)e.pack.experts.size() : e.tier.nslots,
                (int)e.pack.experts.size(), 0, e.mtp.loaded ? 1 : 0, has_vis ? 1 : 0, prefix_cache ? 1 : 0,
                conv_on_info ? conv_cache_mib : 0, info_conv_slots);
    std::printf("READY %d stop\n", e.max_ctx);
    std::fflush(stdout);

    std::vector<NcxCkpt> cks;
    std::vector<int> live;  // tokens whose KV occupies positions [0, live.size())
    std::vector<NcxImgSig> live_imgs;  // complete images represented in live KV
    uint64_t clock = 0;
    const bool conv_on = prefix_cache && conv_cache_mib > 0;
    const bool spill_on = prefix_cache && !conv_spill_dir.empty() && conv_spill_mib > 0;
    if (conv_on || spill_on) {
        conv_cache_slots = std::max(1, conv_cache_slots);
        conv_min_tokens = std::max(16, conv_min_tokens);
    }
    if (conv_on) {
        std::fprintf(stderr, "[ncx] serve: host-RAM conversation cache ON (%d MiB, %d slots, min %d tokens)\n",
                     conv_cache_mib, conv_cache_slots, conv_min_tokens);
    }
    const size_t conv_cache_bytes = conv_on ? (size_t)conv_cache_mib * 1048576ull : 0ull;
    const size_t spill_max_bytes = spill_on ? (size_t)conv_spill_mib * 1048576ull : 0ull;
    std::vector<std::unique_ptr<NcxParkedConv>> parked;
    std::vector<NcxSpillEntry> spilled;
    size_t parked_bytes = 0, spilled_bytes = 0;
    uint64_t park_clock = 0, park_evictions = 0, spill_clock = 0;
    if (spill_on) {
        std::error_code ec;
        std::filesystem::create_directories(conv_spill_dir, ec);
        for (const auto& de : std::filesystem::directory_iterator(conv_spill_dir, ec)) {
            if (!de.is_regular_file()) continue;
            const std::string fn = de.path().filename().string();
            if (fn.rfind("ncx_conv_", 0) != 0 || fn.size() < 14 || fn.substr(fn.size() - 4) != ".bin") continue;
            NcxSpillEntry se;
            if (ncx_spill_read(de.path().string(), (int)e.kv_type, true, se, nullptr)) {
                se.used = ++spill_clock;
                spilled_bytes += se.file_bytes;
                spilled.push_back(std::move(se));
            }
        }
        std::fprintf(stderr, "[ncx] serve: SSD conversation spill ON (%s, %lld MiB, %zu saved conversation(s) indexed, %.1f MiB)\n",
                     conv_spill_dir.c_str(), (long long)conv_spill_mib, spilled.size(), spilled_bytes / 1048576.0);
    }
    e.reset();
    std::vector<float> row(VOCAB);
    auto prune = [&]() {
        for (size_t i = 0; i < cks.size();) {
            if (ncx_lcp(cks[i].toks, live, cks[i].toks.size()) < cks[i].toks.size() || !ncx_imgs_match_live(cks[i].imgs, live_imgs))
                cks.erase(cks.begin() + (long)i);
            else ++i;
        }
    };
    auto imgs_at_pos = [&](size_t pos_lim, std::vector<NcxImgSig>& out_imgs) -> bool {
        out_imgs.clear();
        size_t n10 = 0;
        for (size_t i = 0; i < pos_lim; ++i) n10 += (live[i] == 10);
        if (n10 == 0) return true;
        size_t acc = 0;
        for (const auto& im : live_imgs) {
            if (acc >= n10) break;
            acc += (size_t)im.n_tokens;
            out_imgs.push_back(im);
        }
        return acc == n10;
    };
    auto spill_save = [&](const NcxParkedConv& p, const std::string& protect_path = "") {
        if (!spill_on || p.toks.empty()) return;
        const size_t len = p.toks.size();
        for (auto& se : spilled) {
            if (se.toks.size() == len && ncx_lcp(se.toks, p.toks, len) == len &&
                se.imgs.size() == p.imgs.size() && ncx_imgs_match_live(se.imgs, p.imgs)) {
                se.used = ++spill_clock;
                return;
            }
        }
        for (size_t i = 0; i < spilled.size();) {
            if (spilled[i].path != protect_path && spilled[i].toks.size() < len &&
                ncx_lcp(spilled[i].toks, p.toks, spilled[i].toks.size()) == spilled[i].toks.size() &&
                ncx_imgs_match_live(spilled[i].imgs, p.imgs)) {
                std::remove(spilled[i].path.c_str());
                spilled_bytes -= spilled[i].file_bytes;
                spilled.erase(spilled.begin() + (long)i);
            } else ++i;
        }
        char fname[64];
        std::snprintf(fname, sizeof fname, "ncx_conv_%016llx.bin", (unsigned long long)ncx_conv_hash(p.toks, p.imgs));
        const std::string fpath = conv_spill_dir + "/" + fname;
        size_t fbytes = 0;
        const double ts0 = now_s();
        if (!ncx_spill_write(fpath, (int)e.kv_type, p, fbytes)) return;
        while (spilled_bytes + fbytes > spill_max_bytes && !spilled.empty()) {
            size_t v = spilled.size();
            for (size_t i = 0; i < spilled.size(); ++i) {
                if (spilled[i].path == protect_path || spilled[i].path == fpath) continue;
                if (v == spilled.size() || spilled[i].used < spilled[v].used) v = i;
            }
            if (v == spilled.size()) break;
            std::remove(spilled[v].path.c_str());
            spilled_bytes -= spilled[v].file_bytes;
            spilled.erase(spilled.begin() + (long)v);
        }
        NcxSpillEntry se;
        se.path = fpath;
        se.toks = p.toks;
        se.imgs = p.imgs;
        for (const auto& c : p.ckpts) { se.ckpt_lens.push_back((int)c.toks.size()); se.ckpt_imgs.push_back(c.imgs); }
        se.file_bytes = fbytes;
        se.used = ++spill_clock;
        spilled_bytes += fbytes;
        spilled.push_back(std::move(se));
        std::fprintf(stderr, "[ncx] conv-cache (SSD): spilled %d tokens (%.1f MiB) in %.1f ms; files=%zu used=%.1f/%lld MiB\n",
                     (int)len, fbytes / 1048576.0, (now_s() - ts0) * 1000.0, spilled.size(),
                     spilled_bytes / 1048576.0, (long long)conv_spill_mib);
    };
    auto park_live = [&](const NcxParkedConv* protect = nullptr, const std::string& protect_spill = "") {
        if ((!conv_on && !spill_on) || e.pos < conv_min_tokens || live.size() < (size_t)e.pos) return;
        std::vector<NcxImgSig> cur_imgs;
        if (!imgs_at_pos((size_t)e.pos, cur_imgs)) return;
        const size_t len = (size_t)e.pos;
        for (auto& pp : parked) {
            if (pp->toks.size() == len && ncx_lcp(pp->toks, live, len) == len &&
                pp->imgs.size() == cur_imgs.size() && ncx_imgs_match_live(pp->imgs, cur_imgs)) {
                pp->used = ++park_clock;
                spill_save(*pp, protect_spill);
                return;
            }
        }
        const double tp0 = now_s();
        std::unique_ptr<NcxParkedConv> p(new NcxParkedConv());
        ncx_park_save(e, *p, live, cur_imgs, cks);
        spill_save(*p, protect_spill);
        if (!conv_on) return;
        // Drop any superseded strict-prefix snapshot of the same conversation (never evict `protect`).
        for (size_t i = 0; i < parked.size();) {
            if (parked[i].get() != protect && parked[i]->toks.size() < len &&
                ncx_lcp(parked[i]->toks, live, parked[i]->toks.size()) == parked[i]->toks.size() &&
                ncx_imgs_match_live(parked[i]->imgs, cur_imgs)) {
                parked_bytes -= parked[i]->total_bytes();
                parked.erase(parked.begin() + (long)i);
            } else {
                ++i;
            }
        }
        const size_t need = p->total_bytes();
        if (need > conv_cache_bytes) return;
        while ((int)parked.size() >= conv_cache_slots || parked_bytes + need > conv_cache_bytes) {
            size_t victim = parked.size();
            for (size_t i = 0; i < parked.size(); ++i) {
                if (parked[i].get() == protect) continue;
                if (victim == parked.size() || parked[i]->used < parked[victim]->used) victim = i;
            }
            if (victim == parked.size()) return;
            parked_bytes -= parked[victim]->total_bytes();
            parked.erase(parked.begin() + (long)victim);
            ++park_evictions;
        }
        p->used = ++park_clock;
        const size_t pb = p->total_bytes();
        const size_t n_ck = p->ckpts.size();
        parked_bytes += pb;
        parked.push_back(std::move(p));
        std::fprintf(stderr, "[ncx] conv-cache: parked %d tokens (%zu ckpts, %.1f MiB) in %.1f ms; slots=%zu/%d used=%.1f/%d MiB evictions=%llu\n",
                     (int)len, n_ck, pb / 1048576.0, (now_s() - tp0) * 1000.0, parked.size(), conv_cache_slots,
                     parked_bytes / 1048576.0, conv_cache_mib, (unsigned long long)park_evictions);
    };
    auto add_ckpt = [&]() {
        if (!prefix_cache || e.pos < 16 || live.size() < (size_t)e.pos) return;
        std::vector<NcxImgSig> c_imgs;
        if (!imgs_at_pos((size_t)e.pos, c_imgs)) return;
        for (auto& c : cks) {
            if (c.toks.size() == (size_t)e.pos && ncx_lcp(c.toks, live, c.toks.size()) == c.toks.size() &&
                c.imgs.size() == c_imgs.size() && ncx_imgs_match_live(c.imgs, c_imgs)) {
                c.used = ++clock;
                return;
            }
        }
        if ((int)cks.size() >= max_ckpts) {
            size_t v = 0;
            for (size_t i = 1; i < cks.size(); ++i) if (cks[i].used < cks[v].used) v = i;
            cks.erase(cks.begin() + (long)v);
        }
        NcxCkpt c;
        c.toks.assign(live.begin(), live.begin() + e.pos);
        c.imgs = std::move(c_imgs);
        ncx_ckpt_save(e, c);
        c.used = ++clock;
        cks.push_back(std::move(c));
    };

    uint64_t gen_seq = 0;
    for (;;) {
        std::string line;
        {
            std::unique_lock<std::mutex> lk(q.mu);
            q.cv.wait(lk, [&]() { return !q.cmds.empty() || q.eof; });
            if (q.cmds.empty()) break;
            line = q.cmds.front();
            q.cmds.pop_front();
        }
        if (line == "QUIT" || line == "EXIT") { park_live(); break; }
        if (line.rfind("GEN ", 0) != 0) continue;
        const uint64_t gen_no = ++gen_seq;
        auto stop_req = [&]() { return q.stop_for.load() >= gen_no; };
        std::istringstream iss(line.substr(4));
        int max_new = 128;
        std::string mn;
        if (!(iss >> mn)) { std::printf("ERR invalid_max_new\n"); std::fflush(stdout); continue; }
        max_new = std::max(0, std::atoi(mn.c_str()));
        float temp = 0.f, top_p = 1.f, min_p = 0.005f;
        int top_k = 0;
        uint64_t seed = 42;
        bool prefill_only = false;
        std::vector<std::string> image_paths;
        std::string tok, csv, predcsv;
        while (iss >> tok) {
            const size_t eq = tok.find('=');
            if (eq == std::string::npos) { csv = tok; continue; }
            const std::string k = tok.substr(0, eq), v = tok.substr(eq + 1);
            if (k == "temperature" || k == "temp") temp = (float)std::atof(v.c_str());
            else if (k == "top_p") top_p = (float)std::atof(v.c_str());
            else if (k == "min_p") min_p = (float)std::atof(v.c_str());
            else if (k == "top_k") top_k = std::atoi(v.c_str());
            else if (k == "seed") seed = (uint64_t)std::strtoull(v.c_str(), nullptr, 10);
            else if (k == "prefill") prefill_only = std::atoi(v.c_str()) != 0;
            else if (k == "image") image_paths.push_back(ncx_pct_decode(v));
            else if (k == "predict") predcsv = v;  // nc-fastmtp: predicted output (token ids): a draft source of the verify loop
        }
        if (prefill_only) max_new = 0;
        std::vector<int> ids;
        {
            const char* p = csv.c_str();
            char* endp = nullptr;
            while (*p) {
                long v = std::strtol(p, &endp, 10);
                if (endp == p) { ids.clear(); break; }
                ids.push_back((int)v);
                p = endp;
                if (*p == ',') ++p;
            }
        }
        if (ids.empty()) { std::printf("ERR empty_prompt\n"); std::fflush(stdout); continue; }
        {
            bool bad = false;
            for (int t : ids) if (t < 0 || t >= VOCAB) { bad = true; break; }
            if (bad) { std::printf("ERR bad_token\n"); std::fflush(stdout); continue; }
        }
        if ((int)ids.size() >= e.max_ctx) { std::printf("ERR prompt_exceeds_ctx\n"); std::fflush(stdout); continue; }
        std::mt19937_64 rng(seed);
        const uint64_t h0 = e.tier.hits, m0 = e.tier.misses;

        // ---- choose the checkpoint to resume from (Issue #10386: supports image prefix reuse + PR #10417 conv-cache) ----
        int reused = 0;
        const NcxCkpt* best = nullptr;
        NcxParkedConv* best_parked = nullptr;
        const NcxCkpt* best_parked_ckpt = nullptr;
        NcxSpillEntry* best_spill = nullptr;
        int best_spill_ci = -1;
        size_t best_spill_pc = 0;
        const bool has_img = !image_paths.empty();
        e.img_active = false;
        std::vector<uint64_t> req_img_h, req_img_b;
        if (has_img) {
            if (!has_vis) { std::printf("ERR images_not_enabled (start with --vision PACK)\n"); std::fflush(stdout); continue; }
            req_img_h.resize(image_paths.size(), 0);
            req_img_b.resize(image_paths.size(), 0);
            for (size_t k = 0; k < image_paths.size(); ++k) {
                if (!ncx_hash_file(image_paths[k], req_img_h[k], req_img_b[k])) {
                    req_img_h[k] = 0;
                    req_img_b[k] = 0;
                }
            }
        }
        if (prefix_cache) {
            for (auto& c : cks) {
                const size_t pc = c.toks.size();
                if (pc >= ids.size()) continue;
                if (ncx_lcp(c.toks, ids, pc) < pc) continue;
                if (!ncx_imgs_prefix_match(c.imgs, req_img_h, req_img_b)) continue;
                if (!best || pc > best->toks.size()) best = &c;
            }
            if (conv_on) {
                for (auto& pp : parked) {
                    for (auto& c : pp->ckpts) {
                        const size_t pc = c.toks.size();
                        if (pc >= ids.size()) continue;
                        if (ncx_lcp(c.toks, ids, pc) < pc) continue;
                        if (!ncx_imgs_prefix_match(c.imgs, req_img_h, req_img_b)) continue;
                        if (!best_parked_ckpt || pc > best_parked_ckpt->toks.size()) {
                            best_parked = pp.get();
                            best_parked_ckpt = &c;
                        }
                    }
                }
            }
            if (spill_on) {
                for (auto& se : spilled) {
                    for (size_t ci = 0; ci < se.ckpt_lens.size(); ++ci) {
                        const size_t pc = (size_t)se.ckpt_lens[ci];
                        if (pc >= ids.size()) continue;
                        if (ncx_lcp(se.toks, ids, pc) < pc) continue;
                        if (!ncx_imgs_prefix_match(se.ckpt_imgs[ci], req_img_h, req_img_b)) continue;
                        if (pc > best_spill_pc) {
                            best_spill = &se;
                            best_spill_ci = (int)ci;
                            best_spill_pc = pc;
                        }
                    }
                }
            }
        }
        const size_t live_pc = best ? best->toks.size() : 0;
        const size_t park_pc = best_parked_ckpt ? best_parked_ckpt->toks.size() : 0;
        const bool use_spill = best_spill && best_spill_pc > live_pc && best_spill_pc > park_pc;
        std::unique_ptr<NcxParkedConv> spill_loaded;
        if (use_spill) {
            NcxSpillEntry dummy;
            spill_loaded.reset(new NcxParkedConv());
            if (ncx_spill_read(best_spill->path, (int)e.kv_type, false, dummy, spill_loaded.get()) &&
                best_spill_ci >= 0 && (size_t)best_spill_ci < spill_loaded->ckpts.size()) {
                best_spill->used = ++spill_clock;
                best_parked = spill_loaded.get();
                best_parked_ckpt = &spill_loaded->ckpts[(size_t)best_spill_ci];
            } else {
                spill_loaded.reset();
            }
        }
        const bool use_parked = best_parked && best_parked_ckpt && (!best || best_parked_ckpt->toks.size() > best->toks.size());
        const NcxCkpt* chosen = use_parked ? best_parked_ckpt : best;
        const size_t chosen_pc = chosen ? chosen->toks.size() : 0;
        std::vector<NcxImgSig> new_live_imgs;
        bool has_new_img_tokens = false;
        if (has_img) {
            // Only encode images that are NOT already inside the matched prefix checkpoint!
            const size_t img_skip = chosen ? chosen->imgs.size() : 0;
            if (chosen) new_live_imgs = chosen->imgs;
            std::vector<uint16_t> all;
            size_t total_new = 0;
            bool bad = false;
            if (img_skip < image_paths.size() && !e.vision_swap_pack.empty()) {
                const double t_sw0 = now_s();
                const bool swap_gpu = (e.peer != nullptr);
                if (swap_gpu) e.peer->suspend_for_vision();
                double t_load = 0, t_enc = 0;
                {
                    NcxVision swap_vis;
                    if (swap_gpu) swap_vis.cuda_device = e.peer->dev1();
                    std::string verr;
                    const double tl0 = now_s();
                    if (!swap_vis.load(e.vision_swap_pack, swap_gpu, verr)) {
                        std::printf("ERR image_failed %s\n", verr.c_str());
                        bad = true;
                    } else {
                        t_load = (now_s() - tl0) * 1000.0;
                        const double te0 = now_s();
                        for (size_t k = img_skip; k < image_paths.size(); ++k) {
                            std::vector<float> chw;
                            int ih = 0, iw = 0, gh = 0, gw = 0;
                            std::vector<uint16_t> emb;
                            if (!ncx_load_image_rgb(image_paths[k], 0, 0, chw, &ih, &iw) || !swap_vis.encode(chw.data(), ih, iw, emb, gh, gw, verr)) {
                                std::printf("ERR image_failed %s\n", verr.c_str());
                                bad = true;
                                break;
                            }
                            const int nt = gh * gw;
                            total_new += (size_t)nt;
                            all.insert(all.end(), emb.begin(), emb.end());
                            new_live_imgs.push_back(NcxImgSig{req_img_h[k], req_img_b[k], nt});
                        }
                        t_enc = (now_s() - te0) * 1000.0;
                    }
                }
                double t_res = 0;
                if (swap_gpu) {
                    const double tr0 = now_s();
                    std::string rerr;
                    if (!e.peer->resume_after_vision(e.pack, rerr)) {
                        std::fprintf(stderr, "[ncx] vision-swap FATAL resume failed: %s\n", rerr.c_str());
                        std::printf("ERR image_failed %s\n", rerr.c_str());
                        bad = true;
                    }
                    t_res = (now_s() - tr0) * 1000.0;
                }
                std::fprintf(stderr, "[ncx] vision-swap (%s): %zu image(s), load %.0fms + encode %.0fms + restore %.0fms = %.0fms\n",
                             swap_gpu ? "GPU1" : "CPU", image_paths.size() - img_skip, t_load, t_enc, t_res, (now_s() - t_sw0) * 1000.0);
            } else {
                for (size_t k = img_skip; k < image_paths.size(); ++k) {
                    std::vector<float> chw;
                    int ih = 0, iw = 0, gh = 0, gw = 0;
                    std::string verr;
                    std::vector<uint16_t> emb;
                    if (!ncx_load_image_rgb(image_paths[k], 0, 0, chw, &ih, &iw) || !vis->encode(chw.data(), ih, iw, emb, gh, gw, verr)) {
                        std::printf("ERR image_failed %s\n", verr.c_str());
                        bad = true;
                        break;
                    }
                    const int nt = gh * gw;
                    total_new += (size_t)nt;
                    all.insert(all.end(), emb.begin(), emb.end());
                    new_live_imgs.push_back(NcxImgSig{req_img_h[k], req_img_b[k], nt});
                }
            }
            if (bad) { std::fflush(stdout); continue; }
            size_t n10_tail = 0;
            for (size_t i = chosen_pc; i < ids.size(); ++i) n10_tail += (ids[i] == 10);
            if (n10_tail != total_new) {
                std::printf("ERR image_token_count %zu placeholders vs %zu image tokens\n", n10_tail, total_new);
                std::fflush(stdout);
                continue;
            }
            e.img_emb.swap(all);
            e.img_count = total_new;
            e.img_next = 0;
            has_new_img_tokens = (total_new > 0);
            e.img_active = has_new_img_tokens;
        }
        const double t0 = now_s();
        bool mtp_live = e.mtp.loaded && g_serve_spec && !has_new_img_tokens;  // the MTP cells are kept in step through this request
        bool have_prev = false;
        if (use_parked) {
            best_parked->used = ++park_clock;
            park_live(best_parked, use_spill && best_spill ? best_spill->path : "");
            if (!best_parked_ckpt->mtp_ok) mtp_live = false;
            have_prev = true;
            const double tr0 = now_s();
            const size_t h2d_bytes = ncx_park_restore(e, *best_parked, *best_parked_ckpt);
            reused = (int)best_parked_ckpt->toks.size();
            live = best_parked_ckpt->toks;
            live_imgs = new_live_imgs;
            cks.clear();
            for (const auto& c : best_parked->ckpts) {
                if (c.toks.size() <= (size_t)reused && ncx_lcp(c.toks, live, c.toks.size()) == c.toks.size() &&
                    ncx_imgs_match_live(c.imgs, live_imgs)) {
                    NcxCkpt copy = c;
                    copy.used = ++clock;
                    cks.push_back(std::move(copy));
                }
            }
            while ((int)cks.size() > max_ckpts) {
                size_t v = 0;
                for (size_t i = 1; i < cks.size(); ++i) if (cks[i].toks.size() < cks[v].toks.size()) v = i;
                cks.erase(cks.begin() + (long)v);
            }
            std::fprintf(stderr, "[ncx] conv-cache (%s): restored %d tokens (%.1f MiB H2D) in %.1f ms\n",
                         spill_loaded ? "SSD" : "RAM", reused, h2d_bytes / 1048576.0, (now_s() - tr0) * 1000.0);
            std::printf("RESUME %d\n", reused);
        } else if (best) {
            if ((conv_on || spill_on) && live.size() > best->toks.size() && (int)(live.size() - ncx_lcp(live, ids, live.size())) >= conv_min_tokens) park_live();
            if (!best->mtp_ok) mtp_live = false;
            have_prev = true;
            ncx_ckpt_restore(e, *best);
            reused = (int)best->toks.size();
            const_cast<NcxCkpt*>(best)->used = ++clock;
            live.resize((size_t)reused);  // KV beyond the resume point is about to be overwritten
            live_imgs = new_live_imgs;
            prune();
            std::printf("RESUME %d\n", reused);
        } else {
            park_live();
            e.reset();
            e.mtp.reset_ring(0);
            live.clear();
            live_imgs = new_live_imgs;
            cks.clear();
        }
        live.insert(live.end(), ids.begin() + reused, ids.end());
        if (mtp_live) e.mtp_begin_request(ids.data(), (int)ids.size());
        // ---- prefill ----
        const int n = (int)ids.size();
        int o = reused;
        bool stopped = false;
        double last_pp = t0;
        const int ppc = has_new_img_tokens ? tmax : e.pp_begin(n - o, tmax);  // sp-pp-pool: big prefill chunk on the row scratch borrowed from the cold hot slots (restored by the first decode step)
        while (o < n) {
            int T = std::min(ppc, n - o);
            const int to4k = 4096 - (o % 4096);
            if (to4k < T) T = to4k;
            if (ppc > tmax && T <= 8 && o + T < n) T = std::min(n - o, 9);  // never a decode-sized chunk in the middle of a borrowed prefill (it would end the borrow)
            e.forward(ids.data() + o, T);
            if (mtp_live) mtp_prefill_chunk(e, ids.data(), o, T, n, have_prev);
            o += T;
            if (o == n) e.logits(T - 1, 1);
            if (o < n && o % 4096 == 0) { std::vector<int> save(live); live.resize((size_t)o); add_ckpt(); live = std::move(save); }
            const double nw = now_s();
            if (nw - last_pp > 0.25 || o == n) {
                std::printf("PP %d %d %.2f %.2f\n", o, n, (nw - t0) * 1000.0, (o - reused) / std::max(1e-9, nw - t0));
                std::fflush(stdout);
                last_pp = nw;
            }
            if (stop_req()) { stopped = true; break; }
        }
        const double pp_ms = (now_s() - t0) * 1000.0;
        if (stopped) {
            if (e.pp_on) e.pp_end();
            live.resize((size_t)o);
            prune();
            std::printf("DONE 0 %d %.2f 0.00 stopped 0 0 %d 0 0\n", n, pp_ms, reused);
            std::fflush(stdout);
            continue;
        }
        add_ckpt();  // end of prompt
        if (max_new == 0) {
            if (e.pp_on) e.pp_end();
            std::printf("DONE 0 %d %.2f 0.00 length 0 0 %d %llu %llu\n", n, pp_ms, reused, (unsigned long long)(e.tier.hits - h0),
                        (unsigned long long)(e.tier.hits - h0 + e.tier.misses - m0));
            std::fflush(stdout);
            continue;
        }
        // ---- decode ----
        auto pick = [&]() -> int {
            if (temp <= 0.f) return e.argmax_row0();
            CK(cudaMemcpy(row.data(), e.d_logits, (size_t)VOCAB * 4, cudaMemcpyDeviceToHost));
            return ncx_sample(row, temp, top_p, min_p, top_k, rng);
        };
        int next = pick();
        int gen_cnt = 0;
        const char* finish = "length";
        const double tg0 = now_s();
        unsigned long long pred_drafted = 0, pred_accepted = 0, look_drafted = 0, look_accepted = 0;
        unsigned long long mtp_drafted = 0, mtp_accepted = 0, mtp_used = 0, mtp_cycles = 0, mtp_emitted = 0;
        // Speculative decode (greedy only): drafts from the client's predicted output and from the history, verified in one window.
        // Lossless: the output is what plain decoding gives (row-invariant kernels; CPU experts are off while this runs).
        if (temp <= 0.f && g_serve_spec) {
            static Spec2* sp = nullptr;  // costs and acceptance estimates carry over from request to request
            if (!sp) sp = new Spec2(e);
            Spec2& S = *sp;
            S.cfg.use_mtp = mtp_live && e.acfg.spec_mtp;  // the MTP cells are filled during prefill and checkpointed (sp-draft)
            S.cfg.rho0 = e.acfg.spec_rho0;
            S.cfg.max_t = e.acfg.spec_max_t;
            std::vector<int> pred;
            {
                const char* p = predcsv.c_str();
                char* endp = nullptr;
                while (*p) {
                    long v = std::strtol(p, &endp, 10);
                    if (endp == p) break;
                    if (v < 0 || v >= VOCAB) { pred.clear(); break; }  // a draft outside the vocabulary is dropped (drafts are only guesses)
                    pred.push_back((int)v);
                    p = endp;
                    if (*p == ',') ++p;
                }
            }
            S.set_prediction(pred);
            S.begin(ids, next);
            if (mtp_live) e.mtp_note_tokens(&next, 1);
            const bool cpu_prev = e.cpu_experts_on;
            e.cpu_experts_on = e.spec_allow_cpu_experts();
            std::vector<int> emitted;
            int y = next;
            std::printf("T %d\n", y);
            std::fflush(stdout);
            ++gen_cnt;
            if (y == 2) finish = "stop";
            while (std::strcmp(finish, "length") == 0 && gen_cnt < max_new && e.pos + 2 < e.max_ctx) {
                if (stop_req()) { finish = "stopped"; break; }
                S.cfg.max_t = std::max(1, std::min(e.acfg.spec_max_t, e.max_ctx - e.pos - 1));
                bool stop = false;
                const int n = spec2_cycle(S, y, max_new - gen_cnt, emitted, stop);
                live.push_back(y);  // y was fed
                for (int i = 0; i + 1 < n; ++i) live.push_back(emitted[(size_t)i]);  // so were the accepted drafts; the last emitted token is not fed yet
                for (int i = 0; i < n; ++i) { std::printf("T %d\n", emitted[(size_t)i]); ++gen_cnt; }
                std::fflush(stdout);
                if (n <= 0) break;
                y = emitted.back();
                if (stop || y == 2) { finish = (y == 2) ? "stop" : "length"; break; }
            }
            e.cpu_experts_on = cpu_prev;
            if (e.mtp.anchor_ready) { --e.mtp.mpos; e.mtp.anchor_ready = false; }
            if (std::getenv("NCX_SPEC_DEBUG")) std::fprintf(stderr, "[ncx] spec end: live %zu pos %d gen %d finish %s mpos %d\n", live.size(), e.pos, gen_cnt, finish, e.mtp.mpos);
            pred_drafted = S.st.drafted[0]; pred_accepted = S.st.accepted[0];
            look_drafted = S.st.drafted[1]; look_accepted = S.st.accepted[1];
            mtp_drafted = S.st.drafted[2]; mtp_accepted = S.st.accepted[2];
            mtp_used = S.st.used[2];
            mtp_cycles = S.st.plain + S.st.used[0] + S.st.used[1] + S.st.used[2];
            mtp_emitted = S.st.emitted;
            next = -1;
            if (gen_cnt >= max_new && std::strcmp(finish, "stop") != 0 && std::strcmp(finish, "stopped") != 0) finish = "length";
        }
        while (next >= 0 && gen_cnt < max_new) {
            if (stop_req()) { finish = "stopped"; break; }
            std::printf("T %d\n", next);
            std::fflush(stdout);
            ++gen_cnt;
            if (next == 2) { finish = "stop"; break; }
            if (gen_cnt >= max_new || e.pos + 1 >= e.max_ctx) { finish = "length"; break; }
            e.forward(&next, 1);
            live.push_back(next);
            e.logits(0, 1);
            next = pick();
        }
        const double tg_ms = (now_s() - tg0) * 1000.0;
        add_ckpt();  // end of generation (covers the prompt and every token fed back)
        // DONE ... <expert_hits> <expert_lookups> <pred_drafted> <pred_accepted>  (the two last fields: tokens proposed from the request's
        // `predict=` ids and how many of them the target accepted; history-lookup drafts are counted on stderr)
        std::printf("DONE %d %d %.2f %.2f %s %llu %llu %d %llu %llu %llu %llu\n", gen_cnt, n, pp_ms, tg_ms, finish, mtp_accepted, mtp_drafted, reused,
                    (unsigned long long)(e.tier.hits - h0), (unsigned long long)(e.tier.hits - h0 + e.tier.misses - m0), pred_drafted, pred_accepted);
        if (mtp_drafted || mtp_used)
            std::fprintf(stderr, "[ncx] MTP_STATS used=%llu accepted=%llu drafted=%llu cycles=%llu emitted=%llu\n",
                         mtp_used, mtp_accepted, mtp_drafted, mtp_cycles, mtp_emitted);
        if (look_drafted || pred_drafted)
            std::fprintf(stderr, "[ncx] spec: pred %llu/%llu accepted, lookup %llu/%llu accepted, %d tokens in %.0f ms\n", pred_accepted, pred_drafted, look_accepted, look_drafted,
                         gen_cnt, tg_ms);
        std::fflush(stdout);
    }
    rd.detach();
    return 0;
}
