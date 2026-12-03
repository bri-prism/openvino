// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// clang-format off
#include <algorithm>

#include "gather_matmul_gen_micro.hpp"
#include "gathermatmul_sort_gen.hpp"
#include "gathermatmul_gather_gen.hpp"
#include "gathermatmul_batched_gemm_gen.hpp"
#include "gathermatmul_scatter_gen.hpp"
// clang-format on

#include "../primitive_ocl_base.hpp"
#include "../utils/jitter.hpp"
#include "../utils/kernel_generator.hpp"
#include "common_utils/dispatch_utils.hpp"
#include "common_utils/jitter.hpp"
#include "gather_matmul_impl.hpp"
#include <array>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cstring>
#include <memory>
#include <vector>
#include <map>
#ifdef _WIN32
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#else
#    include <fcntl.h>
#    include <unistd.h>
#endif

#include "gathermatmul_t1_dpas_gen.hpp"
#include "gathermatmul_t1_gen.hpp"
#include "gather_matmul_inst.h"
#include "ocl_v2/utils/fused_ops_jitter.hpp"

#ifdef OV_GPU_WITH_ONEDNN_MICROKERNELS
#    include <cstdlib>
#    include <memory>
#    include <oneapi/dnnl/dnnl.hpp>
#    include <unordered_map>

#    include "intel_gpu/primitives/swiglu.hpp"
#    include "intel_gpu/runtime/lru_cache.hpp"
#endif

namespace ov::intel_gpu::ocl {
namespace {
#ifdef OV_GPU_WITH_ONEDNN_MICROKERNELS
inline bool is_prefill_stage(const RuntimeParams& params) {
    const auto& input_shape = params.input_layouts[0].get_partial_shape();
    const auto n_tokens = input_shape[1];
    if (n_tokens.is_dynamic()) {
        return false;
    }
    return n_tokens.get_length() > 1;
}

constexpr int32_t BATCHED_PREFILL_THRESHOLD = 16;

inline bool use_batched_prefill(const GatherMatmulRuntimeParams* rtp) {
    return rtp->n_tokens > BATCHED_PREFILL_THRESHOLD;
}

inline bool has_fused_swiglu(const kernel_impl_params& params) {
    return std::any_of(params.fused_desc.begin(), params.fused_desc.end(), [](const auto& fd) {
        return fd.template is_type<swiglu>();
    });
}

// Local to avoid an ocl_v2 → onednn link dependency.
inline dnnl::memory::data_type convert_data_type(cldnn::data_types dt) {
    switch (dt) {
    case cldnn::data_types::f32:
        return dnnl::memory::data_type::f32;
    case cldnn::data_types::f16:
        return dnnl::memory::data_type::f16;
    case cldnn::data_types::i8:
        return dnnl::memory::data_type::s8;
    case cldnn::data_types::u8:
        return dnnl::memory::data_type::u8;
    case cldnn::data_types::i32:
        return dnnl::memory::data_type::s32;
    case cldnn::data_types::i4:
        return dnnl::memory::data_type::s4;
    case cldnn::data_types::u4:
        return dnnl::memory::data_type::u4;
    case cldnn::data_types::u2:
        return dnnl::memory::data_type::u2;
    default:
        throw std::invalid_argument("[GPU] gather_matmul: unsupported cldnn->onednn type conversion");
    }
}

// OCL micro + batched_gemm kernels are u4/i4-only; everything else must take the onednn-grouped path.
inline bool weights_need_onednn_grouped(const kernel_impl_params& params) {
    const auto& weights_layout = params.input_layouts[gather_matmul::BGMInputIdx::WEIGHT];
    const auto dt = weights_layout.data_type;
    return dt != cldnn::data_types::u4 && dt != cldnn::data_types::i4;
}
#endif

// Expert cache (OV_GGUF_EXPERT_CACHE, raw blocks): the WEIGHT input holds `slots` experts; the rest stay in the GGUF
// file. Per primitive instance an LRU maps expert -> slot; a miss reads the expert's raw blocks from the file into the
// least recently used slot that the current pass does not need. Ids are remapped to slots on the host (UMA: reading
// them is a mapped read once the router kernels finish) and reach the kernel through internal buffer 23.
//
// The GatherMatmuls that share one router output (a MoE layer's gate, up and down) form a group. All members see the
// same ids, so their residency is identical. For decode (one token) the first member (leader) plans the token for
// every member and reads every missed expert's bytes for all members in one concurrent batch; the other members then
// reuse its remapped ids without waiting on the queue. Multi-token launches (prefill) run per member in passes.

// OV_GPU_EXPERT_CACHE_STATS=1: time spent waiting for the router (queue drain), reading, and planning, printed at exit.
struct ExpertStats {
    double wait_ms = 0, read_ms = 0, plan_ms = 0, copy_ms = 0;  // copy_ms: host->device commits of missed experts (part of plan_ms)
    uint64_t leads = 0, follows = 0, passes = 0, reads = 0, read_bytes = 0;
    bool on = std::getenv("OV_GPU_EXPERT_CACHE_STATS") != nullptr;
    ~ExpertStats() {
        if (on)
            std::fprintf(stderr, "[expert-cache stats] leads %llu follows %llu passes %llu | wait %.1f ms, read %.1f ms (%llu reads, %.2f GB), plan %.1f ms (device copies %.1f ms)\n",
                         (unsigned long long)leads, (unsigned long long)follows, (unsigned long long)passes, wait_ms, read_ms,
                         (unsigned long long)reads, read_bytes / 1e9, plan_ms, copy_ms);
    }
    static ExpertStats& get() {
        static ExpertStats st;
        return st;
    }
};
inline double ms_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

// Process-wide unbuffered reader: one overlapped handle per file and a reusable staging arena. Data returned by read()
// stays valid until the next read(); every caller drains the queue before reading again, so pending copies are done.
class ExpertReader {
public:
    struct Req {
        const std::string* path;
        uint64_t begin;
        uint64_t bytes;
        const uint8_t* data = nullptr;
        uint64_t arena_off = 0;  // offset of data inside the USM staging buffer (OV_GPU_EXPERT_CACHE_USM_STAGING)
    };
    // OV_GPU_EXPERT_CACHE_USM_STAGING=1: the staging arena is GPU-visible USM host memory, so a commit is a GPU copy
    // enqueued before the launch instead of a CPU memcpy into the pool. Decode safety: the arena is reused by the next
    // layer's read, which happens after that layer's router wait, i.e. after this layer's copies have run (in-order queue).
    static bool usm_staging() {
        static const bool on = [] {
            const char* v = std::getenv("OV_GPU_EXPERT_CACHE_USM_STAGING");
            return v && v[0] == '1' && v[1] == '\0';
        }();
        return on;
    }
    void use_engine(cldnn::engine* e) {
        if (usm_staging() && !m_eng)
            m_eng = e;
    }
    const cldnn::memory::ptr& usm() const { return m_usm; }
    static ExpertReader& get() {
        static ExpertReader r;
        return r;
    }
    void read(std::vector<Req>& reqs) {
        if (reqs.empty())
            return;
        std::vector<uint64_t> a0(reqs.size()), len(reqs.size()), off(reqs.size());
        uint64_t total = 0;
        for (size_t i = 0; i < reqs.size(); ++i) {
            a0[i] = reqs[i].begin / kAlign * kAlign;
            len[i] = (reqs[i].begin + reqs[i].bytes + kAlign - 1) / kAlign * kAlign - a0[i];
            off[i] = total;
            total += len[i];
        }
        reserve(static_cast<size_t>(total));
        const auto t_read = std::chrono::steady_clock::now();
#ifdef _WIN32
        std::vector<OVERLAPPED> ovs(reqs.size());
        while (m_events.size() < reqs.size())
            m_events.push_back(CreateEventW(nullptr, TRUE, FALSE, nullptr));
        for (size_t i = 0; i < reqs.size(); ++i) {
            HANDLE h = handle(*reqs[i].path);
            ovs[i] = OVERLAPPED{};
            ovs[i].Offset = static_cast<DWORD>(a0[i] & 0xffffffffu);
            ovs[i].OffsetHigh = static_cast<DWORD>(a0[i] >> 32);
            ResetEvent(m_events[i]);
            ovs[i].hEvent = m_events[i];
            if (!ReadFile(h, m_arena + off[i], static_cast<DWORD>(len[i]), nullptr, &ovs[i]))
                OPENVINO_ASSERT(GetLastError() == ERROR_IO_PENDING, "[GPU] expert cache: ReadFile failed (", GetLastError(), ")");
        }
        for (size_t i = 0; i < reqs.size(); ++i) {
            DWORD got = 0;
            const BOOL ok = GetOverlappedResult(handle(*reqs[i].path), &ovs[i], &got, TRUE);
            OPENVINO_ASSERT(ok && got >= reqs[i].begin - a0[i] + reqs[i].bytes, "[GPU] expert cache: read failed (", GetLastError(), ")");
        }
#else
        for (size_t i = 0; i < reqs.size(); ++i) {
            const ssize_t got = pread(handle(*reqs[i].path), m_arena + off[i], len[i], static_cast<off_t>(a0[i]));
            OPENVINO_ASSERT(got >= static_cast<ssize_t>(reqs[i].begin - a0[i] + reqs[i].bytes), "[GPU] expert cache: read failed");
        }
#endif
        for (size_t i = 0; i < reqs.size(); ++i) {
            reqs[i].data = m_arena + off[i] + (reqs[i].begin - a0[i]);
            reqs[i].arena_off = m_usm_skew + off[i] + (reqs[i].begin - a0[i]);
        }
        m_reads += reqs.size();
        m_bytes += total;
        auto& st = ExpertStats::get();
        st.read_ms += ms_since(t_read);
        st.reads += reqs.size();
        st.read_bytes += total;
    }

private:
    static constexpr uint64_t kAlign = 4096;
    void reserve(size_t bytes) {
        if (bytes <= m_cap)
            return;
        if (m_eng) {
            const size_t want = bytes + kAlign;
            m_usm = m_eng->allocate_memory(cldnn::layout{ov::PartialShape{static_cast<int64_t>(want)}, ov::element::u8, cldnn::format::bfyx},
                                           cldnn::allocation_type::usm_host, false);
            auto* base = static_cast<uint8_t*>(m_usm->buffer_ptr());
            OPENVINO_ASSERT(base, "[GPU] expert cache: USM staging allocation failed");
            m_arena = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(base) + kAlign - 1) / kAlign * kAlign);
            m_usm_skew = static_cast<uint64_t>(m_arena - base);
            m_cap = bytes;
            return;
        }
#ifdef _WIN32
        if (m_arena)
            VirtualFree(m_arena, 0, MEM_RELEASE);
        m_arena = static_cast<uint8_t*>(VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
#else
        std::free(m_arena);
        m_arena = static_cast<uint8_t*>(std::aligned_alloc(kAlign, (bytes + kAlign - 1) / kAlign * kAlign));
#endif
        OPENVINO_ASSERT(m_arena, "[GPU] expert cache: staging allocation failed");
        m_cap = bytes;
    }
#ifdef _WIN32
    HANDLE handle(const std::string& path) {
        auto it = m_handles.find(path);
        if (it != m_handles.end())
            return it->second;
        const int wn = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
        std::wstring wpath(static_cast<size_t>(wn), L'\0');
        MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wpath.data(), wn);
        // OV_GPU_EXPERT_CACHE_BUFFERED=1: read misses through the Windows file cache. Evicted experts then stay in
        // standby memory (not counted against the commit limit) and a re-miss is a RAM copy instead of an SSD read.
        static const bool buffered = [] {
            const char* v = std::getenv("OV_GPU_EXPERT_CACHE_BUFFERED");
            return v && v[0] == '1' && v[1] == '\0';
        }();
        const DWORD flags = (buffered ? 0 : FILE_FLAG_NO_BUFFERING) | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS;
        HANDLE h = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, flags, nullptr);
        OPENVINO_ASSERT(h != INVALID_HANDLE_VALUE, "[GPU] expert cache: cannot open ", path);
        m_handles[path] = h;
        return h;
    }
    std::map<std::string, HANDLE> m_handles;
    std::vector<HANDLE> m_events;
#else
    int handle(const std::string& path) {
        auto it = m_handles.find(path);
        if (it != m_handles.end())
            return it->second;
        const int fd = ::open(path.c_str(), O_RDONLY);
        OPENVINO_ASSERT(fd >= 0, "[GPU] expert cache: cannot open ", path);
        m_handles[path] = fd;
        return fd;
    }
    std::map<std::string, int> m_handles;
#endif
    uint8_t* m_arena = nullptr;
    size_t m_cap = 0;
    cldnn::engine* m_eng = nullptr;
    cldnn::memory::ptr m_usm;
    uint64_t m_usm_skew = 0;

public:
    uint64_t m_reads = 0, m_bytes = 0;
};

class ExpertCache;
struct ExpertGroup {
    std::vector<ExpertCache*> members;  // members[0] leads decode
    uint64_t step = 0;
    std::vector<int32_t> remap;         // the leader's remapped ids for `step`
    std::vector<ExpertCache*> synced;   // members the leader updated for `step`
};

class ExpertCache {
public:
    ExpertCache(std::string path, uint64_t offset, uint64_t expert_bytes, int64_t total, size_t slots, const std::string& init)
        : m_path(std::move(path)), m_offset(offset), m_bytes(expert_bytes), m_total(total), m_slots(slots),
          m_slot_of(static_cast<size_t>(total), -1), m_expert_in(slots), m_last_use(slots, 0) {
        // The FE filled slot s with expert init[s] (or expert s when no list was given).
        std::vector<int32_t> list;
        for (size_t a = 0, b; a < init.size(); a = b + 1) {
            b = init.find(',', a);
            if (b == std::string::npos)
                b = init.size();
            list.push_back(static_cast<int32_t>(std::stol(init.substr(a, b - a))));
        }
        OPENVINO_ASSERT(list.empty() || list.size() >= slots, "[GPU] expert cache: init list has ", list.size(), " entries for ", slots, " slots");
        if (list.size() > slots)
            m_fill.assign(list.begin() + static_cast<std::ptrdiff_t>(slots), list.end());  // order for a grown pool
        for (size_t s = 0; s < slots; ++s) {
            const int32_t e = list.empty() ? static_cast<int32_t>(s) : list[s];
            OPENVINO_ASSERT(e >= 0 && e < total && m_slot_of[static_cast<size_t>(e)] < 0, "[GPU] expert cache: bad init expert ", e);
            m_slot_of[static_cast<size_t>(e)] = static_cast<int32_t>(s);
            m_expert_in[s] = e;
        }
        m_trace = std::getenv("OV_GPU_EXPERT_CACHE_TRACE") != nullptr;
        m_mutate = std::getenv("OV_GPU_EXPERT_CACHE_MUTATE") != nullptr;
    }
    ExpertCache(const ExpertCache&) = delete;
    ExpertCache& operator=(const ExpertCache&) = delete;
    ~ExpertCache() {
        if (m_group) {
            auto& mem = m_group->members;
            mem.erase(std::remove(mem.begin(), mem.end(), this), mem.end());
            auto& syn = m_group->synced;
            syn.erase(std::remove(syn.begin(), syn.end(), this), syn.end());
        }
        if (m_trace)
            std::fprintf(stderr, "[expert-cache] %s+%llu: %llu misses\n", m_path.c_str(), static_cast<unsigned long long>(m_offset),
                         static_cast<unsigned long long>(m_misses));
    }

    void join(const std::string& key, cldnn::memory::ptr pool) {
        static std::map<std::string, std::shared_ptr<ExpertGroup>> groups;
        auto& g = groups[key];
        if (!g)
            g = std::make_shared<ExpertGroup>();
        m_group = g;
        m_pool = std::move(pool);
        g->members.push_back(this);
        if (m_trace)
            std::fprintf(stderr, "[expert-cache] %s+%llu: pool allocation type %d, host ptr %p\n", m_path.c_str(),
                         static_cast<unsigned long long>(m_offset), static_cast<int>(m_pool->get_allocation_type()), m_pool->buffer_ptr());
    }
    ExpertGroup& group() { return *m_group; }
    const cldnn::memory::ptr& pool() const { return m_pool; }

    // OV_GPU_EXPERT_CACHE_SLOTS=M > compiled slots: move to a runtime pool of M slots (allocated at the first launch,
    // after the host model is gone, so the compile-time pool can stay tiny). Resident experts keep their slots; the new
    // slots start empty and are filled by misses before any resident expert is evicted.
    void grow(size_t slots, cldnn::memory::ptr pool, cldnn::stream& stream) {
        pool->copy_from(stream, *m_pool, 0, 0, m_slots * static_cast<size_t>(m_bytes), true);
        for (size_t s = 0; s < m_slots; ++s)
            m_last_use[s] = 1;
        m_expert_in.resize(slots, -1);
        m_last_use.resize(slots, 0);
        const size_t old_slots = m_slots;
        m_slots = slots;
        m_pool = std::move(pool);
        // Fill the new slots with the next experts of the init order (hot first), so the first prompt does not start cold.
        std::vector<std::pair<int32_t, int32_t>> todo;
        size_t next = old_slots;
        for (int32_t e : m_fill) {
            if (next >= slots)
                break;
            if (e >= 0 && e < m_total && m_slot_of[static_cast<size_t>(e)] < 0)
                todo.emplace_back(e, static_cast<int32_t>(next++));
        }
        for (size_t b = 0; b < todo.size(); b += kBatch) {
            std::vector<ExpertReader::Req> reqs;
            for (size_t i = b; i < std::min(todo.size(), b + kBatch); ++i)
                reqs.push_back(request(todo[i].first));
            ExpertReader::get().use_engine(m_pool->get_engine());
            ExpertReader::get().read(reqs);
            for (size_t i = 0; i < reqs.size(); ++i) {
                const auto [e, sl] = todo[b + i];
                commit(reqs[i], sl, stream, true);
                m_slot_of[static_cast<size_t>(e)] = sl;
                m_expert_in[static_cast<size_t>(sl)] = e;
                m_last_use[static_cast<size_t>(sl)] = 1;
            }
        }
        if (m_trace)
            std::fprintf(stderr, "[expert-cache] %s+%llu: grown to %zu slots\n", m_path.c_str(), static_cast<unsigned long long>(m_offset), slots);
    }
    size_t slots() const { return m_slots; }
    // Verify both directions after all miss copies have completed. A slot may represent only one referenced expert.
    bool verify_resident(const std::vector<int32_t>& ids, const std::vector<int32_t>& remap, size_t& distinct) const {
        std::vector<int32_t> slot_owner(m_slots, -1);
        distinct = 0;
        for (size_t i = 0; i < ids.size(); ++i) {
            const int32_t e = ids[i], slot = remap[i];
            if (e < 0 || e >= m_total || slot < 0 || static_cast<size_t>(slot) >= m_slots ||
                m_slot_of[static_cast<size_t>(e)] != slot || m_expert_in[static_cast<size_t>(slot)] != e)
                return false;
            auto& owner = slot_owner[static_cast<size_t>(slot)];
            if (owner < 0) {
                owner = e;
                ++distinct;
            } else if (owner != e) {
                return false;
            }
        }
        return true;
    }
    bool leads() const { return m_group->members.front() == this; }
    uint64_t seen = 0;

    // Decode, leader: plan one token for every member of the group and load the missing experts for all of them
    // with one concurrent read. Returns the remapped ids (also kept in the group for the other members).
    void lead_decode(const std::vector<int32_t>& ids, cldnn::stream& stream) {
        auto& g = *m_group;
        const auto members = g.members;
        for (auto* m : members) {
            OPENVINO_ASSERT(m->m_slots == m_slots, "[GPU] expert cache: group members disagree on slot count");
            ++m->m_tick;
        }
        std::vector<char> in_pass(m_slots, 0);
        std::vector<int32_t> remap(ids.size(), -1);
        std::vector<std::pair<int32_t, int32_t>> misses;  // (expert, slot)
        for (size_t i = 0; i < ids.size(); ++i) {
            const int32_t e = ids[i];
            OPENVINO_ASSERT(e >= 0 && e < m_total, "[GPU] expert cache: expert id ", e, " out of range ", m_total);
            const int32_t s = m_slot_of[static_cast<size_t>(e)];
            if (s >= 0) {
                remap[i] = s;
                in_pass[static_cast<size_t>(s)] = 1;
                for (auto* m : members)
                    m->m_last_use[static_cast<size_t>(s)] = m->m_tick;
            }
        }
        for (size_t i = 0; i < ids.size(); ++i) {
            if (remap[i] >= 0)
                continue;
            const int32_t e = ids[i];
            int32_t s = m_slot_of[static_cast<size_t>(e)];
            if (s < 0) {
                s = victim(in_pass);
                OPENVINO_ASSERT(s >= 0, "[GPU] expert cache: one token needs more experts than slots");
                misses.emplace_back(e, s);
                for (auto* m : members)
                    m->assign(e, s);
            }
            remap[i] = s;
            in_pass[static_cast<size_t>(s)] = 1;
            for (auto* m : members)
                m->m_last_use[static_cast<size_t>(s)] = m->m_tick;
        }
        std::vector<ExpertReader::Req> reqs;
        std::vector<std::pair<ExpertCache*, int32_t>> dst;
        for (const auto& [e, s] : misses)
            for (auto* m : members) {
                reqs.push_back(m->request(e));
                dst.emplace_back(m, s);
            }
        ExpertReader::get().use_engine(m_pool->get_engine());
        ExpertReader::get().read(reqs);
        const auto t_copy = std::chrono::steady_clock::now();
        for (size_t i = 0; i < reqs.size(); ++i)
            dst[i].first->commit(reqs[i], dst[i].second, stream, false);
        ExpertStats::get().copy_ms += ms_since(t_copy);
        g.remap = std::move(remap);
        g.synced = members;
        ++g.step;
        seen = g.step;
    }

    // One pass (this member alone) over the positions not done yet: resident experts keep their slot; missing ones take
    // LRU slots not used in this pass until it is full. Writes remap (slot or -1), marks covered positions done.
    size_t plan_pass(const std::vector<int32_t>& ids, std::vector<char>& done, std::vector<int32_t>& remap, cldnn::stream& stream) {
        ++m_tick;
        std::vector<char> in_pass(m_slots, 0);
        std::fill(remap.begin(), remap.end(), -1);
        size_t covered = 0;
        for (size_t i = 0; i < ids.size(); ++i) {
            if (done[i])
                continue;
            const int32_t e = ids[i];
            OPENVINO_ASSERT(e >= 0 && e < m_total, "[GPU] expert cache: expert id ", e, " out of range ", m_total);
            const int32_t s = m_slot_of[static_cast<size_t>(e)];
            if (s >= 0) {
                remap[i] = s;
                in_pass[static_cast<size_t>(s)] = 1;
                m_last_use[static_cast<size_t>(s)] = m_tick;
                done[i] = 1;
                ++covered;
            }
        }
        std::vector<ExpertReader::Req> reqs;
        std::vector<int32_t> dst;
        for (size_t i = 0; i < ids.size(); ++i) {
            if (done[i])
                continue;
            const int32_t e = ids[i];
            int32_t s = m_slot_of[static_cast<size_t>(e)];
            if (s < 0) {
                s = victim(in_pass);
                if (s < 0)
                    continue;  // the pass is full: this expert waits for the next one
                assign(e, s);
                reqs.push_back(request(e));
                dst.push_back(s);
            }
            remap[i] = s;
            in_pass[static_cast<size_t>(s)] = 1;
            m_last_use[static_cast<size_t>(s)] = m_tick;
            done[i] = 1;
            ++covered;
        }
        for (size_t b = 0; b < reqs.size(); b += kBatch) {
            std::vector<ExpertReader::Req> chunk(reqs.begin() + b, reqs.begin() + std::min(reqs.size(), b + kBatch));
            ExpertReader::get().use_engine(m_pool->get_engine());
            ExpertReader::get().read(chunk);
            for (size_t i = 0; i < chunk.size(); ++i)
                commit(chunk[i], dst[b + i], stream, true);  // blocking: the arena is reused by the next chunk
        }
        return covered;
    }

private:
    static constexpr size_t kBatch = 32;

    int32_t victim(const std::vector<char>& in_pass) const {
        int32_t best = -1;
        for (size_t s = 0; s < m_slots; ++s) {
            if (!in_pass[s] && (best < 0 || m_last_use[s] < m_last_use[static_cast<size_t>(best)]))
                best = static_cast<int32_t>(s);
        }
        return best;
    }
    void assign(int32_t e, int32_t s) {
        const int32_t old = m_expert_in[static_cast<size_t>(s)];
        if (old >= 0)
            m_slot_of[static_cast<size_t>(old)] = -1;
        m_slot_of[static_cast<size_t>(e)] = s;
        m_expert_in[static_cast<size_t>(s)] = e;
        ++m_misses;
        if (m_trace)
            std::fprintf(stderr, "[expert-cache] %s+%llu: expert %d -> slot %d (evicts %d)\n", m_path.c_str(),
                         static_cast<unsigned long long>(m_offset), e, s, old);
    }
    ExpertReader::Req request(int32_t e) const {
        // OV_GPU_EXPERT_CACHE_MUTATE=1 (gate control only): a miss loads the NEXT expert's bytes.
        const int64_t src = m_mutate ? (static_cast<int64_t>(e) + 1) % m_total : e;
        return ExpertReader::Req{&m_path, m_offset + static_cast<uint64_t>(src) * m_bytes, m_bytes};
    }
    void commit(const uint8_t* data, int32_t s, cldnn::stream& stream, bool blocking) {
        m_pool->copy_from(stream, data, 0, static_cast<size_t>(s) * static_cast<size_t>(m_bytes), static_cast<size_t>(m_bytes), blocking);
    }
    void commit(const ExpertReader::Req& r, int32_t s, cldnn::stream& stream, bool blocking) {
        const auto& usm = ExpertReader::get().usm();
        if (usm)
            m_pool->copy_from(stream, *usm, static_cast<size_t>(r.arena_off), static_cast<size_t>(s) * static_cast<size_t>(m_bytes),
                              static_cast<size_t>(m_bytes), blocking);
        else
            commit(r.data, s, stream, blocking);
    }

    std::string m_path;
    uint64_t m_offset, m_bytes;
    int64_t m_total;
    size_t m_slots;
    std::vector<int32_t> m_slot_of, m_expert_in;
    std::vector<uint64_t> m_last_use;
    std::vector<int32_t> m_fill;
    uint64_t m_tick = 0, m_misses = 0;
    bool m_trace = false, m_mutate = false;
    cldnn::memory::ptr m_pool;
    std::shared_ptr<ExpertGroup> m_group;
};

enum GatherMatmulInternalBufferIdx {
    GATHERED_A = 0,        // f16, n_tokens * top_k * K
    GROUP_EXPERT_IDS = 1,  // i32, n_all_experts * top_k
    GROUP_SLOT_IDS = 2,    // i32, n_all_experts * top_k
    GROUP_OFFSETS = 3,     // i32, n_all_experts * top_k
    GROUP_SIZES = 4,       // i32, n_all_experts * top_k
    TOKEN_MAP = 5,         // i32, n_tokens * top_k
    NUM_GROUPS = 6,        // i32, 1
    // Cumulative per-expert end-offsets consumed by dnnl::memory::desc::grouped().
    EXPERT_OFFSETS = 7,  // i32, n_all_experts
    // Conditionally allocated: dominates internal memory at typical MoE shapes.
    PACKED_OUT = 8,  // f16, n_tokens * top_k * N
};

class GatherMatmulOCLImpl : public PrimitiveImplOCL {
public:
    DECLARE_OBJECT_TYPE_SERIALIZATION(ov::intel_gpu::ocl::GatherMatmulOCLImpl)
#ifdef OV_GPU_WITH_ONEDNN_MICROKERNELS
    static constexpr bool prefill = true;

    // Per-token stages
    Stage::Ptr regular_micro_single_token = make_stage<GatherMatmulMicroGenerator>(!prefill);
    Stage::Ptr regular_micro_multi_tokens = make_stage<GatherMatmulMicroGenerator>(prefill);

    // Batched OCL prefill stages
    Stage::Ptr batched_sort = make_stage<GatherMatmulSortGenerator>();
    Stage::Ptr batched_gather = make_stage<GatherMatmulGatherGenerator>();
    Stage::Ptr batched_gemm = make_stage<GatherMatmulBatchedGemmGenerator>();

    // Onednn-grouped prefill stages (sort packs expert-major; scatter unpacks).
    Stage::Ptr onednn_sort = make_stage<GatherMatmulOnednnSortGenerator>();
    Stage::Ptr onednn_scatter = make_stage<GatherMatmulScatterGenerator>();
#endif
    // Base-3 ternary (t1) and binary (u1) weights: dp4a GEMV per (column, token, slot); from
    // gathermatmul_t1_dpas_min_tokens() tokens the expert-major int8 DPAS prefill (gathermatmul_t1_dpas.cl, 7 stages).
    Stage::Ptr t1_gemv = make_stage<GatherMatmulT1Generator>();
    Stage::Ptr t1_quant = make_stage<GatherMatmulT1Generator>(true);
    std::array<Stage::Ptr, 7> t1d = {make_stage<GatherMatmulT1DpasGenerator>(1),
                                     make_stage<GatherMatmulT1DpasGenerator>(2),
                                     make_stage<GatherMatmulT1DpasGenerator>(3),
                                     make_stage<GatherMatmulT1DpasGenerator>(4),
                                     make_stage<GatherMatmulT1DpasGenerator>(5),
                                     make_stage<GatherMatmulT1DpasGenerator>(6),
                                     make_stage<GatherMatmulT1DpasGenerator>(7)};

    explicit GatherMatmulOCLImpl() : PrimitiveImplOCL(GatherMatmulImpl::get_type_info_static()) {
#ifdef OV_GPU_WITH_ONEDNN_MICROKERNELS
        // GATHER_MATMUL_USE_ONEDNN_PREFILL gates the dnnl-grouped large-prefill path (default off).
        _use_onednn_grouped = std::getenv("GATHER_MATMUL_USE_ONEDNN_PREFILL") != nullptr;
#endif
    }
    explicit GatherMatmulOCLImpl(const RuntimeParams& impl_param) : GatherMatmulOCLImpl() {
        auto params = impl_param;
        GPU_DEBUG_TRACE_DETAIL << "GatherMatmul create stages for dynamic = " << params.is_dynamic() << "\n";
        if (std::getenv("OV_GPU_GATHERMATMUL_T1_DPAS_TRACE")) {
            const auto d = params.typed_desc<gather_matmul>();
            std::fprintf(stderr, "[t1-dpas] create: t1 %d u1 %d t1_k %lld weights %s inputs %zu supported %d\n", (int)d->weights_t1, (int)d->weights_u1,
                         (long long)d->t1_k, params.get_input_layout(gather_matmul::BGMInputIdx::WEIGHT).to_short_string().c_str(),
                         params.input_layouts.size(), (d->weights_t1 || d->weights_u1) ? (int)gathermatmul_t1_dpas_supported(params) : -1);
        }
        if (params.typed_desc<gather_matmul>()->cache_total > 0) {
            // GEMV handles partial passes; DPAS is enabled only for a fully resolved, verified launch.
            OPENVINO_ASSERT(gathermatmul_t1_raw_gemv_supported(params), "[GPU] expert cache needs the raw dp4a gemv path");
            if (gathermatmul_t1_shared_quant(params)) {
                add_stage(t1_quant, params);
            }
            add_stage(t1_gemv, params);
            if (expert_cache_dpas_prefill_enabled() && gathermatmul_t1_dpas_supported(params)) {
                for (auto& stage : t1d)
                    add_stage(stage, params);
            }
            return;
        }
        if (params.typed_desc<gather_matmul>()->weights_ptq1 || params.typed_desc<gather_matmul>()->weights_q1raw) {
            if (gathermatmul_t1_raw_gemv_supported(params)) {
                if (gathermatmul_t1_shared_quant(params)) {
                    add_stage(t1_quant, params);
                }
                add_stage(t1_gemv, params);
            }
            for (auto& st : t1d) {
                add_stage(st, params);
            }
            return;
        }
        if (params.typed_desc<gather_matmul>()->weights_t1 || params.typed_desc<gather_matmul>()->weights_u1) {
            if (gathermatmul_t1_shared_quant(params)) {
                add_stage(t1_quant, params);
            }
            add_stage(t1_gemv, params);
            if (gathermatmul_t1_dpas_supported(params) && gathermatmul_t1_dpas_min_tokens() > 0) {
                for (auto& st : t1d) {
                    add_stage(st, params);
                }
            }
            return;
        }

#ifdef OV_GPU_WITH_ONEDNN_MICROKERNELS
        // Non-u4/i4 weights have no functional OCL path; force onednn-grouped.
        const bool need_onednn_for_weights = weights_need_onednn_grouped(params);
        if (need_onednn_for_weights) {
            _use_onednn_grouped = true;
        }

        GPU_DEBUG_TRACE_DETAIL << "GatherMatmul :: use_onednn_grouped=" << _use_onednn_grouped << " need_onednn_for_weights=" << need_onednn_for_weights
                               << std::endl;

        add_stage(regular_micro_multi_tokens, params);
        add_stage(regular_micro_single_token, params);

        // Always registered: serve as fallback when onednn declines (e.g. fused swiglu).
        add_stage(batched_sort, params);
        add_stage(batched_gather, params);
        add_stage(batched_gemm, params);

        if (_use_onednn_grouped) {
            add_stage(onednn_sort, params);
            add_stage(onednn_scatter, params);
        }
#endif
    }

    [[nodiscard]] std::unique_ptr<primitive_impl> clone() const override {
        return make_deep_copy<GatherMatmulOCLImpl>(this);
    }

    std::vector<BufferDescriptor> get_internal_buffer_descs(const RuntimeParams& params) const override {
        std::vector<BufferDescriptor> descs;

        const auto& input_shape = params.input_layouts[gather_matmul::BGMInputIdx::INPUT].get_shape();
        const auto& weight_shape = params.input_layouts[gather_matmul::BGMInputIdx::WEIGHT].get_shape();
        const auto& indices_shape = params.input_layouts[gather_matmul::BGMInputIdx::INDICES].get_shape();

        size_t n_tokens = input_shape[1];
        size_t top_k = indices_shape[1];
        const auto desc = params.typed_desc<gather_matmul>();
        const bool packed_lowbit = desc->weights_t1 || desc->weights_u1 || desc->weights_ptq1 || desc->weights_q1raw;  // packed bytes; K is t1_k
        size_t k = packed_lowbit ? static_cast<size_t>(desc->t1_k)
                                 : (weight_shape.size() == 4 ? weight_shape[2] * weight_shape[3] : weight_shape[2]);
        size_t n_all_experts = packed_lowbit ? gathermatmul_t1_dpas_expert_count(params) : weight_shape[0];
        size_t max_groups = n_all_experts * top_k;

        if (packed_lowbit) {
            // t1 / u1: buffers 0..8 of the f16 paths are unused (placeholders keep the indices); 9.. for the DPAS prefill
            for (int i = 0; i <= 8; ++i) {
                descs.emplace_back(static_cast<size_t>(1), ov::element::i32);
            }
            if (gathermatmul_t1_dpas_supported(params)) {
                const size_t rows = n_tokens * top_k;
                const size_t ng = k / 128;
                const size_t max_sub = gathermatmul_t1_dpas_max_subtiles(rows, n_all_experts);
                descs.emplace_back((rows + 8) * ng, ov::element::f32);                                 // 9: XS
                descs.emplace_back((rows + 8) * ng, ov::element::i32);                                 // 10: XSUM
                descs.emplace_back(gathermatmul_t1_dpas_xd_elems(params, max_sub), ov::element::u16);  // 11: XD
                descs.emplace_back(2 * max_sub, ov::element::i32);                                     // 12: subtiles
                descs.emplace_back(3 * max_sub, ov::element::i32);                                     // 13: tiles
                descs.emplace_back(static_cast<size_t>(2), ov::element::i32);                          // 14: meta
                descs.emplace_back(n_all_experts, ov::element::i32);                                   // 15: counts
                descs.emplace_back(n_all_experts, ov::element::i32);                                   // 16: offsets
                descs.emplace_back(rows, ov::element::i32);                                            // 17: pos
                descs.emplace_back(rows, ov::element::i32);                                            // 18: row_token
                descs.emplace_back(rows, ov::element::i32);                                            // 19: row_slot
            }
            if (gathermatmul_t1_shared_quant(params)) {
                while (descs.size() < 20) {
                    descs.emplace_back(static_cast<size_t>(1), ov::element::i32);  // DPAS buffers absent: placeholders
                }
                const size_t xrows = std::max<size_t>(n_tokens * top_k, 1);
                descs.emplace_back(xrows * gathermatmul_t1_shared_xq_uints(params), ov::element::u32);  // 20: XQ (int8 permuted)
                descs.emplace_back(xrows * gathermatmul_t1_shared_groups(params), ov::element::f32);    // 21: XS
                descs.emplace_back(xrows * gathermatmul_t1_shared_groups(params), ov::element::i32);    // 22: XSUM
            }
            if (desc->cache_total > 0) {
                while (descs.size() < 23) {
                    descs.emplace_back(static_cast<size_t>(1), ov::element::i32);
                }
                descs.emplace_back(std::max<size_t>(n_tokens * top_k, 1), ov::element::i32);  // 23: ids remapped to pool slots
            }
            return descs;
        }

        // 0: gathered_A — f16, n_tokens * top_k * K
        descs.emplace_back(n_tokens * top_k * k, ov::element::f16);
        // 1: group_expert_ids — i32, max_groups
        descs.emplace_back(max_groups, ov::element::i32);
        // 2: group_slot_ids — i32, max_groups
        descs.emplace_back(max_groups, ov::element::i32);
        // 3: group_offsets — i32, max_groups
        descs.emplace_back(max_groups, ov::element::i32);
        // 4: group_sizes — i32, max_groups
        descs.emplace_back(max_groups, ov::element::i32);
        // 5: token_map — i32, n_tokens * top_k
        // Also used as scratch during sort (needs max_groups entries), ensure it's large enough
        descs.emplace_back(std::max(n_tokens * top_k, max_groups), ov::element::i32);
        // 6: num_groups — i32, 1
        descs.emplace_back(static_cast<size_t>(1), ov::element::i32);
        // 7: expert_offsets — cumulative exclusive ends per expert.
        descs.emplace_back(n_all_experts, ov::element::i32);

#ifdef OV_GPU_WITH_ONEDNN_MICROKERNELS
        // OR: env-var doesn't survive clone(), but execute() dispatches on dtype directly.
        if (_use_onednn_grouped || weights_need_onednn_grouped(params)) {
            // 8: packed dnnl::matmul output [total_tokens, N], unfused N.
            size_t n_val = weight_shape[1];
            descs.emplace_back(n_tokens * top_k * n_val, ov::element::f16);
        }
#endif

        return descs;
    }

    void update_rt_params(const primitive_inst& instance) override {
        if (m_rt_params == nullptr) {
            m_rt_params = std::make_unique<GatherMatmulRuntimeParams>();
        }
        update_stages_flags(instance);
        auto* rtp = static_cast<GatherMatmulRuntimeParams*>(m_rt_params.get());
        const auto& input_shape = instance.get_input_layout(gather_matmul::BGMInputIdx::INPUT).get_shape();
        const auto& indices_shape = instance.get_input_layout(gather_matmul::BGMInputIdx::INDICES).get_shape();
        rtp->n_activated_experts = static_cast<int32_t>(input_shape[0]);
        rtp->n_tokens = static_cast<int32_t>(input_shape[1]);
        rtp->top_k = static_cast<int32_t>(indices_shape[1]);
        GPU_DEBUG_TRACE_DETAIL << "GatherMatmul :: n_activated_experts=" << rtp->n_activated_experts << " n_tokens=" << rtp->n_tokens << " top_k=" << rtp->top_k
                               << "\n";
    }

    void update(primitive_inst& inst, const kernel_impl_params& impl_params) override {
        PrimitiveImplOCL::update(inst, impl_params);
        inst.update_shape_info_tensor(impl_params);
        update_rt_params(inst);
    }

    [[nodiscard]] event::ptr execute(const std::vector<event::ptr>& events, primitive_inst& instance) override {
        if (instance.get_impl_params()->typed_desc<gather_matmul>()->weights_t1 ||
            instance.get_impl_params()->typed_desc<gather_matmul>()->weights_u1 ||
            instance.get_impl_params()->typed_desc<gather_matmul>()->weights_ptq1 ||
            instance.get_impl_params()->typed_desc<gather_matmul>()->weights_q1raw) {
            update_rt_params(instance);
            if (instance.get_impl_params()->typed_desc<gather_matmul>()->cache_total > 0) {
                return execute_expert_cache(events, instance);
            }
            auto* t1_rtp = static_cast<GatherMatmulRuntimeParams*>(m_rt_params.get());
            // raw blocks without the dp4a decode kernel have only the DPAS path
            const bool raw = instance.get_impl_params()->typed_desc<gather_matmul>()->weights_ptq1 ||
                              instance.get_impl_params()->typed_desc<gather_matmul>()->weights_q1raw;
            const bool dpas_only = raw && !has_stage(t1_gemv);
            if (has_stage(t1d[6]) && (dpas_only || static_cast<size_t>(t1_rtp->n_tokens) >= gathermatmul_t1_dpas_min_tokens())) {
                GPU_DEBUG_TRACE_DETAIL << "GatherMatmul Execute t1/u1 DPAS prefill (n_tokens=" << t1_rtp->n_tokens << ")" << std::endl;
                if (std::getenv("OV_GPU_GATHERMATMUL_T1_DPAS_TRACE")) {
                    std::fprintf(stderr, "[t1-dpas] n_tokens %d top_k %d\n", t1_rtp->n_tokens, t1_rtp->top_k);
                }
                auto ev = execute_stage(events, instance, t1d[0]);
                for (size_t st = 1; st < t1d.size(); ++st) {
                    ev = execute_stage({ev}, instance, t1d[st]);
                }
                return ev;
            }
            if (std::getenv("OV_GPU_GATHERMATMUL_T1_DPAS_TRACE")) {
                std::fprintf(stderr, "[t1-gemv] raw %d n_tokens %d top_k %d\n", (int)raw, t1_rtp->n_tokens, t1_rtp->top_k);
            }
            if (has_stage(t1_quant)) {
                auto ev = execute_stage(events, instance, t1_quant);
                return execute_stage({ev}, instance, t1_gemv);
            }
            return execute_stage(events, instance, t1_gemv);
        }
#ifdef OV_GPU_WITH_ONEDNN_MICROKERNELS
        const auto& params = *instance.get_impl_params();
        bool is_prefill = is_prefill_stage(params);
        update_rt_params(instance);
        auto* rtp = static_cast<GatherMatmulRuntimeParams*>(m_rt_params.get());

        // Non-u4/i4 weights: dnnl is the only correctness-preserving path; route everything here.
        if (weights_need_onednn_grouped(params) && !has_fused_swiglu(params) && has_stage(onednn_sort) && has_stage(onednn_scatter) &&
            has_stage(batched_gather)) {
            GPU_DEBUG_TRACE_DETAIL << "GatherMatmul Execute onednn-grouped (non-u4/i4 weights, n_tokens=" << rtp->n_tokens << ")" << std::endl;
            return execute_onednn_grouped(events, instance);
        }

        if (is_prefill) {
            // Onednn-grouped large-prefill for u4/i4 — fused-swiglu still falls back to OCL batched_gemm.
            if (_use_onednn_grouped && rtp->n_tokens > BATCHED_PREFILL_THRESHOLD && !has_fused_swiglu(params) && has_stage(onednn_sort) &&
                has_stage(onednn_scatter) && has_stage(batched_gather)) {
                GPU_DEBUG_TRACE_DETAIL << "GatherMatmul Execute onednn-grouped prefill (n_tokens=" << rtp->n_tokens << ")" << std::endl;
                return execute_onednn_grouped(events, instance);
            }

            if (use_batched_prefill(rtp) && has_stage(batched_sort) && has_stage(batched_gather) && has_stage(batched_gemm)) {
                GPU_DEBUG_TRACE_DETAIL << "GatherMatmul Execute batched prefill pipeline (n_tokens=" << rtp->n_tokens << ")" << std::endl;
                auto sort_event = execute_stage(events, instance, batched_sort);
                auto gather_event = execute_stage({sort_event}, instance, batched_gather);
                return execute_stage({gather_event}, instance, batched_gemm);
            }
            if (has_stage(regular_micro_multi_tokens)) {
                GPU_DEBUG_TRACE_DETAIL << "GatherMatmul Execute prefill micro_multi_tokens stage (n_tokens=" << rtp->n_tokens << ")" << std::endl;
                return execute_stage(events, instance, regular_micro_multi_tokens);
            }
            OPENVINO_THROW("GatherMatmul Prefill stage is not available");

        } else {
            return execute_stage(events, instance, regular_micro_single_token);
        }
#else
        OPENVINO_THROW("gather_matmul is only supported on systolic platforms.");
#endif
        return nullptr;
    }

private:
    // Shared by clones of this impl (same weights pool, same residency).
    std::shared_ptr<ExpertCache> m_expert_cache;
    bool m_gate_key_printed = false;  // per-primitive DPAS gate trace (bisection), printed once

public:
    [[nodiscard]] cldnn::kernel_arguments_data get_arguments(const cldnn::primitive_inst& instance) const override {
        auto args = PrimitiveImplOCL::get_arguments(instance);
        if (m_expert_cache && m_expert_cache->pool()) {
            args.inputs.at(gather_matmul::BGMInputIdx::WEIGHT) = m_expert_cache->pool();
        }
        return args;
    }

private:

    // Expert cache: resolve this launch's experts on the host. Decode: the group leader plans and loads for all
    // members; the others reuse its remap with no queue wait. Otherwise one or more passes per member (a pass holds at
    // most `slots` distinct experts; positions outside it get slot -1 and keep the output of the pass that computes them).
    event::ptr execute_expert_cache(const std::vector<event::ptr>& events, primitive_inst& instance) {
        const auto& desc = *instance.get_impl_params()->typed_desc<gather_matmul>();
        auto& stream = instance.get_network().get_stream();
        if (!m_expert_cache) {
            const size_t slots = instance.get_input_layout(gather_matmul::BGMInputIdx::WEIGHT).get_shape()[0];
            m_expert_cache = std::make_shared<ExpertCache>(desc.cache_path, desc.cache_offset, desc.cache_expert_bytes, desc.cache_total, slots, desc.cache_init);
            const auto* ids_src = instance.dependencies().at(gather_matmul::BGMInputIdx::INDICES).first;
            m_expert_cache->join(ids_src->id() + "@" + std::to_string(reinterpret_cast<uintptr_t>(&instance.get_network())),
                                 instance.input_memory_ptr(gather_matmul::BGMInputIdx::WEIGHT));
            static const size_t grow_to = [] {
                const char* v = std::getenv("OV_GPU_EXPERT_CACHE_SLOTS");
                return v ? static_cast<size_t>(std::strtoull(v, nullptr, 10)) : size_t{0};
            }();
            const size_t total = static_cast<size_t>(desc.cache_total);
            const size_t target = std::min(grow_to, total);
            if (target > slots) {
                auto& eng = instance.get_network().get_engine();
                const cldnn::layout pl(ov::PartialShape{static_cast<int64_t>(target * desc.cache_expert_bytes)}, cldnn::data_types::u8, cldnn::format::bfyx);
                m_expert_cache->grow(target, eng.allocate_memory(pl, eng.get_preferred_memory_allocation_type(), false), stream);
                for (auto& st : _stages) {
                    st->kd.need_args_update = true;  // the weight argument is now the runtime pool
                }
            }
        }
        auto& cache = *m_expert_cache;
        auto& group = cache.group();
        const auto* rtp = static_cast<GatherMatmulRuntimeParams*>(m_rt_params.get());
        const size_t n = static_cast<size_t>(rtp->n_tokens) * static_cast<size_t>(rtp->top_k);
        auto remap_mem = instance.get_intermediates_memories().at(23);
        static const bool no_group = std::getenv("OV_GPU_EXPERT_CACHE_NO_GROUP") != nullptr;
        // Short launches (decode, and MTP verification of 1 + K tokens) take the group path; long prefill runs per member.
        const size_t min_tokens = gathermatmul_t1_dpas_min_tokens();
        // Per-primitive DPAS gate for bisection. Key = this primitive's id | indices input id |
        // weight input id | off=<expert data offset>. OV_GPU_EXPERT_CACHE_DPAS_LAYERS="a,b" allows only primitives whose
        // blk index (parsed from the key) equals an entry, or whose key contains an entry as a substring (e.g. off=123);
        // OV_GPU_EXPERT_CACHE_DPAS_SKIP_LAYERS excludes the same way. Unset = unchanged behaviour.
        const std::string gate_key = instance.id() + "|" + instance.dependencies().at(gather_matmul::BGMInputIdx::INDICES).first->id() +
                                     "|" + instance.dependencies().at(gather_matmul::BGMInputIdx::WEIGHT).first->id() +
                                     "|off=" + std::to_string(desc.cache_offset);
        const int layer = [&] {
            const auto p = gate_key.find("blk.");
            return p == std::string::npos ? -1 : std::atoi(gate_key.c_str() + p + 4);
        }();
        auto layer_listed = [&](const char* env) {
            const char* v = std::getenv(env);
            if (!v || !*v)
                return false;
            const std::string s(v);
            for (size_t i = 0; i < s.size();) {
                size_t j = s.find(',', i);
                if (j == std::string::npos)
                    j = s.size();
                const std::string e = s.substr(i, j - i);
                if (!e.empty()) {
                    const bool numeric = e.find_first_not_of("0123456789") == std::string::npos;
                    if ((numeric && layer >= 0 && std::atoi(e.c_str()) == layer) || (!numeric && gate_key.find(e) != std::string::npos))
                        return true;
                }
                i = j + 1;
            }
            return false;
        };
        if (std::getenv("OV_GPU_GATHERMATMUL_T1_DPAS_TRACE") && !m_gate_key_printed) {
            m_gate_key_printed = true;
            std::fprintf(stderr, "[t1-dpas] gate key: %s (layer %d)\n", gate_key.c_str(), layer);
        }
        static const bool has_allow = std::getenv("OV_GPU_EXPERT_CACHE_DPAS_LAYERS") != nullptr;
        const bool layer_ok = (!has_allow || layer_listed("OV_GPU_EXPERT_CACHE_DPAS_LAYERS")) &&
                              !layer_listed("OV_GPU_EXPERT_CACHE_DPAS_SKIP_LAYERS");
        const bool dpas_candidate = layer_ok && has_stage(t1d[6]) && min_tokens > 0 &&
                                    static_cast<size_t>(rtp->n_tokens) >= min_tokens;
        const bool decode = !dpas_candidate && !no_group && rtp->n_tokens <= 8 && n <= cache.slots();
        static const bool trace = std::getenv("OV_GPU_GATHERMATMUL_T1_DPAS_TRACE") != nullptr;
        auto trace_path = [&](size_t distinct, const char* path) {
            if (trace)
                std::fprintf(stderr, "[t1-dpas] cache layer %d off=%llu tokens %d distinct %zu path %s\n", layer,
                             (unsigned long long)desc.cache_offset, rtp->n_tokens, distinct, path);
        };
        auto count_distinct = [](const std::vector<int32_t>& values) {
            auto sorted = values;
            std::sort(sorted.begin(), sorted.end());
            return static_cast<size_t>(std::unique(sorted.begin(), sorted.end()) - sorted.begin());
        };

        auto launch = [&](std::vector<event::ptr> deps) {
            if (has_stage(t1_quant)) {
                deps = {execute_stage(deps, instance, t1_quant)};
            }
            return execute_stage(deps, instance, t1_gemv);
        };

        if (decode && !cache.leads() && group.step != cache.seen && group.remap.size() == n &&
            std::find(group.synced.begin(), group.synced.end(), &cache) != group.synced.end()) {
            cache.seen = group.step;
            ++ExpertStats::get().follows;
            std::vector<event::ptr> deps = events;
            deps.push_back(remap_mem->copy_from(stream, group.remap.data(), 0, 0, n * sizeof(int32_t), false));
            if (trace)
                trace_path(count_distinct(group.remap), "gemv");
            return launch(deps);
        }

        auto ids_mem = instance.input_memory_ptr(gather_matmul::BGMInputIdx::INDICES);
        OPENVINO_ASSERT(ids_mem->get_layout().data_type == cldnn::data_types::i32, "[GPU] expert cache: ids must be i32");
        auto& st = ExpertStats::get();
        auto t_wait = std::chrono::steady_clock::now();
        stream.wait_for_events(events);  // the router's ids must be final before the host reads them
        std::vector<int32_t> ids(n);
        {
            cldnn::mem_lock<int32_t, cldnn::mem_lock_type::read> lk(ids_mem, stream);
            std::memcpy(ids.data(), lk.data(), n * sizeof(int32_t));
        }
        st.wait_ms += ms_since(t_wait);
        if (decode && cache.leads()) {
            ++st.leads;
            const auto t_plan = std::chrono::steady_clock::now();
            const double r0 = st.read_ms;
            cache.lead_decode(ids, stream);
            st.plan_ms += ms_since(t_plan) - (st.read_ms - r0);
            std::vector<event::ptr> deps{remap_mem->copy_from(stream, group.remap.data(), 0, 0, n * sizeof(int32_t), false)};
            if (trace)
                trace_path(count_distinct(ids), "gemv");
            return launch(deps);
        }

        const size_t distinct_ids = (dpas_candidate || trace) ? count_distinct(ids) : 0;
        std::vector<int32_t> remap(n);
        std::vector<char> done(n, 0);
        size_t left = n;
        event::ptr ev;
        bool quantized = false;
        while (left > 0) {
            if (ev) {
                stream.wait_for_events({ev});  // the previous pass must be done with the pool slots and remapped ids
            }
            ++st.passes;
            const size_t covered = cache.plan_pass(ids, done, remap, stream);
            OPENVINO_ASSERT(covered > 0, "[GPU] expert cache: no progress (", left, " positions left)");
            left -= covered;
            size_t verified_distinct = 0;
            // A partial first pass (or any later pass) must never enter the sort, which cannot accept -1.
            const bool fully_resident = dpas_candidate && covered == n && left == 0 &&
                                        cache.verify_resident(ids, remap, verified_distinct) &&
                                        verified_distinct == distinct_ids;
            const bool use_dpas = dpas_candidate && fully_resident;
            trace_path(distinct_ids, use_dpas ? "dpas" : "gemv");
            if (use_dpas) {
                OPENVINO_ASSERT(verified_distinct == distinct_ids, "[GPU] expert cache: non-injective DPAS mapping");
                static const bool mutate = [] {
                    const char* v = std::getenv("OV_GPU_EXPERT_CACHE_DPAS_MUTATE");
                    return v && v[0] == '1' && v[1] == '\0';
                }();
                if (mutate && verified_distinct > 1) {
                    const int32_t a = remap.front();
                    const auto it = std::find_if(remap.begin(), remap.end(), [a](int32_t s) { return s != a; });
                    const int32_t b = *it;
                    for (auto& slot : remap)
                        if (slot == a) slot = b;
                        else if (slot == b) slot = a;
                }
            }
            remap_mem->copy_from(stream, remap.data(), 0, 0, n * sizeof(int32_t), true);
            std::vector<event::ptr> deps;
            if (ev) {
                deps.push_back(ev);
            }
            if (use_dpas) {
                // RISK: DPAS accumulation differs from GEMV; numerical and text gates must run before enabling in production.
                ev = execute_stage(deps, instance, t1d[0]);
                for (size_t stage = 1; stage < t1d.size(); ++stage)
                    ev = execute_stage({ev}, instance, t1d[stage]);
                continue;
            }
            if (has_stage(t1_quant) && !quantized) {
                deps = {execute_stage(deps, instance, t1_quant)};
                quantized = true;
            }
            ev = execute_stage(deps, instance, t1_gemv);
        }
        return ev;
    }

#ifdef OV_GPU_WITH_ONEDNN_MICROKERNELS
    // One entry per total_tokens; carries the wrappers we need at execute() time.
    struct OnednnGroupedKernel {
        dnnl::matmul::primitive_desc pd;
        dnnl::matmul prim;
        dnnl::memory::desc scale_md;  // valid iff is_quantized
        dnnl::memory::desc zp_md;     // valid iff is_quantized && has_zp
        dnnl::memory::desc bias_md;   // valid iff has_bias
        bool is_quantized = false;
        bool has_zp = false;
        bool has_bias = false;
        int32_t weight_group_size = -1;  // -1 ⇒ per-OC
    };

    bool _use_onednn_grouped = false;
    cldnn::LruCache<int, std::shared_ptr<OnednnGroupedKernel>> _grouped_kernels{32};

    OnednnGroupedKernel& get_grouped_kernel(int total_tokens, primitive_inst& instance) {
        if (_grouped_kernels.has(total_tokens)) {
            return *_grouped_kernels.get(total_tokens);
        }

        const auto& impl_params = *instance.get_impl_params();
        auto desc = impl_params.typed_desc<gather_matmul>();
        auto& engine = instance.get_network().get_engine();
        auto& dnnl_engine = engine.get_onednn_engine();

        const auto& input_layout = impl_params.input_layouts[gather_matmul::BGMInputIdx::INPUT];
        const auto& weights_layout = impl_params.input_layouts[gather_matmul::BGMInputIdx::WEIGHT];
        const auto& output_layout = impl_params.output_layouts[0];
        const auto& wshape = weights_layout.get_shape();

        auto a_dt = convert_data_type(input_layout.data_type);
        auto out_dt = convert_data_type(output_layout.data_type);
        auto w_dt = convert_data_type(weights_layout.data_type);
        // Zero points can be wider than the weights (e.g. u4 weights with u8 zero points).
        auto zp_dt = desc->has_zp ? convert_data_type(impl_params.input_layouts[gather_matmul::BGMInputIdx::WEIGHT_ZP].data_type) : w_dt;

        const dnnl::memory::dim num_experts = static_cast<dnnl::memory::dim>(wshape[0]);
        const dnnl::memory::dim N = static_cast<dnnl::memory::dim>(wshape[1]);
        const dnnl::memory::dim K = wshape.size() == 4 ? static_cast<dnnl::memory::dim>(wshape[2] * wshape[3]) : static_cast<dnnl::memory::dim>(wshape[2]);

        static const std::vector<cldnn::data_types> quantized_types = {cldnn::data_types::u4,
                                                                       cldnn::data_types::i4,
                                                                       cldnn::data_types::u8,
                                                                       cldnn::data_types::i8,
                                                                       cldnn::data_types::u2};
        bool is_quantized = std::any_of(quantized_types.begin(), quantized_types.end(), [&](cldnn::data_types t) {
            return t == weights_layout.data_type;
        });

        int32_t weight_group_size = -1;
        if (is_quantized) {
            const auto& scale_layout = impl_params.input_layouts[gather_matmul::BGMInputIdx::WEIGHT_SCALE];
            const auto& sshape = scale_layout.get_shape();
            // Scales: [E, N, G] (rank-3) or [E, N] (rank-2).
            size_t num_groups = (sshape.size() >= 3) ? sshape[2] : 1;
            OPENVINO_ASSERT(num_groups > 0 && (static_cast<size_t>(K) % num_groups) == 0,
                            "[GPU] gather_matmul: scale num_groups=",
                            num_groups,
                            " does not divide K=",
                            K);
            weight_group_size = (num_groups == 1) ? -1 : static_cast<int32_t>(K / num_groups);
            constexpr int32_t dnnl_decompression_group_alignment = 32;
            OPENVINO_ASSERT(weight_group_size <= 0 || (weight_group_size % dnnl_decompression_group_alignment) == 0,
                            "[GPU] gather_matmul: weight_group_size must be a multiple of ",
                            dnnl_decompression_group_alignment,
                            ", got ",
                            weight_group_size);
        }

        dnnl::primitive_attr attr;
        attr.set_fpmath_mode(dnnl::fpmath_mode::f16, true);

        if (is_quantized) {
            const bool has_groups = (weight_group_size > 0);
            if (has_groups) {
                // per-expert(0) × per-K-group(1) × per-N-channel(2)
                attr.set_scales(DNNL_ARG_WEIGHTS, (1 << 0) | (1 << 1) | (1 << 2), {weight_group_size, 1}, dnnl::memory::data_type::f16);
                if (desc->has_zp) {
                    attr.set_zero_points(DNNL_ARG_WEIGHTS, (1 << 0) | (1 << 1) | (1 << 2), {weight_group_size, 1}, zp_dt);
                }
            } else {
                // per-expert(0) × per-N-channel(2), no K-grouping
                attr.set_scales(DNNL_ARG_WEIGHTS, (1 << 0) | (1 << 2), {}, dnnl::memory::data_type::f16);
                if (desc->has_zp) {
                    attr.set_zero_points(DNNL_ARG_WEIGHTS, (1 << 0) | (1 << 2), {}, zp_dt);
                }
            }
        }

        // Grouped src/dst: rows grouped by expert along axis-0 (s32 end-offsets).
        auto src_md = dnnl::memory::desc::grouped(dnnl::memory::dims{total_tokens, K}, a_dt, 0, num_experts, dnnl::memory::data_type::s32);
        auto dst_md = dnnl::memory::desc::grouped(dnnl::memory::dims{total_tokens, N}, out_dt, 0, num_experts, dnnl::memory::data_type::s32);
        // Logical [E, K, N], physical layout acb ⇒ stored as [E, N, K].
        auto w_md = dnnl::memory::desc(dnnl::memory::dims{num_experts, K, N}, w_dt, dnnl::memory::format_tag::acb);

        auto gk = std::make_shared<OnednnGroupedKernel>();
        gk->is_quantized = is_quantized;
        gk->has_zp = is_quantized && desc->has_zp;
        gk->has_bias = desc->has_bias;
        gk->weight_group_size = weight_group_size;

        if (desc->has_bias) {
            const auto& bias_layout = impl_params.input_layouts[gather_matmul::BGMInputIdx::BIAS];
            auto b_dt = convert_data_type(bias_layout.data_type);
            // Logical [E, 1, N] flattens to dnnl {E, N}.
            gk->bias_md = dnnl::memory::desc(dnnl::memory::dims{num_experts, N}, b_dt, dnnl::memory::format_tag::ab);
            gk->pd = dnnl::matmul::primitive_desc(dnnl_engine, src_md, w_md, gk->bias_md, dst_md, attr);
        } else {
            gk->pd = dnnl::matmul::primitive_desc(dnnl_engine, src_md, w_md, dst_md, attr);
        }

        if (is_quantized) {
            const auto& scale_layout = impl_params.input_layouts[gather_matmul::BGMInputIdx::WEIGHT_SCALE];
            auto s_dt = convert_data_type(scale_layout.data_type);
            const bool has_groups = (weight_group_size > 0);
            if (has_groups) {
                const dnnl::memory::dim num_k_groups = K / weight_group_size;
                gk->scale_md = dnnl::memory::desc({num_experts, num_k_groups, N}, s_dt, dnnl::memory::format_tag::abc);
                if (gk->has_zp) {
                    gk->zp_md = dnnl::memory::desc({num_experts, num_k_groups, N}, zp_dt, dnnl::memory::format_tag::abc);
                }
            } else {
                gk->scale_md = dnnl::memory::desc({num_experts, N}, s_dt, dnnl::memory::format_tag::ab);
                if (gk->has_zp) {
                    gk->zp_md = dnnl::memory::desc({num_experts, N}, zp_dt, dnnl::memory::format_tag::ab);
                }
            }
        }

        gk->prim = dnnl::matmul(gk->pd);

        _grouped_kernels.add(total_tokens, gk);
        return *_grouped_kernels.get(total_tokens);
    }

    // Pipeline: onednn_sort → batched_gather → dnnl::matmul → onednn_scatter (in-order queue serializes).
    event::ptr execute_onednn_grouped(const std::vector<event::ptr>& events, primitive_inst& instance) {
        auto* rtp = static_cast<GatherMatmulRuntimeParams*>(m_rt_params.get());
        const int total_tokens = rtp->n_tokens * rtp->top_k;

        auto sort_event = execute_stage(events, instance, onednn_sort);
        auto gather_event = execute_stage({sort_event}, instance, batched_gather);

        auto& net = instance.get_network();
        auto& stream = net.get_stream();
        auto& dnn_stream = stream.get_onednn_stream();

        auto& gk = get_grouped_kernel(total_tokens, instance);
        const auto& impl_params = *instance.get_impl_params();
        auto desc = impl_params.typed_desc<gather_matmul>();

        const auto& intermediates = instance.get_intermediates_memories();
        OPENVINO_ASSERT(intermediates.size() > PACKED_OUT,
                        "[GPU] gather_matmul: onednn-grouped path requires internal buffer ",
                        PACKED_OUT,
                        " but only ",
                        intermediates.size(),
                        " buffers are allocated");

        auto& gathered_a_mem = *intermediates[GATHERED_A];
        auto& packed_out_mem = *intermediates[PACKED_OUT];
        auto& expert_offsets_mem = *intermediates[EXPERT_OFFSETS];

        auto src_dnn = gathered_a_mem.get_onednn_grouped_memory(gk.pd.src_desc(), expert_offsets_mem);
        auto dst_dnn = packed_out_mem.get_onednn_grouped_memory(gk.pd.dst_desc(), expert_offsets_mem);
        auto& weights_mem = *instance.input_memory_ptr(gather_matmul::BGMInputIdx::WEIGHT);
        auto w_dnn = weights_mem.get_onednn_memory(gk.pd.weights_desc());

        std::unordered_map<int, dnnl::memory> args{
            {DNNL_ARG_SRC, src_dnn},
            {DNNL_ARG_WEIGHTS, w_dnn},
            {DNNL_ARG_DST, dst_dnn},
        };

        if (gk.is_quantized) {
            auto& scale_mem = *instance.input_memory_ptr(gather_matmul::BGMInputIdx::WEIGHT_SCALE);
            args.insert({DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS, scale_mem.get_onednn_memory(gk.scale_md)});
            if (gk.has_zp) {
                auto& zp_mem = *instance.input_memory_ptr(gather_matmul::BGMInputIdx::WEIGHT_ZP);
                args.insert({DNNL_ARG_ATTR_ZERO_POINTS | DNNL_ARG_WEIGHTS, zp_mem.get_onednn_memory(gk.zp_md)});
            }
        }

        if (gk.has_bias) {
            auto& bias_mem = *instance.input_memory_ptr(gather_matmul::BGMInputIdx::BIAS);
            // Use the saved bias_md: pd.weights_desc() no-arg form shadows the base bias variant.
            args.insert({DNNL_ARG_BIAS, bias_mem.get_onednn_memory(gk.bias_md)});
        }

        gk.prim.execute(dnn_stream, args);

        return execute_stage({gather_event}, instance, onednn_scatter);
    }
#endif
};
}  // namespace

std::unique_ptr<primitive_impl> GatherMatmulImpl::create_impl(const program_node& node, const RuntimeParams& params) const {
    assert(node.is_type<gather_matmul>());
    return std::make_unique<GatherMatmulOCLImpl>(params);
}
}  // namespace ov::intel_gpu::ocl

BIND_BINARY_BUFFER_WITH_TYPE(cldnn::gather_matmul)
BIND_BINARY_BUFFER_WITH_TYPE(ov::intel_gpu::ocl::GatherMatmulOCLImpl)
