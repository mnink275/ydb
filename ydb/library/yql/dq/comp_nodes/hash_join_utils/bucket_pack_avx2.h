#pragma once

#include "block_layout_converter.h"
#include "join_defs.h"

#ifdef USE_X86_SIMD
#include <immintrin.h>
#include <util/system/cpu_id.h>

namespace NKikimr::NMiniKQL::NBucketPack {

struct TWord {
    const ui8* Data;
    ui32 Offset;
};

struct TMask {
    const ui8* Bits;
    ui32 Index;
};

inline bool CanPackWords(const NPackedTuple::TTupleLayout& layout) {
    if (!NX86::HaveAVX2() || !NX86::HaveSSE42() || layout.HasFloatingPointKeys ||
        layout.HasEqualNullsKeys || !layout.VariableColumns.empty() ||
        (layout.KeyColumnsNum != 1 && layout.KeyColumnsNum != 2) ||
        layout.Columns.size() <= layout.KeyColumnsNum) {
        return false;
    }
    for (size_t j = 0; j < layout.Columns.size(); ++j) {
        const auto& col = layout.Columns[j];
        const size_t offset = j < layout.KeyColumnsNum
            ? sizeof(ui32) + j * 8
            : layout.BitmaskOffset + layout.BitmaskSize + (j - layout.KeyColumnsNum) * 8;
        if (col.DataSize != 8 || col.Offset != offset) {
            return false;
        }
    }
    return true;
}

__attribute__((target("avx2")))
inline __m256i Load4(const ui8* data, size_t first) {
    return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + first * sizeof(ui64)));
}

__attribute__((target("avx2")))
inline void StorePairs(ui8* const* dst, size_t off, __m256i even, __m256i odd) {
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst[0] + off), _mm256_castsi256_si128(even));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst[1] + off), _mm256_castsi256_si128(odd));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst[2] + off), _mm256_extracti128_si256(even, 1));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst[3] + off), _mm256_extracti128_si256(odd, 1));
}

// One contiguous run of 8-byte fields in layout order. Call independently
// for keys and payload so a vector store can never straddle the bitmap.
__attribute__((target("avx2")))
inline void StoreRun(ui8* const* dst, const TWord* fields, size_t count, size_t first) {
    while (count >= 4) {
        const auto a = Load4(fields[0].Data, first);
        const auto b = Load4(fields[1].Data, first);
        const auto c = Load4(fields[2].Data, first);
        const auto d = Load4(fields[3].Data, first);
        const auto ab02 = _mm256_unpacklo_epi64(a, b);
        const auto ab13 = _mm256_unpackhi_epi64(a, b);
        const auto cd02 = _mm256_unpacklo_epi64(c, d);
        const auto cd13 = _mm256_unpackhi_epi64(c, d);
        const size_t off = fields[0].Offset;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst[0] + off), _mm256_permute2x128_si256(ab02, cd02, 0x20));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst[1] + off), _mm256_permute2x128_si256(ab13, cd13, 0x20));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst[2] + off), _mm256_permute2x128_si256(ab02, cd02, 0x31));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst[3] + off), _mm256_permute2x128_si256(ab13, cd13, 0x31));
        fields += 4;
        count -= 4;
    }
    if (count >= 2) {
        const auto a = Load4(fields[0].Data, first);
        const auto b = Load4(fields[1].Data, first);
        StorePairs(dst, fields[0].Offset, _mm256_unpacklo_epi64(a, b), _mm256_unpackhi_epi64(a, b));
        fields += 2;
        count -= 2;
    }
    if (count) {
        for (size_t lane = 0; lane < 4; ++lane) {
            std::memcpy(dst[lane] + fields[0].Offset, fields[0].Data + (first + lane) * sizeof(ui64), sizeof(ui64));
        }
    }
}

// Exactly one key and one payload, both 8 bytes, all valid. The 21-byte
// layout is hash[0..3], key[4..11], validity[12], payload[13..20].
// Insert the mask in each 128-bit lane and store the last byte separately.
// Null payload bits, if any, are cleared afterwards.
__attribute__((target("avx2")))
inline void StoreNarrow(ui8* const* dst, const ui8* keys, const ui8* payload, size_t first) {
    const auto a = Load4(keys, first);
    const auto b = Load4(payload, first);
    const auto shuf = _mm256_broadcastsi128_si256(
        _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, -1, 8, 9, 10, 11, 12, 13, 14));
    const auto mask = _mm256_set_epi64x(255, 0, 255, 0);
    const auto even = _mm256_shuffle_epi8(_mm256_unpacklo_epi64(a, b), shuf);
    const auto odd = _mm256_shuffle_epi8(_mm256_unpackhi_epi64(a, b), shuf);
    StorePairs(dst, 4, _mm256_or_si256(even, mask), _mm256_or_si256(odd, mask));
    for (size_t lane = 0; lane < 4; ++lane) {
        dst[lane][20] = payload[(first + lane) * sizeof(ui64) + 7];
    }
}

inline size_t ReserveSlot(TBucket& bucket, size_t width, size_t pageRows, size_t initialRows) {
    auto& page = bucket.BuildingPage;
    auto& bytes = page.PackedTuples;
    const size_t offset = bytes.size();
    if (Y_UNLIKELY(offset + width > bytes.capacity())) {
        bytes.reserve(offset ? std::min(pageRows * width, offset * 2) : initialRows * width);
    }
    bytes.resize_uninitialized(offset + width);
    ++page.NTuples;
    return offset;
}

inline void ClearNulls(ui8* bitmap, const TVector<TMask>& masks, size_t row) {
    for (const auto& mask : masks) {
        if (!(mask.Bits[row / 8] & (1u << (row % 8)))) {
            bitmap[mask.Index / 8] &= ~(1u << (mask.Index % 8));
        }
    }
}

template <size_t Keys, bool Narrow>
__attribute__((target("avx2,sse4.2")))
inline void PackGroups(const NPackedTuple::TTupleLayout& layout, const TVector<TWord>& words,
                       const TVector<TMask>& masks, std::span<TBucket> buckets, size_t first,
                       size_t end, size_t pageRows, size_t initialRows, bool dropNullKeys) {
    const size_t width = layout.TotalRowSize;
    for (size_t i = first; i < end; i += 4) {
        const size_t lanes = std::min<size_t>(4, end - i);
        ui32 hashes[4];
        TBucket* targets[4];
        unsigned skip = 0;
        if (dropNullKeys) {
            for (const auto& mask : masks) {
                if (mask.Index < Keys) {
                    for (size_t lane = 0; lane < lanes; ++lane) {
                        const size_t row = i + lane;
                        if (!(mask.Bits[row / 8] & (1u << (row % 8)))) {
                            skip |= 1u << lane;
                        }
                    }
                }
            }
        }
        bool canPack = lanes == 4;
        for (size_t lane = 0; lane < lanes; ++lane) {
            if (skip & (1u << lane)) {
                continue;
            }
            ui32 hash = 0;
            for (size_t j = 0; j < Keys; ++j) {
                const auto value = ReadUnaligned<ui64>(words[j].Data + (i + lane) * sizeof(ui64));
                hash = static_cast<ui32>(_mm_crc32_u64(hash, value));
            }
            hashes[lane] = hash;
            targets[lane] = &buckets[hash & (buckets.size() - 1)];
            // Even four identical destinations must fit without detaching.
            canPack &= targets[lane]->BuildingPage.NTuples + 4 < static_cast<i64>(pageRows);
        }
        if (Y_UNLIKELY(!canPack || skip)) {
            for (size_t lane = 0; lane < lanes; ++lane) {
                if (skip & (1u << lane)) {
                    continue;
                }
                auto& bucket = *targets[lane];
                const size_t offset = ReserveSlot(bucket, width, pageRows, initialRows);
                auto* row = bucket.BuildingPage.PackedTuples.data() + offset;
                WriteUnaligned<ui32>(row, hashes[lane]);
                std::memset(row + layout.BitmaskOffset, 0xff, layout.BitmaskSize);
                ClearNulls(row + layout.BitmaskOffset, masks, i + lane);
                for (const auto& word : words) {
                    std::memcpy(row + word.Offset, word.Data + (i + lane) * 8, 8);
                }
                if (bucket.BuildingPage.NTuples == static_cast<i64>(pageRows)) {
                    bucket.DetatchBuildingPage();
                }
            }
            continue;
        }

        // Two lanes can target the same bucket. A later resize may invalidate
        // earlier addresses, so remember only offsets until all slots exist.
        size_t offsets[4];
        for (size_t lane = 0; lane < 4; ++lane) {
            offsets[lane] = ReserveSlot(*targets[lane], width, pageRows, initialRows);
        }
        ui8* dst[4];
        for (size_t lane = 0; lane < 4; ++lane) {
            dst[lane] = targets[lane]->BuildingPage.PackedTuples.data() + offsets[lane];
            WriteUnaligned<ui32>(dst[lane], hashes[lane]);
        }
        if constexpr (Narrow) {
            StoreNarrow(dst, words[0].Data, words[1].Data, i);
        } else {
            StoreRun(dst, words.data(), Keys, i);
            StoreRun(dst, words.data() + Keys, words.size() - Keys, i);
            for (auto* row : dst) {
                std::memset(row + layout.BitmaskOffset, 0xff, layout.BitmaskSize);
            }
        }
        if (!masks.empty()) {
            for (size_t lane = 0; lane < 4; ++lane) {
                ClearNulls(dst[lane] + layout.BitmaskOffset, masks, i + lane);
            }
        }
    }
}

inline void PackWords(const NPackedTuple::TTupleLayout& layout, const IBlockLayoutConverter::TBucketPackInput& input,
                      std::span<TBucket> buckets, size_t first, size_t end, size_t pageRows, size_t initialRows,
                      bool dropNullKeys) {
    TVector<TWord> words;
    TVector<TMask> masks;
    words.reserve(layout.Columns.size());
    for (const auto& col : layout.Columns) {
        words.push_back({input.Data[col.OriginalIndex], col.Offset});
        if (const auto* bits = input.Valid[col.OriginalIndex]) {
            masks.push_back({bits, col.ColumnIndex});
        }
    }
    if (layout.KeyColumnsNum == 2) {
        PackGroups<2, false>(layout, words, masks, buckets, first, end, pageRows, initialRows, dropNullKeys);
    } else if (words.size() == 2) {
        PackGroups<1, true>(layout, words, masks, buckets, first, end, pageRows, initialRows, dropNullKeys);
    } else {
        PackGroups<1, false>(layout, words, masks, buckets, first, end, pageRows, initialRows, dropNullKeys);
    }
}

} // namespace NKikimr::NMiniKQL::NBucketPack
#endif
