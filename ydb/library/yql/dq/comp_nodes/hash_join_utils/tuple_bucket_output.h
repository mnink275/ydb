#pragma once

#include "tuple.h"

#include <yql/essentials/minikql/defs.h>

#include <algorithm>
#include <cstring>
#include <limits>

namespace NKikimr::NMiniKQL::NPackedTuple {

// Both scalar and SIMD BucketPack have finished the fixed part and computed
// the same CRC. Keep variable fields and all their offsets local to this page.
inline bool AppendBucketRow(const TTupleLayout& layout, const ui8* const* columns,
                            ui32 start, ui8* res, ui32 hash, ui32 bucketsLogNum,
                            TPaddedPtr<TTupleData> reses, TPaddedPtr<TTupleData> overflows,
                            TBucketPageOutput* pages) {
    if (pages && pages->DropNullKeys && layout.HasNullKey(res)) {
        return true;
    }
    const ui32 bucket = pages ? hash & ((1u << bucketsLogNum) - 1)
                              : hash >> (sizeof(hash) * 8 - bucketsLogNum);
    auto& overflow = overflows[bucket];
    const size_t before = overflow.size();
    for (const auto& col : layout.VariableColumns) {
        auto dataOffset = ReadUnaligned<ui32>(
            columns[col.OriginalIndex] + sizeof(ui32) * start);
        auto nextOffset = ReadUnaligned<ui32>(
            columns[col.OriginalIndex] + sizeof(ui32) * (start + 1));
        auto size = nextOffset - dataOffset;
        const auto* data = size ? columns[col.OriginalIndex + 1] + dataOffset : nullptr;

        if (size >= col.DataSize) {
            res[col.Offset] = 255;

            auto prefixSize = (col.DataSize - 1 - 2 * sizeof(ui32));
            auto overflowSize = size - prefixSize;
            auto overflowOffset = overflow.size();

            MKQL_ENSURE(overflowOffset <= std::numeric_limits<ui32>::max() - overflowSize,
                        "overflow exceeds ui32 range");
            overflow.resize(overflowOffset + overflowSize);

            WriteUnaligned<ui32>(res + col.Offset + 1 +
                                    0 * sizeof(ui32),
                                overflowOffset);
            WriteUnaligned<ui32>(
                res + col.Offset + 1 + 1 * sizeof(ui32), overflowSize);
            std::memcpy(res + col.Offset + 1 + 2 * sizeof(ui32), data,
                        prefixSize);
            std::memcpy(overflow.data() + overflowOffset,
                        data + prefixSize, overflowSize);
        } else {
            Y_DEBUG_ABORT_UNLESS(size < 255);
            res[col.Offset] = size;
            if (size) {
                std::memcpy(res + col.Offset + 1, data, size);
            }
            std::memset(res + col.Offset + 1 + size, 0,
                        col.DataSize - (size + 1));
        }
    }

    auto& bytes = reses[bucket];
    const size_t width = layout.TotalRowSize;
    const size_t offset = bytes.size();
    if (pages && offset + width > bytes.capacity() && layout.VariableColumns.empty()) {
        const size_t limit = (pages->PageLimit / width + 1) * width;
        bytes.reserve(offset ? std::min(limit, offset * 2) : pages->InitialRows * width);
    }
    bytes.resize_uninitialized(offset + width);
    std::memcpy(bytes.data() + offset, res, width);
    if (!pages) {
        return true;
    }

    const size_t written = width + (overflow.size() - before);
    ++pages->RowCounts[bucket];
    if (bytes.size() + overflow.size() > pages->PageLimit) {
        pages->Detach(pages->Context, bucket);
    }
    // A single value can be larger than the entire batch. Make progress and
    // return to SpillWhile before encoding any further input.
    if (written >= pages->BytesLeft) {
        pages->NextRow = start + 1;
        return false;
    }
    pages->BytesLeft -= written;
    return true;
}

} // namespace NKikimr::NMiniKQL::NPackedTuple
