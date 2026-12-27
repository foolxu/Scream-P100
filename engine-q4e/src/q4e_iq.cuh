// q4e_iq.cuh (12 Dec 2026): IQ3_S and IQ4_XS expert rows, for Unsloth's UD-Q3_K_XL of Qwen4-35B-A3B (its gate/up experts are
// IQ3_S in layers 0-23 and IQ4_XS in layers 24-39; down experts Q4_K, dense matrices Q8_0 as in UD-Q4_K_XL). The values are
// ggml's (ggml-common.h block_iq3_s / block_iq4_xs, dequantize_row_iq3_s / dequantize_row_iq4_xs, MIT); the grid below is ggml's
// iq3s_grid and iq4_lut8 is ggml's get_int_from_table_16 (MIT). Every sum is f32.
//
// IQ4_XS superblocks stay as in the file (136 bytes: d | scales_h | scales_l[4] | qs[128]). IQ3_S superblocks are moved at the
// load into 112 bytes so a quarter's bytes come in aligned loads (repack_iq3s in q4e.cu): qs[64] | signs[32] | qh[8] |
// scales[4] | d | pad 2 (the file's order is d | qs | qh | signs | scales, 110 bytes).
#pragma once

namespace q4e {

constexpr int IQ3S_SB = 112;    // as stored on the card (above)
constexpr int IQ4XS_SB = 136;
constexpr int IQ3S_QS = 0, IQ3S_SG = 64, IQ3S_QH = 96, IQ3S_SC = 104, IQ3S_D = 108;

// ggml's iq3s_grid: 512 rows of 4 magnitudes (odd, 1..15), one byte each
__device__ const uint32_t g_iq3s_grid[768] = {
    0x01010101, 0x01010103, 0x01010105, 0x0101010b, 0x0101010f, 0x01010301, 0x01010303, 0x01010305,
    0x01010309, 0x0101030d, 0x01010501, 0x01010503, 0x0101050b, 0x01010707, 0x01010901, 0x01010905,
    0x0101090b, 0x0101090f, 0x01010b03, 0x01010b07, 0x01010d01, 0x01010d05, 0x01010f03, 0x01010f09,
    0x01010f0f, 0x01030101, 0x01030103, 0x01030105, 0x01030109, 0x01030301, 0x01030303, 0x0103030b,
    0x01030501, 0x01030507, 0x0103050f, 0x01030703, 0x0103070b, 0x01030909, 0x01030d03, 0x01030d0b,
    0x01030f05, 0x01050101, 0x01050103, 0x0105010b, 0x0105010f, 0x01050301, 0x01050307, 0x0105030d,
    0x01050503, 0x0105050b, 0x01050701, 0x01050709, 0x01050905, 0x0105090b, 0x0105090f, 0x01050b03,
    0x01050b07, 0x01050f01, 0x01050f07, 0x01070107, 0x01070303, 0x0107030b, 0x01070501, 0x01070505,
    0x01070703, 0x01070707, 0x0107070d, 0x01070909, 0x01070b01, 0x01070b05, 0x01070d0f, 0x01070f03,
    0x01070f0b, 0x01090101, 0x01090307, 0x0109030f, 0x01090503, 0x01090509, 0x01090705, 0x01090901,
    0x01090907, 0x01090b03, 0x01090f01, 0x010b0105, 0x010b0109, 0x010b0501, 0x010b0505, 0x010b050d,
    0x010b0707, 0x010b0903, 0x010b090b, 0x010b090f, 0x010b0d0d, 0x010b0f07, 0x010d010d, 0x010d0303,
    0x010d0307, 0x010d0703, 0x010d0b05, 0x010d0f03, 0x010f0101, 0x010f0105, 0x010f0109, 0x010f0501,
    0x010f0505, 0x010f050d, 0x010f0707, 0x010f0b01, 0x010f0b09, 0x03010101, 0x03010103, 0x03010105,
    0x03010109, 0x03010301, 0x03010303, 0x03010307, 0x0301030b, 0x0301030f, 0x03010501, 0x03010505,
    0x03010703, 0x03010709, 0x0301070d, 0x03010b09, 0x03010b0d, 0x03010d03, 0x03010f05, 0x03030101,
    0x03030103, 0x03030107, 0x0303010d, 0x03030301, 0x03030309, 0x03030503, 0x03030701, 0x03030707,
    0x03030903, 0x03030b01, 0x03030b05, 0x03030f01, 0x03030f0d, 0x03050101, 0x03050305, 0x0305030b,
    0x0305030f, 0x03050501, 0x03050509, 0x03050705, 0x03050901, 0x03050907, 0x03050b0b, 0x03050d01,
    0x03050f05, 0x03070103, 0x03070109, 0x0307010f, 0x03070301, 0x03070307, 0x03070503, 0x0307050f,
    0x03070701, 0x03070709, 0x03070903, 0x03070d05, 0x03070f01, 0x03090107, 0x0309010b, 0x03090305,
    0x03090309, 0x03090703, 0x03090707, 0x03090905, 0x0309090d, 0x03090b01, 0x03090b09, 0x030b0103,
    0x030b0301, 0x030b0307, 0x030b0503, 0x030b0701, 0x030b0705, 0x030b0b03, 0x030d0501, 0x030d0509,
    0x030d050f, 0x030d0909, 0x030d090d, 0x030f0103, 0x030f0107, 0x030f0301, 0x030f0305, 0x030f0503,
    0x030f070b, 0x030f0903, 0x030f0d05, 0x030f0f01, 0x05010101, 0x05010103, 0x05010107, 0x0501010b,
    0x0501010f, 0x05010301, 0x05010305, 0x05010309, 0x0501030d, 0x05010503, 0x05010507, 0x0501050f,
    0x05010701, 0x05010705, 0x05010903, 0x05010907, 0x0501090b, 0x05010b01, 0x05010b05, 0x05010d0f,
    0x05010f01, 0x05010f07, 0x05010f0b, 0x05030101, 0x05030105, 0x05030301, 0x05030307, 0x0503030f,
    0x05030505, 0x0503050b, 0x05030703, 0x05030709, 0x05030905, 0x05030b03, 0x05050103, 0x05050109,
    0x0505010f, 0x05050503, 0x05050507, 0x05050701, 0x0505070f, 0x05050903, 0x05050b07, 0x05050b0f,
    0x05050f03, 0x05050f09, 0x05070101, 0x05070105, 0x0507010b, 0x05070303, 0x05070505, 0x05070509,
    0x05070703, 0x05070707, 0x05070905, 0x05070b01, 0x05070d0d, 0x05090103, 0x0509010f, 0x05090501,
    0x05090507, 0x05090705, 0x0509070b, 0x05090903, 0x05090f05, 0x05090f0b, 0x050b0109, 0x050b0303,
    0x050b0505, 0x050b070f, 0x050b0901, 0x050b0b07, 0x050b0f01, 0x050d0101, 0x050d0105, 0x050d010f,
    0x050d0503, 0x050d0b0b, 0x050d0d03, 0x050f010b, 0x050f0303, 0x050f050d, 0x050f0701, 0x050f0907,
    0x050f0b01, 0x07010105, 0x07010303, 0x07010307, 0x0701030b, 0x0701030f, 0x07010505, 0x07010703,
    0x07010707, 0x0701070b, 0x07010905, 0x07010909, 0x0701090f, 0x07010b03, 0x07010d07, 0x07010f03,
    0x07030103, 0x07030107, 0x0703010b, 0x07030309, 0x07030503, 0x07030507, 0x07030901, 0x07030d01,
    0x07030f05, 0x07030f0d, 0x07050101, 0x07050305, 0x07050501, 0x07050705, 0x07050709, 0x07050b01,
    0x07070103, 0x07070301, 0x07070309, 0x07070503, 0x07070507, 0x0707050f, 0x07070701, 0x07070903,
    0x07070907, 0x0707090f, 0x07070b0b, 0x07070f07, 0x07090107, 0x07090303, 0x0709030d, 0x07090505,
    0x07090703, 0x07090b05, 0x07090d01, 0x07090d09, 0x070b0103, 0x070b0301, 0x070b0305, 0x070b050b,
    0x070b0705, 0x070b0909, 0x070b0b0d, 0x070b0f07, 0x070d030d, 0x070d0903, 0x070f0103, 0x070f0107,
    0x070f0501, 0x070f0505, 0x070f070b, 0x09010101, 0x09010109, 0x09010305, 0x09010501, 0x09010509,
    0x0901050f, 0x09010705, 0x09010903, 0x09010b01, 0x09010f01, 0x09030105, 0x0903010f, 0x09030303,
    0x09030307, 0x09030505, 0x09030701, 0x0903070b, 0x09030907, 0x09030b03, 0x09030b0b, 0x09050103,
    0x09050107, 0x09050301, 0x0905030b, 0x09050503, 0x09050707, 0x09050901, 0x09050b0f, 0x09050d05,
    0x09050f01, 0x09070109, 0x09070303, 0x09070307, 0x09070501, 0x09070505, 0x09070703, 0x0907070b,
    0x09090101, 0x09090105, 0x09090509, 0x0909070f, 0x09090901, 0x09090f03, 0x090b010b, 0x090b010f,
    0x090b0503, 0x090b0d05, 0x090d0307, 0x090d0709, 0x090d0d01, 0x090f0301, 0x090f030b, 0x090f0701,
    0x090f0907, 0x090f0b03, 0x0b010105, 0x0b010301, 0x0b010309, 0x0b010505, 0x0b010901, 0x0b010909,
    0x0b01090f, 0x0b010b05, 0x0b010d0d, 0x0b010f09, 0x0b030103, 0x0b030107, 0x0b03010b, 0x0b030305,
    0x0b030503, 0x0b030705, 0x0b030f05, 0x0b050101, 0x0b050303, 0x0b050507, 0x0b050701, 0x0b05070d,
    0x0b050b07, 0x0b070105, 0x0b07010f, 0x0b070301, 0x0b07050f, 0x0b070909, 0x0b070b03, 0x0b070d0b,
    0x0b070f07, 0x0b090103, 0x0b090109, 0x0b090501, 0x0b090705, 0x0b09090d, 0x0b0b0305, 0x0b0b050d,
    0x0b0b0b03, 0x0b0b0b07, 0x0b0d0905, 0x0b0f0105, 0x0b0f0109, 0x0b0f0505, 0x0d010303, 0x0d010307,
    0x0d01030b, 0x0d010703, 0x0d010707, 0x0d010d01, 0x0d030101, 0x0d030501, 0x0d03050f, 0x0d030d09,
    0x0d050305, 0x0d050709, 0x0d050905, 0x0d050b0b, 0x0d050d05, 0x0d050f01, 0x0d070101, 0x0d070309,
    0x0d070503, 0x0d070901, 0x0d09050b, 0x0d090907, 0x0d090d05, 0x0d0b0101, 0x0d0b0107, 0x0d0b0709,
    0x0d0b0d01, 0x0d0d010b, 0x0d0d0901, 0x0d0f0303, 0x0d0f0307, 0x0f010101, 0x0f010109, 0x0f01010f,
    0x0f010501, 0x0f010505, 0x0f01070d, 0x0f010901, 0x0f010b09, 0x0f010d05, 0x0f030105, 0x0f030303,
    0x0f030509, 0x0f030907, 0x0f03090b, 0x0f050103, 0x0f050109, 0x0f050301, 0x0f05030d, 0x0f050503,
    0x0f050701, 0x0f050b03, 0x0f070105, 0x0f070705, 0x0f07070b, 0x0f070b07, 0x0f090103, 0x0f09010b,
    0x0f090307, 0x0f090501, 0x0f090b01, 0x0f0b0505, 0x0f0b0905, 0x0f0d0105, 0x0f0d0703, 0x0f0f0101,
    // ggml's iq3xxs_grid follows (index 512 + qs)
    0x04040404, 0x04040414, 0x04040424, 0x04040c0c, 0x04040c1c, 0x04040c3e, 0x04041404, 0x04041414,
    0x04041c0c, 0x04042414, 0x04043e1c, 0x04043e2c, 0x040c040c, 0x040c041c, 0x040c0c04, 0x040c0c14,
    0x040c140c, 0x040c142c, 0x040c1c04, 0x040c1c14, 0x040c240c, 0x040c2c24, 0x040c3e04, 0x04140404,
    0x04140414, 0x04140424, 0x04140c0c, 0x04141404, 0x04141414, 0x04141c0c, 0x04141c1c, 0x04141c3e,
    0x04142c0c, 0x04142c3e, 0x04143e2c, 0x041c040c, 0x041c043e, 0x041c0c04, 0x041c0c14, 0x041c142c,
    0x041c3e04, 0x04240c1c, 0x04241c3e, 0x04242424, 0x04242c3e, 0x04243e1c, 0x04243e2c, 0x042c040c,
    0x042c043e, 0x042c1c14, 0x042c2c14, 0x04341c2c, 0x04343424, 0x043e0c04, 0x043e0c24, 0x043e0c34,
    0x043e241c, 0x043e340c, 0x0c04040c, 0x0c04041c, 0x0c040c04, 0x0c040c14, 0x0c04140c, 0x0c04141c,
    0x0c041c04, 0x0c041c14, 0x0c041c24, 0x0c04243e, 0x0c042c04, 0x0c0c0404, 0x0c0c0414, 0x0c0c0c0c,
    0x0c0c1404, 0x0c0c1414, 0x0c14040c, 0x0c14041c, 0x0c140c04, 0x0c140c14, 0x0c14140c, 0x0c141c04,
    0x0c143e14, 0x0c1c0404, 0x0c1c0414, 0x0c1c1404, 0x0c1c1c0c, 0x0c1c2434, 0x0c1c3434, 0x0c24040c,
    0x0c24042c, 0x0c242c04, 0x0c2c1404, 0x0c2c1424, 0x0c2c2434, 0x0c2c3e0c, 0x0c34042c, 0x0c3e1414,
    0x0c3e2404, 0x14040404, 0x14040414, 0x14040c0c, 0x14040c1c, 0x14041404, 0x14041414, 0x14041434,
    0x14041c0c, 0x14042414, 0x140c040c, 0x140c041c, 0x140c042c, 0x140c0c04, 0x140c0c14, 0x140c140c,
    0x140c1c04, 0x140c341c, 0x140c343e, 0x140c3e04, 0x14140404, 0x14140414, 0x14140c0c, 0x14140c3e,
    0x14141404, 0x14141414, 0x14141c3e, 0x14142404, 0x14142c2c, 0x141c040c, 0x141c0c04, 0x141c0c24,
    0x141c3e04, 0x141c3e24, 0x14241c2c, 0x14242c1c, 0x142c041c, 0x142c143e, 0x142c240c, 0x142c3e24,
    0x143e040c, 0x143e041c, 0x143e0c34, 0x143e242c, 0x1c04040c, 0x1c040c04, 0x1c040c14, 0x1c04140c,
    0x1c04141c, 0x1c042c04, 0x1c04342c, 0x1c043e14, 0x1c0c0404, 0x1c0c0414, 0x1c0c1404, 0x1c0c1c0c,
    0x1c0c2424, 0x1c0c2434, 0x1c14040c, 0x1c14041c, 0x1c140c04, 0x1c14142c, 0x1c142c14, 0x1c143e14,
    0x1c1c0c0c, 0x1c1c1c1c, 0x1c241c04, 0x1c24243e, 0x1c243e14, 0x1c2c0404, 0x1c2c0434, 0x1c2c1414,
    0x1c2c2c2c, 0x1c340c24, 0x1c341c34, 0x1c34341c, 0x1c3e1c1c, 0x1c3e3404, 0x24040424, 0x24040c3e,
    0x24041c2c, 0x24041c3e, 0x24042c1c, 0x24042c3e, 0x240c3e24, 0x24141404, 0x24141c3e, 0x24142404,
    0x24143404, 0x24143434, 0x241c043e, 0x241c242c, 0x24240424, 0x24242c0c, 0x24243424, 0x242c142c,
    0x242c241c, 0x242c3e04, 0x243e042c, 0x243e0c04, 0x243e0c14, 0x243e1c04, 0x2c040c14, 0x2c04240c,
    0x2c043e04, 0x2c0c0404, 0x2c0c0434, 0x2c0c1434, 0x2c0c2c2c, 0x2c140c24, 0x2c141c14, 0x2c143e14,
    0x2c1c0414, 0x2c1c2c1c, 0x2c240c04, 0x2c24141c, 0x2c24143e, 0x2c243e14, 0x2c2c0414, 0x2c2c1c0c,
    0x2c342c04, 0x2c3e1424, 0x2c3e2414, 0x34041424, 0x34042424, 0x34042434, 0x34043424, 0x340c140c,
    0x340c340c, 0x34140c3e, 0x34143424, 0x341c1c04, 0x341c1c34, 0x34242424, 0x342c042c, 0x342c2c14,
    0x34341c1c, 0x343e041c, 0x343e140c, 0x3e04041c, 0x3e04042c, 0x3e04043e, 0x3e040c04, 0x3e041c14,
    0x3e042c14, 0x3e0c1434, 0x3e0c2404, 0x3e140c14, 0x3e14242c, 0x3e142c14, 0x3e1c0404, 0x3e1c0c2c,
    0x3e1c1c1c, 0x3e1c3404, 0x3e24140c, 0x3e24240c, 0x3e2c0404, 0x3e2c0414, 0x3e2c1424, 0x3e341c04,
};

// kvalues_iq4nl as the bytes of 4 words
constexpr uint32_t IQ4T0 = 0xBFAD9881u, IQ4T1 = 0xF6EADDCFu, IQ4T2 = 0x26190D01u, IQ4T3 = 0x71594535u;
// kvalues_iq4nl[v] for one index v < 16
__device__ __forceinline__ int iq4_kv(uint32_t v) {
    const uint32_t lo = __byte_perm(IQ4T0, IQ4T1, v & 7), hi = __byte_perm(IQ4T2, IQ4T3, v & 7);
    return (int) (int8_t) ((v & 8 ? hi : lo) & 0xFF);
}
// the 8 nibbles of w through kvalues_iq4nl (ggml's get_int_from_table_16): lo = the low nibbles' values (bytes 0..3 of w), hi =
// the high nibbles' values, each as 4 int8 bytes in order
__device__ __forceinline__ void iq4_lut8(uint32_t w, uint32_t& lo, uint32_t& hi) {
    const uint32_t q = w & 0x77777777u, sel = 0x32103210u | ((w & 0x88888888u) >> 1);
    const uint32_t t0 = __byte_perm(__byte_perm(IQ4T0, IQ4T1, q), __byte_perm(IQ4T2, IQ4T3, q), sel);
    const uint32_t t1 = __byte_perm(__byte_perm(IQ4T0, IQ4T1, q >> 16), __byte_perm(IQ4T2, IQ4T3, q >> 16), sel >> 16);
    lo = __byte_perm(t0, t1, 0x6420);
    hi = __byte_perm(t0, t1, 0x7531);
}
// 4 int8 bytes as exact floats (s8x4 of q4e_kern.cuh, here for the files included before it)
__device__ __forceinline__ float4 iq_s8x4(uint32_t w) {
    const uint32_t u = w ^ 0x80808080u;
    const float b = 8388608.f + 128.f;
    return make_float4(__int_as_float(__byte_perm(u, 0x4B000000u, 0x7650)) - b, __int_as_float(__byte_perm(u, 0x4B000000u, 0x7651)) - b,
                       __int_as_float(__byte_perm(u, 0x4B000000u, 0x7652)) - b, __int_as_float(__byte_perm(u, 0x4B000000u, 0x7653)) - b);
}
// the 4 magnitudes of IQ3_S grid row g with the signs of bits 0..3 of s: 4 int8 bytes (magnitudes >= 1: no carry between bytes)
__device__ __forceinline__ uint32_t iq3_signed(uint32_t g, uint32_t s) {
    const uint32_t m = (((s & 0xFu) * 0x00204081u) & 0x01010101u) * 0xFFu;
    return (g ^ m) + (m & 0x01010101u);
}
__device__ __forceinline__ uint32_t iq3_grid(uint32_t i) { return __ldg(&g_iq3s_grid[i]); }

// a quarter (64 values: 32-value blocks 2 q and 2 q + 1) of a superblock as loaded
template <int TY>
struct IQQ;
template <>
struct IQQ<T_IQ4_XS> {
    uint2 hd;        // d | scales_h, scales_l
    uint32_t w[8];   // the two blocks' 16 qs bytes each
};
template <>
struct IQQ<T_IQ3_S> {
    uint4 qs;   // the two blocks' 8 qs bytes each
    uint2 sg;   // their 4 sign bytes each
    uint4 tl;   // qh[8] | scales[4] | d | pad
};
template <int TY>
__device__ __forceinline__ void iq_qload(const uint8_t* __restrict__ b, int q, IQQ<TY>& r) {
    if constexpr (TY == T_IQ4_XS) {   // 8-byte aligned superblocks
        r.hd = __ldg((const uint2*) b);
        const uint8_t* p = b + 8 + 32 * q;
#pragma unroll
        for (int k = 0; k < 4; ++k) *(uint2*) &r.w[2 * k] = __ldg((const uint2*) (p + 8 * k));
    } else {
        r.qs = __ldg((const uint4*) (b + IQ3S_QS + 16 * q));
        r.sg = __ldg((const uint2*) (b + IQ3S_SG + 8 * q));
        r.tl = __ldg((const uint4*) (b + IQ3S_QH));
    }
}
__device__ __forceinline__ uint32_t iq_byte(uint32_t w, int i) { return (w >> (8 * i)) & 0xFFu; }
// four values of x at p: one 16-byte read, or (XU) four reads where p need not be 16-byte aligned: the T-agnostic window kernels
// keep x 65 floats a 64-value chunk (stage_padded), and a 16-byte read there faults with a misaligned address (#75)
template <bool XU>
__device__ __forceinline__ float4 iq_x4(const float* p) {
    if constexpr (XU) return make_float4(p[0], p[1], p[2], p[3]);
    else return *(const float4*) p;
}
// the quarter's dot with x[0..63] (its values in order); the same sums in every kernel that uses it. SG: IQ3_S's grid from gs
// (a block's copy in shared memory) instead of global memory (the same values); XU: x not 16-byte aligned (iq_x4)
template <int TY, bool SG = false, bool XU = false>
__device__ __forceinline__ float iq_qdot(const IQQ<TY>& r, int q, const float* xq, const uint32_t* gs = nullptr) {
    if constexpr (TY == T_IQ4_XS) {
        __half_raw dr;
        dr.x = (unsigned short) (r.hd.x & 0xFFFFu);
        const float d = __half2float(__half(dr));
        const uint32_t sh = r.hd.x >> 16;
        float acc = 0.f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int ib = 2 * q + i;
            const int ls = (int) (((r.hd.y >> (8 * (ib >> 1) + 4 * (ib & 1))) & 0xFu) | (((sh >> (2 * ib)) & 3u) << 4));
            float a = 0.f;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint32_t lo, hi;
                iq4_lut8(r.w[4 * i + k], lo, hi);
                const float4 fl = iq_s8x4(lo), fh = iq_s8x4(hi);
                const float4 xa = iq_x4<XU>(xq + 32 * i + 4 * k), xb = iq_x4<XU>(xq + 32 * i + 16 + 4 * k);
                a += fl.x * xa.x, a += fh.x * xb.x;
                a += fl.y * xa.y, a += fh.y * xb.y;
                a += fl.z * xa.z, a += fh.z * xb.z;
                a += fl.w * xa.w, a += fh.w * xb.w;
            }
            acc += d * (float) (ls - 32) * a;
        }
        return acc;
    } else {   // IQ3_S
        __half_raw dr;
        dr.x = (unsigned short) (r.tl.w & 0xFFFFu);
        const uint32_t scb = iq_byte(r.tl.z, q), fl = (r.tl.w >> 7) & 512u;
        const float d = __half2float(__half(dr)) * (fl ? 0.25f : 1.f);   // IQ3_XXS: pad bit 0 -> grid rows 512+
        const uint32_t qsw[4] = {r.qs.x, r.qs.y, r.qs.z, r.qs.w};
        const uint32_t qhw = q < 2 ? r.tl.x : r.tl.y;
        float acc = 0.f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint32_t qh = iq_byte(qhw, 2 * (q & 1) + i);
            const uint32_t sw = i ? r.sg.y : r.sg.x;
            float a = 0.f;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t w = qsw[2 * i + (l >> 1)];
                const uint32_t i1 = iq_byte(w, 2 * (l & 1)) | ((qh << (8 - 2 * l)) & 256u) | fl;
                const uint32_t i2 = iq_byte(w, 2 * (l & 1) + 1) | ((qh << (7 - 2 * l)) & 256u) | fl;
                const uint32_t g1 = SG ? gs[i1] : iq3_grid(i1), g2 = SG ? gs[i2] : iq3_grid(i2);
                const uint32_t s = iq_byte(sw, l);
                const float4 f1 = iq_s8x4(iq3_signed(g1, s)), f2 = iq_s8x4(iq3_signed(g2, s >> 4));
                const float4 xa = iq_x4<XU>(xq + 32 * i + 8 * l), xb = iq_x4<XU>(xq + 32 * i + 8 * l + 4);
                a += f1.x * xa.x, a += f2.x * xb.x;
                a += f1.y * xa.y, a += f2.y * xb.y;
                a += f1.z * xa.z, a += f2.z * xb.z;
                a += f1.w * xa.w, a += f2.w * xb.w;
            }
            acc += d * (float) (1 + 2 * (int) ((scb >> (4 * i)) & 0xFu)) * a;
        }
        return acc;
    }
}
template <int TY, bool XU = false>
__device__ __forceinline__ float iq_dot64(const uint8_t* __restrict__ b, int q, const float* __restrict__ x) {
    IQQ<TY> r;
    iq_qload<TY>(b, q, r);
    return iq_qdot<TY, false, XU>(r, q, x);
}
// block ib (32 values) with x[0..31]: the first-version kernels' groups of 32 (dot32)
template <int TY>
__device__ __forceinline__ float iq_blk32(const uint8_t* __restrict__ b, int ib, const float* __restrict__ x) {
    const int q = ib >> 1, i = ib & 1;
    if constexpr (TY == T_IQ4_XS) {
        const float d = h2f(b);
        const int sh = (int) __ldg(b + 2) | ((int) __ldg(b + 3) << 8);
        const int ls = ((__ldg(b + 4 + (ib >> 1)) >> (4 * (ib & 1))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
        float a = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint32_t lo, hi;
            iq4_lut8(*(const uint32_t*) (b + 8 + 32 * q + 16 * i + 4 * k), lo, hi);
            const float4 fl = iq_s8x4(lo), fh = iq_s8x4(hi);
            a += fl.x * x[4 * k] + fh.x * x[16 + 4 * k] + fl.y * x[4 * k + 1] + fh.y * x[17 + 4 * k] + fl.z * x[4 * k + 2] +
                 fh.z * x[18 + 4 * k] + fl.w * x[4 * k + 3] + fh.w * x[19 + 4 * k];
        }
        return d * (float) (ls - 32) * a;
    } else {
        const int sc = (__ldg(b + IQ3S_SC + q) >> (4 * i)) & 0xF;
        const uint8_t* qs = b + IQ3S_QS + 8 * ib;
        const uint32_t qh = __ldg(b + IQ3S_QH + ib), fl = (uint32_t) (__ldg(b + IQ3S_D + 2) & 1) << 9;
        const float d = h2f(b + IQ3S_D) * (fl ? 0.25f : 1.f);
        float a = 0.f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t g1 = iq3_grid(__ldg(qs + 2 * l) | ((qh << (8 - 2 * l)) & 256u) | fl);
            const uint32_t g2 = iq3_grid(__ldg(qs + 2 * l + 1) | ((qh << (7 - 2 * l)) & 256u) | fl);
            const uint32_t s = __ldg(b + IQ3S_SG + 4 * ib + l);
            const float4 f1 = iq_s8x4(iq3_signed(g1, s)), f2 = iq_s8x4(iq3_signed(g2, s >> 4));
            a += f1.x * x[8 * l] + f1.y * x[8 * l + 1] + f1.z * x[8 * l + 2] + f1.w * x[8 * l + 3] + f2.x * x[8 * l + 4] +
                 f2.y * x[8 * l + 5] + f2.z * x[8 * l + 6] + f2.w * x[8 * l + 7];
        }
        return d * (float) (1 + 2 * sc) * a;
    }
}

}  // namespace q4e
