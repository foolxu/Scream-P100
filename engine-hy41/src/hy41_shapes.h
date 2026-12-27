// hy41_shapes.h (24 Dec 2026): Hy4.1 flash's sizes (checked against the weights at load) and the experts' layout
#pragma once
#include <cstddef>
#include <cstdint>
constexpr int N = 3072, HC = 4, DR = N * HC, NL = 42, NC = 2;                    // width, residual streams, layers, cards
constexpr int NV = 120832, NVC = NV / NC;
constexpr int NE = 512, TK = 16, LAT = 1536, FE = 1536, FEC = FE / NC;           // experts, picks a token, their input width and hidden units
constexpr int FFD = 13824, FFDC = FFD / NC;                                      // layer 0's dense FFN
constexpr int QLR = 1024, KVL = 512, ROT = 64, NOPE = 192, HD = 256, KROW = KVL + ROT;
constexpr int SWA = 512, RING = 2048;                                            // window layers: positions seen, rows kept
constexpr int IXH = 16, IXD = 128, KPOOL = 4, TOPPOOL = 2048 / KPOOL - 1, MAXSEL = TOPPOOL * KPOOL + KPOOL;   // the indexer
constexpr int IVR = 16;                                                         // its value | gate rows live in a ring: a window and the three before it
constexpr int NPLE = 4, EDIM = 96, ECOL = 16, EW = EDIM * ECOL;                  // Engram
constexpr float EPS = 1e-5f, HC_EPS = 1e-6f, HC_MAG = 2.f, ENGRAM_EPS = 1.1920929e-07f, WSCALE = 3.998f, CLAMP = 10.f;
constexpr int TW = 8;                                                            // the longest window of the writing path
inline constexpr bool sparse_layer(int il) { return il == 0 || il % 4 == 1; }
inline constexpr int layer_heads(int il) { return sparse_layer(il) ? 32 : 64; }
inline constexpr int ple_index(int il) { return il == 1 ? 0 : il == 11 ? 1 : il == 21 ? 2 : il == 31 ? 3 : -1; }

// One card's half of an expert, the same bytes in RAM (for that card's processor) and in VRAM. Weights are int4, w = (q - 8) * s with one
// bfloat16 s a 128 columns. Rows go in strips of 16, columns in groups of 128: a strip's group is 16 blocks of 64 bytes, a block 16 words
// (one a row) of 8 columns, column c + k in bits 4k..4k+3 as in the file. The scales follow at the end: [strip][group][16 rows].
//   gate [768][1536] | up [768][1536] | down [1536][768] | their scales
constexpr size_t GU_W = (size_t) FEC * LAT / 2, DN_W = (size_t) LAT * FEC / 2, GU_S = (size_t) FEC * (LAT / 128) * 2, DN_S = (size_t) LAT * (FEC / 128) * 2;
constexpr size_t OFF_G = 0, OFF_U = GU_W, OFF_D = 2 * GU_W, OFF_GS = OFF_D + DN_W, OFF_US = OFF_GS + GU_S, OFF_DS = OFF_US + GU_S;
constexpr size_t HALF_EXP = OFF_DS + DN_S;   // 1,824,768 bytes
