/* SPDX-License-Identifier: GPL-2.0 */
/*
 * BurstNet's fixed-point arithmetic, shared by the kernel module and the
 * userspace test (test_nn.c), so the test checks exactly the code the
 * kernel runs. Needs s32/s64/u32/u64, fls64() and burstnet_model.h.
 */
#ifndef BURSTNET_NN_H
#define BURSTNET_NN_H

/* log2(1 + x) in Q8 */
static inline s32 l1p_q8(u64 x)
{
	u64 v = x + 1;
	u32 l = fls64(v) - 1;
	u32 m = (l >= 8 ? (u32)(v >> (l - 8)) : (u32)(v << (8 - l))) & 0xff;

	return (s32)(l * 256 + bn_log2_tbl[m]);
}

static inline u64 exp2_q8(s64 y)
{
	return ((1ULL << (y >> 8)) * bn_exp2_tbl[y & 255]) >> 16;
}

/* BN_HIDDEN (1 or 2) hidden ReLU layers, then one output. */
static inline s64 forward(const s32 *x)
{
	s32 h1[BN_H1];
	s64 acc;
	int i, j;

	for (i = 0; i < BN_H1; i++) {
		acc = bn_b1[i];
		for (j = 0; j < BN_NF; j++)
			acc += (s64)x[j] * bn_w1[i * BN_NF + j];
		acc >>= BN_QW;
		h1[i] = acc > 0 ? (s32)acc : 0;
	}
#if BN_HIDDEN == 1
	acc = bn_b2[0];
	for (j = 0; j < BN_H1; j++)
		acc += (s64)h1[j] * bn_w2[j];
	return acc >> BN_QW;
#else
	s32 h2[BN_H2];

	for (i = 0; i < BN_H2; i++) {
		acc = bn_b2[i];
		for (j = 0; j < BN_H1; j++)
			acc += (s64)h1[j] * bn_w2[i * BN_H1 + j];
		acc >>= BN_QW;
		h2[i] = acc > 0 ? (s32)acc : 0;
	}
	acc = bn_b3[0];
	for (j = 0; j < BN_H2; j++)
		acc += (s64)h2[j] * bn_w3[j];
	return acc >> BN_QW;
#endif
}

#endif
