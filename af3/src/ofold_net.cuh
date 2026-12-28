// OFold's network (colabfold-jax network/ofold.py, function by function): the input embedder, the trunk (template
// embedder, the row-gated MSA stack, 32 OFormer blocks), the coordinate denoiser with its noise-gated token refiner,
// the confidence head and the distogram.
#pragma once
#include "ofold_moe.cuh"

namespace ofo {

constexpr int WQ = 32, WK = 128, NTOK = 72, GAP = 69;
constexpr float SIGMA_DATA = 16.f;

// ---------------------------------------------------------------- the fold's tensors on the device
struct Ctx {
  int T = 0, A = 0, NW = 0, AP = 0, S = 0, NT = 0, FA = 0, FT = 0;   // tokens, atoms, windows, padded atoms (NW*32), msa rows, templates, widths
  // per atom, padded to AP (a pad atom: masks 0, token 0)
  float *atomMask, *refMask, *refPos, *charge, *atomFeat;
  int *atomTok, *atomTokNeg, *space, *atomSlot;   // atomTok: a pad atom reads token 0; atomTokNeg: -1
  // per token
  float *tokMask, *tokFeat, *bonds, *polyMask;
  int *repAtom;
  std::vector<int> hTokAtom0, hTokAtoms;   // CSR token -> atoms (host), and on device:
  int *tokStart, *tokList;
  // routing: token modality group (masked -> 0), pair group, window groups (query modality, atom-pair group)
  int *tokGroup, *pairGroup, *atomGroup, *atomPairGroup;
  float *pairMask, *atomQValid, *atomPairValid, *keyValid;   // keyValid [NW*128]: atom_mask at the key slot
  int *kIdx;                                                  // [NW*128] key atom (or -1)
  int *queryTok;                                              // [T] the query's token ids
  int *buckets;                                               // [4][T*T]: residue, token, entity, chain
  std::vector<int> hMsaTok, hMsaDel;                          // [S*T]
  // template
  float *tDist = nullptr, *tPb = nullptr, *tUv = nullptr, *tFr = nullptr; int* tRt = nullptr; float* sameChainMask = nullptr;
  // local geometry [NW*32*128]: the windowed reference vector (3) and its mask
  float *dvec, *dmask;
  bool anyPolymer = false;
};

// ---------------------------------------------------------------- the shared pieces
template <class TX>
inline void lin(const TX* x, const Wp& w, float* y, size_t rows, int in, int out, const float* b = nullptr, float beta = 0.f) {
  gemm(x, w, y, rows, in, out, b, beta);
}
// AdaptiveLayerNorm: sigmoid(scale + scale_bias) * LN(x) + shift, (scale, shift) = proj(LN_w(c)); c rows repeat with period cRows
__global__ void adaFinishK(float* y, const float* xn, const float* ss, const float* sb, size_t rows, int C, size_t cRows) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * (size_t)C) return;
  size_t r = t / C; int c = (int)(t % C);
  const float* s = ss + (r % cRows) * 2 * C;
  y[t] = sigm(s[c] + sb[c]) * xn[t] + s[C + c];
}
inline void adaLN(const L& p, const float* x, size_t rows, int C, const float* c, size_t cRows, int Cc, float* y) {
  float* cn = tmpf(cRows * Cc); float* ss = tmpf(cRows * 2 * C); float* xn = tmpf(rows * C);
  ln(c, cn, cRows, Cc, p("conditioning_norm/weight"));
  lin(cn, p("conditioning_projection/weight"), ss, cRows, Cc, 2 * C);
  ln(x, xn, rows, C);
  adaFinishK<<<blocks(rows * C), 256, 0, STREAM>>>(y, xn, ss, p("conditioning_scale_bias"), rows, C, cRows);
  fr(cn); fr(ss); fr(xn);
}
// y[r] (+)= x[r] * sigmoid(g[r % gRows])
template <class TY>
__global__ void mulSigPeriodK(TY* y, const float* x, const float* g, size_t rows, int C, size_t gRows, int acc) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * (size_t)C) return;
  float v = x[t] * sigm(g[(t / C % gRows) * C + t % C]);
  y[t] = stf<TY>(acc ? ldf(y[t]) + v : v);
}
// z += x W^T: in the GEMM itself on a float32 z, through a float32 product and one add on a bf16 one
template <class PT, class TX>
inline void linInto(const TX* x, const Wp& w, PT* z, size_t rows, int in, int out) {
  if constexpr (std::is_same_v<PT, float>) gemm(x, w, z, rows, in, out, nullptr, 1.f);
  else {
    const size_t page = std::max<size_t>(1, std::min<size_t>(rows, ((size_t)64 << 20) / out));
    float* y = tmpf(std::min(rows, page) * out);
    for (size_t r0 = 0; r0 < rows; r0 += page) {
      const size_t n = std::min(page, rows - r0);
      gemm(x + r0 * in, w, y, n, in, out);
      add(z + r0 * out, y, n * out);
    }
    fr(y);
  }
}
// x where valid (rows) else 0
template <class TY, class TX>
__global__ void maskRowsK(TY* y, const TX* x, const float* valid, size_t rows, int C, size_t vRows) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * (size_t)C) return;
  y[t] = stf<TY>(valid[(t / C) % vRows] != 0.f ? ldf(x[t]) : 0.f);
}
template <class TY, class TX>
inline void maskRows(TY* y, const TX* x, const float* valid, size_t rows, int C, size_t vRows = 0) {
  if (rows) maskRowsK<<<blocks(rows * C), 256, 0, STREAM>>>(y, x, valid, rows, C, vRows ? vRows : rows);
}
// SwiGluFeedForward (dense): x += output(silu(gate x) * value x)
// (rows a page at a time, its hidden ~0.5 GB: the confidence head's pair transition is 2048 wide, 10 GB at 1,100 tokens
// whole; rows are independent, so the pages are the same arithmetic)
inline void swigluDense(const L& p, const float* x, float* out, size_t rows, int C, float beta) {
  const int Hd = p.dim("gate_projection/weight", 0);
  const size_t page = std::max<size_t>(1024, std::min<size_t>(rows, ((size_t)128 << 20) / Hd));
  float* g = tmpf(std::min(rows, page) * Hd); float* v = tmpf(std::min(rows, page) * Hd);
  for (size_t r0 = 0; r0 < rows; r0 += page) {
    const size_t n = std::min(page, rows - r0);
    lin(x + r0 * C, p("gate_projection/weight"), g, n, C, Hd);
    lin(x + r0 * C, p("value_projection/weight"), v, n, C, Hd);
    gate(g, g, v, n * Hd, 1);
    lin(g, p("output_projection/weight"), out + r0 * C, n, Hd, C, nullptr, beta);
  }
  fr(g); fr(v);
}
// MoETransition (unconditioned), residual: x += MoE(LN(x * valid)); groups / valid repeat with period gRows.
// A stack built without experts (the confidence head's) is a plain Transition: x += SwiGLU(LN(x)), no mask.
// (rows a page at a time, each ~0.5 GB of float32 - positions are routed and transformed independently - so a pair
// transition holds no whole-pair float32 copy; on a float32 x the dense form accumulates in its GEMM as before)
template <class TX>
inline void moeTransition(const L& p, TX* x, size_t rows, int C, const int* groups, const float* valid) {
  const size_t page = std::max<size_t>(65536, std::min<size_t>(rows, ((size_t)128 << 20) / C));
  float* h = tmpf(std::min(rows, page) * C);
  const bool dense = !p.has("feed_forward/router/weight");
  float* o = dense && std::is_same_v<TX, float> ? nullptr : tmpf(std::min(rows, page) * C);
  for (size_t r0 = 0; r0 < rows; r0 += page) {
    const size_t n = std::min(page, rows - r0);
    TX* xp = x + r0 * C;
    if (dense) {
      ln(xp, h, n, C, p("input_norm/weight"), p.opt("input_norm/bias"));
      if constexpr (std::is_same_v<TX, float>) swigluDense(p.sub("feed_forward"), h, xp, n, C, 1.f);
      else { swigluDense(p.sub("feed_forward"), h, o, n, C, 0.f); add(xp, o, n * C); }
      continue;
    }
    maskRows(h, xp, valid + r0, n, C);
    ln(h, h, n, C, p("input_norm/weight"), p.opt("input_norm/bias"));
    moeSwiglu(p.sub("feed_forward"), h, o, n, C, groups + r0, valid + r0);   // (a routed transition always has its mask)
    add(xp, o, n * C);
  }
  fr(h); fr(o);
}
// MoETransition (conditioned), residual: x += MoE(adaLN(x*v, c*v)) * sigmoid(gate(c*v)); c repeats with period cRows
inline void moeCondTransition(const L& p, float* x, size_t rows, int C, const float* c, size_t cRows, int Cc,
                              const int* groups, const float* valid) {
  float* xm = tmpf(rows * C); float* cm = tmpf(cRows * Cc); float* h = tmpf(rows * C); float* g = tmpf(cRows * C);
  maskRows(xm, x, valid, rows, C);
  maskRows(cm, c, valid, cRows, Cc);
  adaLN(p.sub("conditioned_norm"), xm, rows, C, cm, cRows, Cc, h);
  // (adaLN's output on a masked row is not zero: the MoE masks it, as the reference's does)
  maskRows(h, h, valid, rows, C);
  moeSwiglu(p.sub("feed_forward"), h, xm, rows, C, groups, valid);
  lin(cm, p("conditioning_gate_projection/weight"), g, cRows, Cc, C, p("conditioning_gate_projection/bias"));
  mulSigPeriodK<<<blocks(rows * C), 256, 0, STREAM>>>(x, xm, g, rows, C, cRows, 1);
  fr(xm); fr(cm); fr(h); fr(g);
}
// multihead_attention's projections around attention(): upd[B*Lq, Cout] = out(o * sigmoid(gate(qin)))
template <class TX>
inline void mha(const L& a, const TX* qin, const TX* kvin, int B, int Lq, int Lk, int Cq, int Ckv, int H,
                AttnP ap, float* upd) {
  const int inner = a.dim("query_projection/weight", 0), D = inner / H, Cout = a.dim("output_projection/weight", 0);
  float* q = tmpf((size_t)B * Lq * inner); float* g = tmpf((size_t)B * Lq * inner);
  float* k = tmpf((size_t)B * Lk * inner); float* v = tmpf((size_t)B * Lk * inner); float* o = tmpf((size_t)B * Lq * inner);
  lin(qin, a("query_projection/weight"), q, (size_t)B * Lq, Cq, inner, a.opt("query_projection/bias"));
  lin(kvin, a("key_projection/weight"), k, (size_t)B * Lk, Ckv, inner);
  lin(kvin, a("value_projection/weight"), v, (size_t)B * Lk, Ckv, inner);
  lin(qin, a("gate_projection/weight"), g, (size_t)B * Lq, Cq, inner);
  ap.q = q; ap.k = k; ap.v = v; ap.o = o; ap.B = B; ap.Lq = Lq; ap.Lk = Lk; ap.H = H; ap.D = D;
  ap.ldq = ap.ldk = ap.ldv = ap.ldo = inner;
  attention(ap);
  mulSig(o, g, (size_t)B * Lq * inner);
  lin(o, a("output_projection/weight"), upd, (size_t)B * Lq, inner, Cout);
  fr(q); fr(g); fr(k); fr(v); fr(o);
}
inline AttnP noBias() { AttnP p{}; p.bP = 1; p.mP = 1; return p; }

// ---------------------------------------------------------------- the pair update (TrianglePairUpdateBlock)
template <class PT>
inline void triMult(const L& p, PT* z, int T, int C, const float* mask2, bool outgoing) {
  using XT = typename XOf<PT>::T;
  const size_t P = (size_t)T * T;
  const int Hm = p.dim("left_projection/weight", 0);
  XT* x = tmp<XT>(P * C); float* a = tmpf(P * Hm); float* ag = tmpf(P * Hm); float* b = tmpf(P * Hm);
  ln(z, x, P, C, p("input_norm/weight"), p("input_norm/bias"));
  lin(x, p("left_projection/weight"), a, P, C, Hm); lin(x, p("left_gate_projection/weight"), ag, P, C, Hm);
  gateK<<<blocks(P * Hm), 256, 0, STREAM>>>(a, ag, a, P * Hm, 0, mask2, Hm);
  lin(x, p("right_projection/weight"), b, P, C, Hm); lin(x, p("right_gate_projection/weight"), ag, P, C, Hm);
  gateK<<<blocks(P * Hm), 256, 0, STREAM>>>(b, ag, b, P * Hm, 0, mask2, Hm);
  float* lh = tmpf(P * Hm); float* rh = tmpf(P * Hm);
  // outgoing u[i,j] = sum_k a[i,k] b[j,k]; incoming u[i,j] = sum_k a[k,i] b[k,j]: [h][i][k] either way
  if (outgoing) { perm(lh, a, Hm, T, T, 1, (long long)T * Hm, Hm); perm(rh, b, Hm, T, T, 1, (long long)T * Hm, Hm); }
  else { perm(lh, a, Hm, T, T, 1, Hm, (long long)T * Hm); perm(rh, b, Hm, T, T, 1, Hm, (long long)T * Hm); }
  fr(a); fr(b);                                                            // (each freed as it is done with: the pair-
  bgemm(lh, rh, ag, T, T, T, Hm, P, P, P, true);                          //  sized buffers bound the longest input)
  fr(lh); fr(rh);
  a = tmpf(P * Hm);
  perm(a, ag, T, T, Hm, T, 1, (long long)T * T);                          // u[i][j][h]
  fr(ag);
  ln(a, a, P, Hm, p("output_norm/weight"), p("output_norm/bias"));
  // the output projection and the gate a page of rows at a time (two float32 pairs whole)
  const size_t page = std::max<size_t>(1, std::min<size_t>(P, ((size_t)64 << 20) / C));
  float* o = tmpf(std::min(P, page) * C); float* g = tmpf(std::min(P, page) * C);
  for (size_t r0 = 0; r0 < P; r0 += page) {
    const size_t n = std::min(page, P - r0);
    lin(a + r0 * Hm, p("output_projection/weight"), o, n, Hm, C);
    lin(x + r0 * C, p("gate_projection/weight"), g, n, C, C);
    mulSigPeriodK<<<blocks(n * C), 256, 0, STREAM>>>(z + r0 * C, o, g, n, C, n, 1);
  }
  fr(a); fr(x); fr(g); fr(o);
}
// z[b, a] += u[a - a0, b] for the rows a0 .. a0 + n of u
template <class PT>
__global__ void addTransposedK(PT* z, const float* u, int a0, int n, int T, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * T * C) return;
  int c = (int)(t % C); size_t q = t / C; int b = (int)(q % T), a = a0 + (int)(q / T);
  PT* zp = z + ((size_t)b * T + a) * C + c;
  *zp = stf<PT>(ldf(*zp) + u[t]);
}
// TriangleAttention around the starting node: rows i, queries j over keys k, bias b[h,j,k], keys masked by mask[i,k];
// its update onto zOut (transposed: zOut[j, i] - the ending node's, run on the transposed pair)
template <class PT>
inline void triAttnStart(const L& p, const PT* z, int T, int C, const float* mask2, int H, PT* zOut, bool transposed) {
  using XT = typename XOf<PT>::T;
  const size_t P = (size_t)T * T;
  XT* x = tmp<XT>(P * C); float* bias = tmpf(P * H);
  ln(z, x, P, C, p("pair_norm/weight"), p("pair_norm/bias"));
  lin(x, p("bias_projection/weight"), bias, P, C, H);
  // rows i a block at a time (the projections' q, k, v, gate and output ~0.25 GB each): rows are independent, and each
  // block's update goes onto zOut as it is made (x, every block's input, is already taken)
  const int rowsAt = (int)std::max<size_t>(1, std::min<size_t>(T, ((size_t)64 << 20) / ((size_t)T * C)));
  float* upd = tmpf((size_t)rowsAt * T * C);
  for (int b0 = 0; b0 < T; b0 += rowsAt) {
    const int nb = std::min(rowsAt, T - b0);
    AttnP ap = noBias();
    ap.bias = bias; ap.bP = 1; ap.bB = 0; ap.bH = 1; ap.bQ = (long long)T * H; ap.bK = H;
    ap.mask = mask2 ? mask2 + (size_t)b0 * T : nullptr; ap.mP = nb; ap.mB = T; ap.mQ = 0; ap.mK = 1;
    const XT* xb = x + (size_t)b0 * T * C;
    mha(p.sub("attention/projection"), xb, xb, nb, T, T, C, C, H, ap, upd);
    const size_t n = (size_t)nb * T * C;
    if (transposed) addTransposedK<<<blocks(n), 256, 0, STREAM>>>(zOut, upd, b0, nb, T, C);
    else add(zOut + (size_t)b0 * T * C, upd, n);
  }
  fr(x); fr(bias); fr(upd);
}
template <class PT>
inline void pairUpdate(const L& p, PT* z, int T, int C, const float* mask2, const float* mask2T, const int* groups,
                       const float* valid) {
  const size_t P = (size_t)T * T;
  triMult(p.sub("triangle_multiplication_outgoing"), z, T, C, mask2, true);
  triMult(p.sub("triangle_multiplication_incoming"), z, T, C, mask2, false);
  const L sa = p.sub("triangle_attention_starting_node"), ea = p.sub("triangle_attention_ending_node");
  const int H = sa.dim("bias_projection/weight", 0);
  triAttnStart(sa, z, T, C, mask2, H, z, false);
  PT* zt = tmp<PT>(P * C);
  perm(zt, z, T, T, C, C, (long long)T * C, 1);
  triAttnStart(ea, zt, T, C, mask2T, H, z, true);
  fr(zt);
  moeTransition(p.sub("transition"), z, P, C, groups, valid);
}
// one OFormer block: the pair update, pair-biased single attention, the single transition
template <class PT>
inline void pairformerBlock(const L& p, float* s, PT* z, int T, int Cs, int Cz, const Ctx& c, const float* mask2T) {
  using XT = typename XOf<PT>::T;
  pairUpdate(p.sub("pair_update"), z, T, Cz, c.pairMask, mask2T, c.pairGroup, c.pairMask);
  const L pa = p.sub("pair_attention");
  const int H = pa.dim("bias_projection/weight", 0);
  const size_t P = (size_t)T * T;
  float* h = tmpf((size_t)T * Cs); XT* zn = tmp<XT>(P * Cz); float* bias = tmpf(P * H); float* upd = tmpf((size_t)T * Cs);
  ln(s, h, T, Cs, pa("hidden_norm/weight"), pa("hidden_norm/bias"));
  ln(z, zn, P, Cz, pa("pair_norm/weight"), pa("pair_norm/bias"));
  lin(zn, pa("bias_projection/weight"), bias, P, Cz, H);
  AttnP ap = noBias();
  ap.bias = bias; ap.bH = 1; ap.bQ = (long long)T * H; ap.bK = H;
  ap.mask = c.pairMask; ap.mQ = T; ap.mK = 1;
  mha(pa.sub("attention/projection"), h, h, 1, T, T, Cs, Cs, H, ap, upd);
  add(s, upd, (size_t)T * Cs);
  fr(h); fr(zn); fr(bias); fr(upd);
  moeTransition(p.sub("single_transition"), s, T, Cs, c.tokGroup, c.tokMask);
}
template <class PT>
inline void pairformerStack(const std::string& prefix, float* s, PT* z, int T, const Ctx& c, const float* mask2T) {
  const int nb = dimP(prefix + "blocks/pair_attention/hidden_norm/weight", 0);
  const int Cs = dimP(prefix + "blocks/pair_attention/hidden_norm/weight", 1);
  const int Cz = dimP(prefix + "blocks/pair_attention/pair_norm/weight", 1);
  for (int b = 0; b < nb; ++b) pairformerBlock(L{prefix + "blocks/", b}, s, z, T, Cs, Cz, c, mask2T);
}

// ---------------------------------------------------------------- relative position, z_init
// relative_embedding: the 139-wide projection's columns as tables; buckets [4][T*T] (residue, token, entity, chain)
__global__ void relEmbK(float* z, const float* w, const int* bk, size_t P, int C, int accumulate) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= P * (size_t)C) return;
  size_t q = t / C; int c = (int)(t % C);
  const float* wr = w + (size_t)c * 139;
  float v = wr[bk[q]] + wr[66 + bk[P + q]] + wr[133 + bk[3 * P + q]] + (bk[2 * P + q] ? wr[132] : 0.f);
  z[t] = accumulate ? z[t] + v : v;
}
// z_init = (left s)[i] + (right s)[j] + rel + bonds * w_bond, masked by the pair mask
__global__ void zInitK(float* z, const float* left, const float* right, const float* wb, const float* bonds,
                       const float* mask2, int T, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)T * T * C) return;
  size_t q = t / C; int c = (int)(t % C); int i = (int)(q / T), j = (int)(q % T);
  float v = left[(size_t)i * C + c] + right[(size_t)j * C + c] + z[t] + bonds[q] * wb[c];
  z[t] = v * mask2[q];
}

// ---------------------------------------------------------------- the atom side
// LocalAtomWindowing + AtomPairEncoder's linear terms: s[w,i,j] = dv(d)*m + inv(d)*m + dm(m) + left[q] + right[k] (+ pair)
__global__ void atomPairInitK(float* s, const float* dvec, const float* dmask, const float* left, const float* right,
                              const int* kIdx, const float* Wdv, const float* Winv, const float* Wdm, int NW, int C,
                              const float* zl, const int* atomTok, int T) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)NW * WQ * WK * C) return;
  size_t q = t / C; int c = (int)(t % C);
  int j = (int)(q % WK); size_t wi = q / WK; int w = (int)(wi / WQ), i = (int)(wi % WQ);
  int qa = w * WQ + i, ka = kIdx[w * WK + j];
  const float* d = dvec + q * 3; float m = dmask[q];
  float inv = 1.f / (1.f + (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]));
  float v = (Wdv[c * 3] * d[0] + Wdv[c * 3 + 1] * d[1] + Wdv[c * 3 + 2] * d[2]) * m + Winv[c] * inv * m + Wdm[c] * m;
  v += left[(size_t)qa * C + c];               // (a pad query slot's state is zero: relu 0 -> 0)
  if (ka >= 0) v += right[(size_t)ka * C + c];
  if (zl) {                                    // (pad slots read token 0, as _local_indices)
    int ti = atomTok[qa], tj = ka >= 0 ? atomTok[ka] : 0;
    v += zl[((size_t)ti * T + tj) * C + c];
  }
  s[t] = v;
}
// per_block_pair_bias: out[b][q][h] = LN_wb(s[q]) . W_b[h]  (no LN bias); allocated here
inline float* perBlockBias(const std::string& p, const float* s, size_t Q, int C, int& nb, int& H) {
  nb = dimP(p + "pair_norms/weight", 0); H = dimP(p + "bias_projections/weight", 1);
  float* out = tmpf((size_t)nb * Q * H); float* sn = tmpf(Q * C);
  for (int b = 0; b < nb; ++b) {
    ln(s, sn, Q, C, P_(p + "pair_norms/weight") + (size_t)b * C);
    gemm(sn, P_(p + "bias_projections/weight") + (size_t)b * H * C, out + (size_t)b * Q * H, Q, C, H);
  }
  fr(sn);
  return out;
}
// atom_pair_encoder over the windows: returns s [NW*32*128, C]; zl (denoiser) the trunk-conditioned pair [T,T,C]
inline float* atomPairEncoder(const L& p, const Ctx& c, const float* atomState, int Ca, const float* zl) {
  const int C = p.dim("left_atom_projection/weight", 0);
  const size_t Q = (size_t)c.NW * WQ * WK;
  float* r = tmpf((size_t)c.AP * Ca); float* left = tmpf((size_t)c.AP * C); float* right = tmpf((size_t)c.AP * C);
  relu(r, atomState, (size_t)c.AP * Ca);
  lin(r, p("left_atom_projection/weight"), left, c.AP, Ca, C);
  lin(r, p("right_atom_projection/weight"), right, c.AP, Ca, C);
  float* s = tmpf(Q * C);
  atomPairInitK<<<blocks(Q * C), 256, 0, STREAM>>>(s, c.dvec, c.dmask, left, right, c.kIdx, p("distance_vector_projection/weight"),
                                                   p("inverse_distance_projection/weight"), p("distance_mask_projection/weight"),
                                                   c.NW, C, zl, c.atomTok, c.T);
  float* x = tmpf(Q * C); float* o = tmpf(Q * C);
  relu(x, s, Q * C);
  moeRelu(p.sub("feed_forward/feed_forward"), x, o, Q, C, c.atomPairGroup, c.atomPairValid);
  add(s, o, Q * C);
  fr(r); fr(left); fr(right); fr(x); fr(o);
  return s;
}
// AtomConditioner: c = pos(ref_pos) + charge(asinh q) + feats(f), every input zeroed off ref_mask (and, at the input
// embedding, off atom_mask), the sum times ref_mask; `out` holds the feature projection of the unmasked features
__global__ void atomCondK(float* out, const float* pos, const float* charge, const float* refMask, const float* atomMask,
                          int zeroOffAtom, const float* Wp, const float* Wq, size_t A, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= A * (size_t)C) return;
  size_t a = t / C; int c = (int)(t % C);
  if (refMask[a] == 0.f) { out[t] = 0.f; return; }
  const float am = zeroOffAtom ? atomMask[a] : 1.f;
  float v = out[t] * am;
  v += (Wp[c * 3] * pos[a * 3] + Wp[c * 3 + 1] * pos[a * 3 + 1] + Wp[c * 3 + 2] * pos[a * 3 + 2]) * am;
  v += Wq[c] * asinhf(charge[a] * am);
  out[t] = v;
}
inline float* atomConditioner(const L& p, const Ctx& c, bool zeroOffAtom) {
  const int C = p.dim("atom_feature_projection/weight", 0);
  float* out = tmpf((size_t)c.AP * C);
  lin(c.atomFeat, p("atom_feature_projection/weight"), out, c.AP, c.FA, C);
  atomCondK<<<blocks((size_t)c.AP * C), 256, 0, STREAM>>>(out, c.refPos, c.charge, c.refMask, c.atomMask,
                                                          zeroOffAtom ? 1 : 0, p("reference_position_projection/weight"),
                                                          p("reference_charge_projection/weight"), c.AP, C);
  return out;
}
// LocalAtomAttention over NS samples in the window layout (rows s*AP + a): h updated in place; cond (period AP rows);
// bias [nb][NW*32*128*H] shared by the samples
inline void localAtomAttention(const L& tr, const Ctx& c, float* h, const float* cond, int C, int NS, const float* bias,
                               int H, const int* groupsNS, const float* validNS, const int* kGatherNS) {
  const int nb = dimP(tr.p + "blocks/output_gate_projection/bias", 0);
  const size_t R = (size_t)NS * c.AP;
  float* nq = tmpf(R * C); float* kb = tmpf(R * C); float* kw = tmpf((size_t)NS * c.NW * WK * C);
  float* upd = tmpf(R * C); float* g = tmpf((size_t)c.AP * C);
  for (int b = 0; b < nb; ++b) {
    const L lp{tr.p + "blocks/", b};
    adaLN(lp.sub("conditioned_norm"), h, R, C, cond, c.AP, C, nq);
    adaLN(lp.sub("key_value_norm"), nq, R, C, cond, c.AP, C, kb);
    gatherRows(kw, kb, kGatherNS, (size_t)NS * c.NW * WK, C);
    AttnP ap = noBias();
    ap.bias = bias + (size_t)b * c.NW * WQ * WK * H; ap.bP = c.NW; ap.bB = (long long)WQ * WK * H; ap.bH = 1;
    ap.bQ = (long long)WK * H; ap.bK = H;
    ap.mask = c.keyValid; ap.mP = c.NW; ap.mB = WK; ap.mQ = 0; ap.mK = 1;
    mha(lp.sub("attention/projection"), nq, kw, NS * c.NW, WQ, WK, C, C, H, ap, upd);
    lin(cond, lp("output_gate_projection/weight"), g, c.AP, C, C, lp("output_gate_projection/bias"));
    mulSigPeriodK<<<blocks(R * C), 256, 0, STREAM>>>(h, upd, g, R, C, c.AP, 1);
    moeCondTransition(lp.sub("transition"), h, R, C, cond, c.AP, C, groupsNS, validNS);
  }
  fr(nq); fr(kb); fr(kw); fr(upd); fr(g);
}
// atom_to_token_mean of relu(x): out[s*T + t] = mean over the token's atoms (atom_mask-weighted) - CSR, deterministic
__global__ void tokenMeanK(float* out, const float* x, const int* start, const int* list, const float* atomMask, int T,
                           int AP, int C, int NS, int ldo) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)NS * T * C) return;
  int c = (int)(t % C); size_t st = t / C; int tok = (int)(st % T), s = (int)(st / T);
  float acc = 0.f, wsum = 0.f;
  for (int k = start[tok]; k < start[tok + 1]; ++k) {
    int a = list[k]; float w = atomMask[a];
    acc += fmaxf(x[((size_t)s * AP + a) * C + c], 0.f) * w; wsum += w;
  }
  out[st * ldo + c] = acc / (wsum > 0.f ? wsum : 1.f);
}

// ---------------------------------------------------------------- input embeddings and the trunk
// the pair (z, and z_init it recycles from) bf16 on the default path, float32 on --f32 (z16 says which)
struct Trunk {
  float *emb, *sInit, *s; void *zInit, *z; bool z16; int Cs, Cz, Ce;
  template <class PT> PT* Z() const { return (PT*)z; }
  template <class PT> PT* ZInit() const { return (PT*)zInit; }
};
template <class TD, class TS>
__global__ void cvtK(TD* d, const TS* s, size_t n) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) d[t] = stf<TD>(ldf(s[t]));
}
template <class TD, class TS> inline void cvt(TD* d, const TS* s, size_t n) { if (n) cvtK<<<blocks(n), 256, 0, STREAM>>>(d, s, n); }
// a pair to the host as float32, and back (the oracle's taps and its teacher forcing)
inline std::vector<float> downPair(const void* z, bool z16, size_t n) {
  if (!z16) return down((const float*)z, n);
  float* f = tmpf(n); cvt(f, (const bf16*)z, n);
  std::vector<float> h = down(f, n); fr(f); return h;
}
inline void upPair(void* z, bool z16, const float* host, size_t n) {
  if (!z16) { CK(cudaMemcpy(z, host, n * 4, cudaMemcpyHostToDevice)); return; }
  float* f = tmpf(n); CK(cudaMemcpyAsync(f, host, n * 4, cudaMemcpyHostToDevice, STREAM)); cvt((bf16*)z, f, n); fr(f);
  CK(cudaStreamSynchronize(STREAM));
}

inline float* inputEmbeddings(const Ctx& c) {
  const L p{"input_embeddings/"};
  float* ac = atomConditioner(p.sub("atom_conditioner"), c, true);
  const int Ca = p.dim("atom_conditioner/atom_feature_projection/weight", 0);
  float* ap = atomPairEncoder(p.sub("atom_pair_encoder"), c, ac, Ca, nullptr);
  const int Cp = p.dim("atom_pair_encoder/left_atom_projection/weight", 0);
  int nb, H;
  const size_t Q = (size_t)c.NW * WQ * WK;
  float* bias = perBlockBias("input_embeddings/atom_pair_bias_projection/", ap, Q, Cp, nb, H);
  fr(ap);
  float* h = tmpf((size_t)c.AP * Ca); copyD(h, ac, (size_t)c.AP * Ca);
  localAtomAttention(p.sub("atom_encoder/atom_transformer/transformer"), c, h, ac, Ca, 1, bias, H, c.atomGroup, c.atomQValid,
                     c.kIdx /* (one sample: a key slot's row is its atom) */);
  const int Ct = p.dim("atom_encoder/token_projection/weight", 0);
  float* hp = tmpf((size_t)c.AP * Ct);
  lin(h, p("atom_encoder/token_projection/weight"), hp, c.AP, Ca, Ct);
  const int Ce = Ct + c.FT;
  float* emb = tmpf((size_t)c.T * Ce);
  tokenMeanK<<<blocks((size_t)c.T * Ct), 256, 0, STREAM>>>(emb, hp, c.tokStart, c.tokList, c.atomMask, c.T, c.AP, Ct, 1, Ce);
  // cat([tok, token_features]) * token_mask
  CK(cudaMemcpy2DAsync(emb + Ct, Ce * 4, c.tokFeat, c.FT * 4, c.FT * 4, c.T, cudaMemcpyDeviceToDevice, STREAM));
  scaleRows(emb, emb, c.tokMask, c.T, Ce);
  fr(ac); fr(bias); fr(h); fr(hp);
  return emb;
}

inline void trunkInit(const Ctx& c, Trunk& t) {
  t.emb = inputEmbeddings(c);
  t.Ce = dimP("single_init_projection/weight", 1);
  t.Cs = dimP("single_init_projection/weight", 0);
  t.Cz = dimP("pair_left_projection/weight", 0);
  const size_t P = (size_t)c.T * c.T;
  t.z16 = !EXACT;
  t.sInit = odalloc((size_t)c.T * t.Cs);
  float* zi = t.z16 ? tmpf(P * t.Cz) : odalloc(P * t.Cz);
  lin(t.emb, P_("single_init_projection/weight"), t.sInit, c.T, t.Ce, t.Cs);
  float* l = tmpf((size_t)c.T * t.Cz); float* r = tmpf((size_t)c.T * t.Cz);
  lin(t.sInit, P_("pair_left_projection/weight"), l, c.T, t.Cs, t.Cz);
  lin(t.sInit, P_("pair_right_projection/weight"), r, c.T, t.Cs, t.Cz);
  relEmbK<<<blocks(P * t.Cz), 256, 0, STREAM>>>(zi, P_("relative_position_embedder/output_projection/weight"), c.buckets, P, t.Cz, 0);
  zInitK<<<blocks(P * t.Cz), 256, 0, STREAM>>>(zi, l, r, P_("token_bond_projection/weight"), c.bonds, c.pairMask, c.T, t.Cz);
  fr(l); fr(r);
  const size_t pb = t.z16 ? 2 : 4;
  if (t.z16) { t.zInit = odallocT<bf16>(P * t.Cz); cvt((bf16*)t.zInit, zi, P * t.Cz); fr(zi); }
  else t.zInit = zi;
  t.s = odalloc((size_t)c.T * t.Cs); t.z = t.z16 ? (void*)odallocT<bf16>(P * t.Cz) : (void*)odalloc(P * t.Cz);
  zero(t.s, (size_t)c.T * t.Cs * 4); zero(t.z, P * t.Cz * pb);
}

// ---------------------------------------------------------------- template embedder
__global__ void templInitK(float* tp, const float* proj, const float* wtp, const float* dist, const float* pb,
                           const float* uv, const float* fr_, const int* rt, const float* gmask, const float* pm, int T, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)T * T * C) return;
  size_t q = t / C; int c = (int)(t % C); int i = (int)(q / T), j = (int)(q % T);
  const float* w = wtp + (size_t)c * 188;
  float g = gmask[q], pbm = pb[q], frm = fr_[q], pmq = pm[q];
  float v = 0.f;
  const float dm = pbm * pmq, um = frm * pmq;
  for (int k = 0; k < 39; ++k) v += w[k] * dist[q * 39 + k] * dm;
  v += w[39] * pbm;
  for (int k = 0; k < 3; ++k) v += w[184 + k] * uv[q * 3 + k] * um;
  v += w[187] * frm;
  v *= g;      // (the geometry times same-chain & mask, before the projection: linear, so after is the same sum)
  tp[t] = proj[t] + v + w[40 + rt[i]] + w[112 + rt[j]];
}
template <class PT>
inline void templateEmbedder(const Ctx& c, PT* z, int Cz, const float* mask2T) {
  using XT = typename XOf<PT>::T;
  const L p{"template_embedder/"};
  const int Ct = p.dim("pair_projection/weight", 0);
  const size_t P = (size_t)c.T * c.T;
  XT* zn = tmp<XT>(P * Cz); float* proj = tmpf(P * Ct); float* tp = tmpf(P * Ct); float* upd = tmpf(P * Ct); float* hn = tmpf(P * Ct);
  ln(z, zn, P, Cz, p("pair_norm/weight"), p("pair_norm/bias"));
  lin(zn, p("pair_projection/weight"), proj, P, Cz, Ct);
  zero(upd, P * Ct * 4);
  const int nb = dimP("template_embedder/pair_update_stack/blocks/transition/input_norm/weight", 0);
  for (int i = 0; i < c.NT; ++i) {
    templInitK<<<blocks(P * Ct), 256, 0, STREAM>>>(tp, proj, p("template_projection/weight"), c.tDist + i * P * 39, c.tPb + i * P,
                                                   c.tUv + i * P * 3, c.tFr + i * P, c.tRt + (size_t)i * c.T, c.sameChainMask,
                                                   c.pairMask, c.T, Ct);
    for (int b = 0; b < nb; ++b)
      pairUpdate(L{"template_embedder/pair_update_stack/blocks/", b}, tp, c.T, Ct, c.pairMask, mask2T, c.pairGroup, c.pairMask);
    ln(tp, hn, P, Ct, p("hidden_norm/weight"), p("hidden_norm/bias"));
    add(upd, hn, P * Ct);
  }
  // relu(update / slots) -> output projection, onto z
  addK<<<blocks(P * Ct), 256, 0, STREAM>>>(upd, upd, P * Ct, 1.f / (float)c.NT - 1.f);   // upd /= slots
  relu(upd, upd, P * Ct);
  linInto(upd, p("output_projection/weight"), z, P, Ct, Cz);
  fr(zn); fr(proj); fr(tp); fr(upd); fr(hn);
}

}  // namespace ofo
