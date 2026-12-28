// OFold's trunk pass, coordinate denoiser (CoordinateDenoiser with its noise-gated token refiner), confidence head and
// distogram (colabfold-jax network/ofold.py).
#pragma once
#include "ofold_net2.cuh"

namespace ofo {

// one recycle: pair recycle, template, MSA stack, single recycle, Pairformer
template <class PT>
inline void trunkPassT(const Ctx& c, Trunk& t, const MsaPass& mp, const float* mask2T, std::map<std::string, std::vector<float>>* taps,
                       int cycle) {
  using XT = typename XOf<PT>::T;
  const size_t P = (size_t)c.T * c.T;
  PT* z = t.Z<PT>();
  XT* zn = tmp<XT>(P * t.Cz);
  ln(z, zn, P, t.Cz, P_("pair_recycle_norm/weight"), P_("pair_recycle_norm/bias"));
  copyT(z, t.ZInit<PT>(), P * t.Cz);
  linInto(zn, P_("pair_recycle_projection/weight"), z, P, t.Cz, t.Cz);
  fr(zn);
  if (c.NT) templateEmbedder(c, z, t.Cz, mask2T);
  msaTrunk(c, mp, z, t.emb, t.Ce, t.Cz, mask2T);
  if (taps) (*taps)["msa_pair_" + std::to_string(cycle)] = downPair(z, t.z16, P * t.Cz);
  float* sn = tmpf((size_t)c.T * t.Cs);
  ln(t.s, sn, c.T, t.Cs, P_("single_recycle_norm/weight"), P_("single_recycle_norm/bias"));
  copyD(t.s, t.sInit, (size_t)c.T * t.Cs);
  lin(sn, P_("single_recycle_projection/weight"), t.s, c.T, t.Cs, t.Cs, nullptr, 1.f);
  fr(sn);
  pairformerStack("pairformer_stack/", t.s, z, c.T, c, mask2T);
  if (taps) {
    (*taps)["single_" + std::to_string(cycle)] = down(t.s, (size_t)c.T * t.Cs);
    (*taps)["pair_" + std::to_string(cycle)] = downPair(z, t.z16, P * t.Cz);
  }
}
inline void trunkPass(const Ctx& c, Trunk& t, const MsaPass& mp, const float* mask2T, std::map<std::string, std::vector<float>>* taps,
                      int cycle) {
  if (t.z16) trunkPassT<bf16>(c, t, mp, mask2T, taps, cycle);
  else trunkPassT<float>(c, t, mp, mask2T, taps, cycle);
}

// ---------------------------------------------------------------- the denoiser's context (noise-independent)
struct DenoiseCtx {
  float *single, *atomCond, *encBias, *decBias, *tokBias;   // tokBias [24][T*T*16] (float32 on --f32,
  half* tokBiasH = nullptr;                                 //  f16 on the default path: 1.5x the pair's bytes in float32)
  void* pair; bool z16;                                     // (the conditioned pair: bf16 on the default path)
  int Cs, Cz, Ca, Ct, Hatom, Htok, nTok;
  int NS = 0; int *groupsNS = nullptr, *tokGroupsNS = nullptr, *kGatherNS = nullptr; float *validNS = nullptr, *tokValidNS = nullptr;
};
// NormalizedFeatureProjection's normalisation: LN over [prefix, tail] with the tail's moments from the stored sum and gram
__global__ void nfpK(const float* x, float* y, int Cin, int nf, const float* fsum, const float* gram, const float* origin,
                     float width, float eps) {
  const int r = blockIdx.x;
  const float* xr = x + (size_t)r * Cin; float* yr = y + (size_t)r * Cin;
  const int np = Cin - nf;
  __shared__ float red[256]; __shared__ float tail[512]; __shared__ float bc;
  float a = 0.f;
  for (int k = threadIdx.x; k < np; k += blockDim.x) a += xr[k];
  for (int k = threadIdx.x; k < nf; k += blockDim.x) a += xr[np + k] * fsum[k];
  red[threadIdx.x] = a; __syncthreads();
  for (int o = 128; o; o >>= 1) { if (threadIdx.x < o) red[threadIdx.x] += red[threadIdx.x + o]; __syncthreads(); }
  if (threadIdx.x == 0) bc = red[0] / width;
  __syncthreads();
  const float mean = bc;
  __syncthreads();
  for (int k = threadIdx.x; k < nf; k += blockDim.x) tail[k] = xr[np + k] - mean * origin[k];
  __syncthreads();
  float v = 0.f;
  for (int k = threadIdx.x; k < np; k += blockDim.x) { float d = xr[k] - mean; v += d * d; }
  red[threadIdx.x] = v; __syncthreads();
  for (int o = 128; o; o >>= 1) { if (threadIdx.x < o) red[threadIdx.x] += red[threadIdx.x + o]; __syncthreads(); }
  const float psq = red[0];
  __syncthreads();
  float tq = 0.f;
  for (int k = threadIdx.x; k < nf; k += blockDim.x) {
    float g = 0.f;
    for (int j = 0; j < nf; ++j) g += tail[j] * gram[(size_t)j * nf + k];
    tq += tail[k] * g;
  }
  red[threadIdx.x] = tq; __syncthreads();
  for (int o = 128; o; o >>= 1) { if (threadIdx.x < o) red[threadIdx.x] += red[threadIdx.x + o]; __syncthreads(); }
  const float var = (psq + fmaxf(red[0], 0.f)) / width;
  const float inv = rsqrtf(var + eps);
  for (int k = threadIdx.x; k < np; k += blockDim.x) yr[k] = (xr[k] - mean) * inv;
  for (int k = threadIdx.x; k < nf; k += blockDim.x) yr[np + k] = tail[k] * inv;
}
inline void concatCols(float* dst, const float* a, int ca, const float* b, int cb, size_t rows) {
  CK(cudaMemcpy2DAsync(dst, (ca + cb) * 4, a, ca * 4, ca * 4, rows, cudaMemcpyDeviceToDevice, STREAM));
  CK(cudaMemcpy2DAsync(dst + ca, (ca + cb) * 4, b, cb * 4, cb * 4, rows, cudaMemcpyDeviceToDevice, STREAM));
}
// dst[r] = [a[r], b[r]] in dst's type
template <class TD, class TA>
__global__ void concatColsK(TD* dst, const TA* a, int ca, const float* b, int cb, size_t rows) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int w = ca + cb;
  if (t >= rows * (size_t)w) return;
  size_t r = t / w; int k = (int)(t % w);
  dst[t] = stf<TD>(k < ca ? ldf(a[r * ca + k]) : b[r * cb + k - ca]);
}
// the token encoder's per-block pair biases from the conditioned pair (noise-independent)
template <class PT>
inline void tokenBiasesT(const Ctx& c, DenoiseCtx& d) {
  using XT = typename XOf<PT>::T;
  const L te{"coordinate_denoiser/token_refiner/token_encoder/"};
  const size_t P = (size_t)c.T * c.T;
  d.nTok = te.dim("pair_norms/weight", 0); d.Htok = te.dim("bias_projections/weight", 1);
  const bool narrow = !std::is_same_v<PT, float>;
  if (narrow && !d.tokBiasH) d.tokBiasH = odallocT<half>((size_t)d.nTok * P * d.Htok);
  if (!narrow && !d.tokBias) d.tokBias = odalloc((size_t)d.nTok * P * d.Htok);
  XT* zn = tmp<XT>(P * d.Cz);
  float* bf = narrow ? tmpf(P * d.Htok) : nullptr;
  for (int b = 0; b < d.nTok; ++b) {
    ln((const PT*)d.pair, zn, P, d.Cz, te("pair_norms/weight") + (size_t)b * d.Cz);
    gemm(zn, te("bias_projections/weight") + (size_t)b * d.Htok * d.Cz, narrow ? bf : d.tokBias + (size_t)b * P * d.Htok, P,
         d.Cz, d.Htok);
    if (narrow) cvt(d.tokBiasH + (size_t)b * P * d.Htok, bf, P * d.Htok);
  }
  fr(zn); fr(bf);
}
inline void tokenBiases(const Ctx& c, DenoiseCtx& d) { if (d.z16) tokenBiasesT<bf16>(c, d); else tokenBiasesT<float>(c, d); }
template <class PT>
inline DenoiseCtx denoiseContextT(const Ctx& c, const Trunk& t) {
  using XT = typename XOf<PT>::T;
  DenoiseCtx d{};
  d.z16 = t.z16;
  const L p{"coordinate_denoiser/"}, cd = p.sub("conditioner");
  const size_t P = (size_t)c.T * c.T;
  d.Cz = cd.dim("pair_projection/weight", 0);
  // the pair: LN_w([z, rel]) projected, then two MoE transitions
  {
    const int Cr = cd.dim("relative_position_embedder/output_projection/weight", 0);
    XT* cat = tmp<XT>(P * (t.Cz + Cr)); float* rel = tmpf(P * Cr);
    relEmbK<<<blocks(P * Cr), 256, 0, STREAM>>>(rel, cd("relative_position_embedder/output_projection/weight"), c.buckets, P, Cr, 0);
    if constexpr (std::is_same_v<PT, float>) concatCols(cat, t.Z<float>(), t.Cz, rel, Cr, P);
    else concatColsK<<<blocks(P * (t.Cz + Cr)), 256, 0, STREAM>>>(cat, t.Z<PT>(), t.Cz, rel, Cr, P);
    fr(rel);
    ln(cat, cat, P, t.Cz + Cr, cd("pair_input_norm/weight"));
    PT* dp = odallocT<PT>(P * d.Cz);
    d.pair = dp;
    if constexpr (std::is_same_v<PT, float>) lin(cat, cd("pair_projection/weight"), dp, P, t.Cz + Cr, d.Cz);
    else { zero(dp, P * d.Cz * sizeof(PT)); linInto(cat, cd("pair_projection/weight"), dp, P, t.Cz + Cr, d.Cz); }
    fr(cat);
    const int nt = dimP("coordinate_denoiser/conditioner/pair_transitions/input_norm/weight", 0);
    for (int i = 0; i < nt; ++i)
      moeTransition(L{"coordinate_denoiser/conditioner/pair_transitions/", i}, dp, P, d.Cz, c.pairGroup, c.pairMask);
  }
  // the single: NormalizedFeatureProjection([s, emb])
  {
    const L sp = cd.sub("single_projection");
    const int Cin = t.Cs + t.Ce, nf = sp.dim("feature_sum", 0);
    d.Cs = sp.dim("weight", 0);
    float* cat = tmpf((size_t)c.T * Cin);
    concatCols(cat, t.s, t.Cs, t.emb, t.Ce, c.T);
    const float width = down(sp("normalization_width"), 1)[0];
    nfpK<<<c.T, 256, 0, STREAM>>>(cat, cat, Cin, nf, sp("feature_sum"), sp("feature_gram"), sp("feature_origin"), width, 1e-5f);
    d.single = odalloc((size_t)c.T * d.Cs);
    lin(cat, sp("weight"), d.single, c.T, Cin, d.Cs);
    fr(cat);
  }
  // the atoms: the conditioner, plus the trunk's single at each atom's token
  const L tc = p.sub("trunk_conditioning");
  d.atomCond = atomConditioner(p.sub("atom_conditioner"), c, false);
  d.Ca = p.dim("atom_conditioner/atom_feature_projection/weight", 0);
  {
    float* sn = tmpf((size_t)c.T * t.Cs); float* sa = tmpf((size_t)c.T * d.Ca);
    ln(t.s, sn, c.T, t.Cs, tc("single_norm/weight"));
    lin(sn, tc("single_projection/weight"), sa, c.T, t.Cs, d.Ca);
    addGather(d.atomCond, sa, c.atomTokNeg, c.AP, d.Ca);   // (a pad atom: nothing)
    fr(sn); fr(sa);
  }
  // the windowed atom pair, with the trunk-conditioned pair at each slot's tokens
  {
    const int Cl = tc.dim("pair_projection/weight", 0);
    XT* zn = tmp<XT>(P * d.Cz); float* zl = tmpf(P * Cl);
    ln((const PT*)d.pair, zn, P, d.Cz, tc("pair_norm/weight"));
    lin(zn, tc("pair_projection/weight"), zl, P, d.Cz, Cl);
    fr(zn);
    float* ap = atomPairEncoder(p.sub("atom_pair_encoder"), c, d.atomCond, d.Ca, zl);
    fr(zl);
    const size_t Q = (size_t)c.NW * WQ * WK;
    int nb;
    float* e = perBlockBias("coordinate_denoiser/atom_encoder_pair_bias_projection/", ap, Q, Cl, nb, d.Hatom);
    float* dd = perBlockBias("coordinate_denoiser/atom_decoder_pair_bias_projection/", ap, Q, Cl, nb, d.Hatom);
    d.encBias = odalloc((size_t)nb * Q * d.Hatom); copyD(d.encBias, e, (size_t)nb * Q * d.Hatom);
    d.decBias = odalloc((size_t)nb * Q * d.Hatom); copyD(d.decBias, dd, (size_t)nb * Q * d.Hatom);
    fr(e); fr(dd); fr(ap);
  }
  tokenBiases(c, d);
  d.Ct = p.dim("atom_encoder/token_projection/weight", 0);
  return d;
}
inline DenoiseCtx denoiseContext(const Ctx& c, const Trunk& t) {
  return t.z16 ? denoiseContextT<bf16>(c, t) : denoiseContextT<float>(c, t);
}

// the sample-batched routing tables (NS samples): window groups / validity, token groups / validity, key gathers
inline void denoiseBatch(const Ctx& c, DenoiseCtx& d, int NS) {
  if (d.NS == NS) return;
  if (d.NS) { CK(lfFree(d.groupsNS)); CK(lfFree(d.validNS)); CK(lfFree(d.tokGroupsNS)); CK(lfFree(d.tokValidNS)); CK(lfFree(d.kGatherNS)); }
  d.NS = NS;
  auto hostI = [](const int* dv, size_t n) { std::vector<int> h(n); CK(cudaMemcpy(h.data(), dv, n * 4, cudaMemcpyDeviceToHost)); return h; };
  auto hostF = [](const float* dv, size_t n) { std::vector<float> h(n); CK(cudaMemcpy(h.data(), dv, n * 4, cudaMemcpyDeviceToHost)); return h; };
  auto tile = [&](auto v, int n) { decltype(v) o; for (int s = 0; s < n; ++s) o.insert(o.end(), v.begin(), v.end()); return o; };
  auto putI = [](const std::vector<int>& h) { int* p = odallocT<int>(h.size()); CK(cudaMemcpy(p, h.data(), h.size() * 4, cudaMemcpyHostToDevice)); return p; };
  auto putF = [](const std::vector<float>& h) { float* p = odalloc(h.size()); CK(cudaMemcpy(p, h.data(), h.size() * 4, cudaMemcpyHostToDevice)); return p; };
  CK(cudaStreamSynchronize(STREAM));
  d.groupsNS = putI(tile(hostI(c.atomGroup, c.AP), NS));
  d.validNS = putF(tile(hostF(c.atomQValid, c.AP), NS));
  d.tokGroupsNS = putI(tile(hostI(c.tokGroup, c.T), NS));
  d.tokValidNS = putF(tile(hostF(c.tokMask, c.T), NS));
  std::vector<int> k = hostI(c.kIdx, (size_t)c.NW * WK), kg;
  for (int s = 0; s < NS; ++s) for (int x : k) kg.push_back(x < 0 ? -1 : s * c.AP + x);
  d.kGatherNS = putI(kg);
}

// ---------------------------------------------------------------- one denoiser call for NS samples at one noise level
// aq[r] = cond[r % AP] + W (x[r] c_in)
__global__ void noisyPosK(float* aq, const float* cond, const float* x, const float* Wp, size_t R, int AP, int C, float cin) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= R * (size_t)C) return;
  size_t r = t / C; int c = (int)(t % C);
  const float* xr = x + r * 3;
  aq[t] = cond[(r % AP) * C + c] + (Wp[c * 3] * (xr[0] * cin) + Wp[c * 3 + 1] * (xr[1] * cin) + Wp[c * 3 + 2] * (xr[2] * cin));
}
// aq[s*AP + a] += y[s*T + tok(a)]
__global__ void tokToAtomK(float* aq, const float* y, const int* atomTok, int NS, int AP, int T, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)NS * AP * C) return;
  size_t r = t / C; int c = (int)(t % C); int s = (int)(r / AP), a = (int)(r % AP);
  aq[t] += y[((size_t)s * T + atomTok[a]) * C + c];
}
__global__ void noiseEmbK(float* e, const float* w, const float* b, int n, float cnoise) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) e[t] = cosf(6.283185307179586f * (w[t] * cnoise + b[t]));
}
// out = c_skip x + c_out upd (x masked off atom_mask)
__global__ void edmOutK(float* out, const float* x, const float* upd, const float* atomMask, size_t R, int AP, float cskip, float cout) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= R * 3) return;
  float m = atomMask[(t / 3) % AP];
  out[t] = cskip * (x[t] * m) + cout * upd[t];
}
__global__ void maskPosK(float* y, const float* x, const float* atomMask, size_t R, int AP) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < R * 3) y[t] = atomMask[(t / 3) % AP] != 0.f ? x[t] : 0.f;
}
// the token encoder (24 PairBiasedConditioned blocks) on h [NS*T, Ct], conditioned on ds [T, Cs]
inline void tokenEncoder(const Ctx& c, const DenoiseCtx& d, float* h, const float* ds, int NS) {
  const L te{"coordinate_denoiser/token_refiner/token_encoder/"};
  const size_t R = (size_t)NS * c.T, P = (size_t)c.T * c.T;
  float* nrm = tmpf(R * d.Ct); float* upd = tmpf(R * d.Ct); float* g = tmpf((size_t)c.T * d.Ct);
  for (int b = 0; b < d.nTok; ++b) {
    const L bp{"coordinate_denoiser/token_refiner/token_encoder/blocks/", b};
    adaLN(bp.sub("conditioned_norm"), h, R, d.Ct, ds, c.T, d.Cs, nrm);
    AttnP ap = noBias();
    if (d.tokBiasH) ap.biasH = d.tokBiasH + (size_t)b * P * d.Htok;
    else ap.bias = d.tokBias + (size_t)b * P * d.Htok;
    ap.bP = 1; ap.bH = 1; ap.bQ = (long long)c.T * d.Htok; ap.bK = d.Htok;
    mha(bp.sub("attention/projection"), nrm, nrm, NS, c.T, c.T, d.Ct, d.Ct, d.Htok, ap, upd);
    lin(ds, bp("output_gate_projection/weight"), g, c.T, d.Cs, d.Ct, bp("output_gate_projection/bias"));
    mulSigPeriodK<<<blocks(R * d.Ct), 256, 0, STREAM>>>(h, upd, g, R, d.Ct, c.T, 1);
    moeCondTransition(bp.sub("transition"), h, R, d.Ct, ds, c.T, d.Cs, d.tokGroupsNS, d.tokValidNS);
  }
  fr(nrm); fr(upd); fr(g);
  (void)te;
}
// D(x) for NS samples: x, out [NS*AP, 3]; passes: the token refiner's loop (2 at sigma >= 16 in eval)
inline void denoise(const Ctx& c, DenoiseCtx& d, const float* xIn, float sigma, float* out, int NS) {
  denoiseBatch(c, d, NS);
  const L p{"coordinate_denoiser/"};
  const size_t R = (size_t)NS * c.AP, RT = (size_t)NS * c.T;
  const float sd2 = SIGMA_DATA * SIGMA_DATA;
  const float cin = 1.f / sqrtf(sigma * sigma + sd2), cskip = sd2 / (sigma * sigma + sd2);
  const float cout = sigma * SIGMA_DATA / sqrtf(sigma * sigma + sd2);
  const float cnoise = (logf(sigma) - logf(SIGMA_DATA)) * 0.25f;
  float* x = tmpf(R * 3);
  maskPosK<<<blocks(R * 3), 256, 0, STREAM>>>(x, xIn, c.atomMask, R, c.AP);
  // the noise conditioning
  const L cd = p.sub("conditioner");
  const int Ne = cd.dim("noise_embedding/projection/bias", 0);
  float* ds = tmpf((size_t)c.T * d.Cs);
  {
    float* e = tmpf(Ne); float* en = tmpf(Ne); float* noise = tmpf(d.Cs);
    noiseEmbK<<<blocks(Ne), 256, 0, STREAM>>>(e, cd("noise_embedding/projection/weight"), cd("noise_embedding/projection/bias"), Ne, cnoise);
    ln(e, en, 1, Ne, cd("noise_norm/weight"));
    lin(en, cd("noise_projection/weight"), noise, 1, Ne, d.Cs);
    perm(ds, noise, c.T, 1, d.Cs, 0, 0, 1);
    add(ds, d.single, (size_t)c.T * d.Cs);
    const int nt = dimP("coordinate_denoiser/conditioner/transitions/input_norm/weight", 0);
    for (int i = 0; i < nt; ++i)
      moeTransition(L{"coordinate_denoiser/conditioner/transitions/", i}, ds, c.T, d.Cs, c.tokGroup, c.tokMask);
    fr(e); fr(en); fr(noise);
  }
  // the atom encoder
  float* aq = tmpf(R * d.Ca);
  noisyPosK<<<blocks(R * d.Ca), 256, 0, STREAM>>>(aq, d.atomCond, x, p("atom_encoder/noisy_position_projection/weight"), R, c.AP, d.Ca, cin);
  localAtomAttention(p.sub("atom_encoder/atom_transformer/transformer"), c, aq, d.atomCond, d.Ca, NS, d.encBias, d.Hatom,
                     d.groupsNS, d.validNS, d.kGatherNS);
  float* ap = tmpf(R * d.Ct); float* tok = tmpf(RT * d.Ct);
  lin(aq, p("atom_encoder/token_projection/weight"), ap, R, d.Ca, d.Ct);
  tokenMeanK<<<blocks(RT * d.Ct), 256, 0, STREAM>>>(tok, ap, c.tokStart, c.tokList, c.atomMask, c.T, c.AP, d.Ct, NS, d.Ct);
  fr(ap);
  // the token refiner
  const L tr = p.sub("token_refiner");
  float* initial = tok;
  {
    float* sn = tmpf((size_t)c.T * d.Cs); float* st = tmpf((size_t)c.T * d.Ct); float* stt = tmpf(RT * d.Ct);
    ln(ds, sn, c.T, d.Cs, tr("single_norm/weight"));
    lin(sn, tr("single_to_token_projection/weight"), st, c.T, d.Cs, d.Ct);
    perm(stt, st, NS, c.T, d.Ct, 0, d.Ct, 1);
    add(initial, stt, RT * d.Ct);
    fr(sn); fr(st); fr(stt);
  }
  float* h = tmpf(RT * d.Ct);
  copyD(h, initial, RT * d.Ct);          // loop(prev = 0) = initial (LN_w of zeros is zero)
  if (sigma >= 16.f) {                   // the high-noise pass: prev = run(initial); then initial + loop(LN(prev))
    tokenEncoder(c, d, h, ds, NS);
    float* pn = tmpf(RT * d.Ct);
    ln(h, pn, RT, d.Ct, tr("loop_norm/weight"));
    copyD(h, initial, RT * d.Ct);
    lin(pn, tr("loop_projection/weight"), h, RT, d.Ct, d.Ct, nullptr, 1.f);
    fr(pn);
  }
  tokenEncoder(c, d, h, ds, NS);
  ln(h, h, RT, d.Ct, tr("token_norm/weight"));
  // the atom decoder
  {
    float* y = tmpf(RT * d.Ca);
    lin(h, p("atom_decoder/token_projection/weight"), y, RT, d.Ct, d.Ca);
    tokToAtomK<<<blocks(R * d.Ca), 256, 0, STREAM>>>(aq, y, c.atomTok, NS, c.AP, c.T, d.Ca);
    fr(y);
  }
  localAtomAttention(p.sub("atom_decoder/atom_transformer/transformer"), c, aq, d.atomCond, d.Ca, NS, d.decBias, d.Hatom,
                     d.groupsNS, d.validNS, d.kGatherNS);
  float* an = tmpf(R * d.Ca); float* upd = tmpf(R * 3);
  ln(aq, an, R, d.Ca, p("atom_decoder/position_norm/weight"));
  lin(an, p("atom_decoder/position_update_projection/weight"), upd, R, d.Ca, 3);
  edmOutK<<<blocks(R * 3), 256, 0, STREAM>>>(out, x, upd, c.atomMask, R, c.AP, cskip, cout);
  fr(x); fr(ds); fr(aq); fr(tok); fr(h); fr(an); fr(upd);
}

// ---------------------------------------------------------------- confidence and distogram
// z += left(emb)[i] + right(emb)[j] + onehot(bins(d)) W + d w_d, d the representative atoms' distance
template <class PT>
__global__ void confPairK(PT* z, const float* l, const float* r, const float* coords, const int* rep, const float* Wb,
                          const float* Wd, int T, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)T * T * C) return;
  size_t q = t / C; int c = (int)(t % C); int i = (int)(q / T), j = (int)(q % T);
  const float* a = coords + (size_t)rep[i] * 3; const float* b = coords + (size_t)rep[j] * 3;
  float dx = a[0] - b[0], dy = a[1] - b[1], dz = a[2] - b[2];
  float d = sqrtf(fmaxf(dx * dx + dy * dy + dz * dz, 0.f));
  float v = l[(size_t)i * C + c] + r[(size_t)j * C + c] + Wd[c] * d;
  for (int k = 0; k < 39; ++k) {
    float lo = 3.25f + 1.25f * k, hi = k < 38 ? 3.25f + 1.25f * (k + 1) : INFINITY;
    if (d > lo && d <= hi) { v += Wb[c * 39 + k]; break; }
  }
  z[t] = stf<PT>(ldf(z[t]) + v);
}
// zn[i, j] = z[j, i] + z[i, j]
template <class TD, class PT>
__global__ void symAddK(TD* zn, const PT* z, int T, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)T * T * C) return;
  size_t q = t / C; int c = (int)(t % C); int i = (int)(q / T), j = (int)(q % T);
  zn[t] = stf<TD>(ldf(z[((size_t)j * T + i) * C + c]) + 1.f * ldf(z[t]));
}
__global__ void clipK(float* y, const float* x, size_t n, float lim) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) y[t] = fminf(fmaxf(x[t], -lim), lim);
}
// out[a, b] = LN(s[tok a]) . W[slot a][:, b]
__global__ void atomProjK(float* out, const float* sn, const int* atomTok, const int* slot, const float* W, int A, int C, int B) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)A * B) return;
  int a = (int)(t / B), b = (int)(t % B);
  const float* x = sn + (size_t)atomTok[a] * C; const float* w = W + (size_t)slot[a] * C * B;
  float acc = 0.f;
  for (int c = 0; c < C; ++c) acc += x[c] * w[(size_t)c * B + b];
  out[t] = acc;
}
struct Confidence { std::vector<float> plddt, pae, pde, resolved; };   // logits: [A,50], [T,T,64], [T,T,64], [A,2]
template <class PT>
inline Confidence confidenceT(const Ctx& c, const Trunk& t, const float* coords /* [AP,3] device */, const float* mask2T) {
  using XT = typename XOf<PT>::T;
  const L h{"confidence_head/"};
  const size_t P = (size_t)c.T * c.T;
  float* s = tmpf((size_t)c.T * t.Cs); PT* z = tmp<PT>(P * t.Cz);
  clipK<<<blocks((size_t)c.T * t.Cs), 256, 0, STREAM>>>(s, t.s, (size_t)c.T * t.Cs, 512.f);
  ln(s, s, c.T, t.Cs, h("single_norm/weight"), h("single_norm/bias"));
  copyT(z, t.Z<PT>(), P * t.Cz);
  {
    float* l = tmpf((size_t)c.T * t.Cz); float* r = tmpf((size_t)c.T * t.Cz);
    lin(t.emb, h("pair_embedder/pair_left_projection/weight"), l, c.T, t.Ce, t.Cz);
    lin(t.emb, h("pair_embedder/pair_right_projection/weight"), r, c.T, t.Ce, t.Cz);
    confPairK<<<blocks(P * t.Cz), 256, 0, STREAM>>>(z, l, r, coords, c.repAtom, h("pair_embedder/distance_one_hot_projection/weight"),
                                                     h("pair_embedder/distance_projection/weight"), c.T, t.Cz);
    fr(l); fr(r);
  }
  pairformerStack("confidence_pairformer_stack/", s, z, c.T, c, mask2T);
  Confidence out;
  const int Bp = dimP("confidence_head/atom_projector/plddt_weight", 2), Br = dimP("confidence_head/atom_projector/resolved_weight", 2);
  float* sn = tmpf((size_t)c.T * t.Cs); float* pa = tmpf((size_t)c.AP * std::max(Bp, Br));
  ln(s, sn, c.T, t.Cs, h("atom_projector/plddt_norm/weight"), h("atom_projector/plddt_norm/bias"));
  atomProjK<<<blocks((size_t)c.A * Bp), 256, 0, STREAM>>>(pa, sn, c.atomTok, c.atomSlot, h("atom_projector/plddt_weight"), c.A, t.Cs, Bp);
  out.plddt = down(pa, (size_t)c.A * Bp);
  ln(s, sn, c.T, t.Cs, h("atom_projector/resolved_norm/weight"), h("atom_projector/resolved_norm/bias"));
  atomProjK<<<blocks((size_t)c.A * Br), 256, 0, STREAM>>>(pa, sn, c.atomTok, c.atomSlot, h("atom_projector/resolved_weight"), c.A, t.Cs, Br);
  out.resolved = down(pa, (size_t)c.A * Br);
  const int Bpae = dimP("confidence_head/pair_projector/pae_projection/weight", 0);
  XT* zn = tmp<XT>(P * t.Cz); float* lg = tmpf(P * Bpae);
  ln(z, zn, P, t.Cz, h("pair_projector/pae_norm/weight"), h("pair_projector/pae_norm/bias"));
  lin(zn, h("pair_projector/pae_projection/weight"), lg, P, t.Cz, Bpae);
  out.pae = down(lg, P * Bpae);
  symAddK<<<blocks(P * t.Cz), 256, 0, STREAM>>>(zn, z, c.T, t.Cz);
  ln(zn, zn, P, t.Cz, h("pair_projector/pde_norm/weight"), h("pair_projector/pde_norm/bias"));
  lin(zn, h("pair_projector/pde_projection/weight"), lg, P, t.Cz, Bpae);
  out.pde = down(lg, P * Bpae);
  fr(s); fr(z); fr(sn); fr(pa); fr(zn); fr(lg);
  return out;
}
inline Confidence confidence(const Ctx& c, const Trunk& t, const float* coords, const float* mask2T) {
  return t.z16 ? confidenceT<bf16>(c, t, coords, mask2T) : confidenceT<float>(c, t, coords, mask2T);
}
inline std::vector<float> distogram(const Ctx& c, const Trunk& t) {
  const size_t P = (size_t)c.T * c.T;
  const int B = dimP("distogram_head/projection/weight", 0);
  float* lg = tmpf(P * B); float* lt = tmpf(P * B);
  if (t.z16) lin(t.Z<bf16>(), P_("distogram_head/projection/weight"), lg, P, t.Cz, B, P_("distogram_head/projection/bias"));
  else lin(t.Z<float>(), P_("distogram_head/projection/weight"), lg, P, t.Cz, B, P_("distogram_head/projection/bias"));
  perm(lt, lg, c.T, c.T, B, B, (long long)c.T * B, 1);
  add(lt, lg, P * B);
  std::vector<float> out = down(lt, P * B);
  fr(lg); fr(lt);
  return out;
}

}  // namespace ofo
