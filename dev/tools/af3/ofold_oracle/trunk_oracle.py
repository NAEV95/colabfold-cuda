"""Genuine OFold trunk taps on a genuine batch (float32, eager, TF32 off).

usage: trunk_oracle.py <ofold-high model dir> recipe.json out.npz [seed] [num_recycles]

then npz2idx.py out.npz <dir> gives the directory `cf-af3 <dir> --family=ofold --weights=<ofold blob dir> --f32`
checks seam by seam (af3/src/ofold.cuh).

Writes the OFoldInput tensors (as prep.py), the MSA row indices drawn for every
pass (OFold's own _sample_msa_indices on the seeded generator), and taps:
token_embedding, single_init, pair_init, msa_pair_<c>, single_<c>, pair_<c>,
plus the inputs and torch-side expert selections of three MoE layers.
"""
import json
import sys

import numpy as np
import torch

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import prep as P  # noqa: E402
from ofold.model.model import ofold_routing, _normalize_ofold_input  # noqa: E402


def main():
  recipe = json.load(open(sys.argv[2]))
  out = sys.argv[3]
  seed = int(sys.argv[4]) if len(sys.argv) > 4 else 1016
  nrec = int(sys.argv[5]) if len(sys.argv) > 5 else 10
  fold = P.load(sys.argv[1], 'cuda')
  model = fold.model
  prep, gen = P.prepare(fold, recipe, seed)
  f = prep.prepared.features
  d = P.features_npz(f)
  taps = {}
  moe_taps = {}

  def hook_moe(name):
    def fn(mod, args, kwargs, output):
      hidden, groups = args[0], args[1]
      mask = args[2] if len(args) > 2 else kwargs.get('mask')
      moe_taps[name] = (hidden.detach().float().cpu().numpy(), groups.detach().cpu().numpy(),
                        None if mask is None else mask.detach().cpu().numpy(),
                        output.detach().float().cpu().numpy())
    return fn
  blk = model.pairformer_stack.blocks[0]
  hs = [blk.single_transition.feed_forward.register_forward_hook(hook_moe('pf0_single'), with_kwargs=True),
        blk.pair_update.transition.feed_forward.register_forward_hook(hook_moe('pf0_pair'), with_kwargs=True),
        model.input_embeddings.atom_pair_encoder.feed_forward.feed_forward.register_forward_hook(
            hook_moe('ie_atom_pair'), with_kwargs=True)]
  cyc = {'msa': 0, 'pf': 0}

  def h_emb(mod, args, kwargs, output):
    taps['token_embedding'] = output
  def h_msa(mod, args, kwargs, output):
    taps[f'msa_pair_{cyc["msa"]}'] = output[1]
    cyc['msa'] += 1
  def h_pf(mod, args, kwargs, output):
    taps[f'single_{cyc["pf"]}'] = output[0]
    taps[f'pair_{cyc["pf"]}'] = output[1]
    cyc['pf'] += 1
  def h_sinit(mod, args, kwargs, output):
    taps['single_init'] = output
  hs += [model.input_embeddings.register_forward_hook(h_emb, with_kwargs=True),
         model.single_init_projection.register_forward_hook(h_sinit, with_kwargs=True),
         model.msa_trunk.register_forward_hook(h_msa, with_kwargs=True),
         model.pairformer_stack.register_forward_hook(h_pf, with_kwargs=True)]
  with torch.inference_mode():
    with ofold_routing(f, model.config.denoiser.num_query_atoms, model.config.denoiser.num_key_atoms):
      inp = _normalize_ofold_input(f, dtype=torch.float32, max_atoms_per_token=24)
      msa_indices = tuple(model._sample_msa_indices(inp.msa_tokens.shape[-2], inp.msa_tokens.device,
                                                    generator=gen) for _ in range(nrec))
      rep = model._run_trunk(inp, num_recycles=nrec, msa_indices=msa_indices)
  for h in hs:
    h.remove()
  for k, v in taps.items():
    d['tap/' + k] = v[0].detach().float().cpu().numpy()
  d['tap/final_single'] = rep.single[0].float().cpu().numpy()
  d['tap/final_pair'] = rep.pair[0].float().cpu().numpy()
  for i, idx in enumerate(msa_indices):
    d[f'msa_index/{i}'] = idx.cpu().numpy()
  for name, (h, g, m, o) in moe_taps.items():
    d[f'moe/{name}/hidden'] = h
    d[f'moe/{name}/groups'] = g
    if m is not None:
      d[f'moe/{name}/mask'] = m
    d[f'moe/{name}/output'] = o
    ff = {'pf0_single': blk.single_transition.feed_forward, 'pf0_pair': blk.pair_update.transition.feed_forward,
          'ie_atom_pair': model.input_embeddings.atom_pair_encoder.feed_forward.feed_forward}[name]
    with torch.no_grad():
      x = torch.from_numpy(h).cuda().reshape(-1, h.shape[-1])
      gg = torch.from_numpy(g).cuda().reshape(-1).long()
      if m is not None:
        mm = torch.from_numpy(m).cuda().reshape(-1).bool()
        x = torch.where(mm[:, None], x, 0)
        gg = torch.where(mm, gg, 0)
      sc = torch.nn.functional.linear(x, ff.router.weight).sigmoid()
      key = sc + ff.routing_bias[gg] + ff.global_routing_bias
      srt = torch.sort(key, dim=-1, descending=True, stable=True)
      d[f'moe/{name}/selected'] = srt.indices[:, :ff.top_k].cpu().numpy()
      d[f'moe/{name}/gap'] = (srt.values[:, ff.top_k - 1] - srt.values[:, ff.top_k]).cpu().numpy()
  # one denoiser call at three noise levels (2 loop passes at 120, 1 below 16),
  # on the trunk above, plus the confidence head and distogram on its output
  with torch.inference_mode():
    with ofold_routing(f, model.config.denoiser.num_query_atoms, model.config.denoiser.num_key_atoms):
      ctx = model._denoise_context(inp, rep)
      den = model.coordinate_denoiser.prepare(ctx)
      prepared = model.coordinate_denoiser._prepare_context(ctx)
      for name in ('single', 'pair', 'atom_conditioning', 'atom_encoder_packed_bias', 'atom_decoder_packed_bias'):
        d['ctx/' + name] = getattr(prepared, name)[0].float().cpu().numpy()
      g = torch.Generator(device='cpu').manual_seed(7)
      for sig in (120.0, 5.0, 0.05):
        x = torch.randn((1, 2) + tuple(inp.reference_positions.shape[-2:]), generator=g).cuda() * sig
        x = x + inp.reference_positions[:, None] * 3.0
        lv = torch.full((1, 2), sig, device='cuda')
        out_x = den(ctx.to_denoising_input(noisy_coordinates=x, noise_level=lv))
        d[f'den/{sig}/x'] = x[0].cpu().numpy()
        d[f'den/{sig}/out'] = out_x[0].float().cpu().numpy()
      coords = out_x
      outp = model._assemble_output(inp, rep, coords)
      d['conf/coords'] = coords[0].cpu().numpy()
      for name in ('plddt_logits', 'pae_logits', 'pde_logits', 'resolved_logits', 'distogram_logits'):
        d['conf/' + name] = getattr(outp, name)[0].float().cpu().numpy()
  np.savez(out, **d)
  print('wrote', out, len(d), 'arrays; msa rows', [len(i) for i in msa_indices])


if __name__ == '__main__':
  main()
