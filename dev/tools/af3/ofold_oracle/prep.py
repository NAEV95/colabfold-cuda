"""Genuine OFold featurisation of an inline recipe -> npz of OFoldInput tensors.

usage: prep.py <ofold-high model dir> recipe.json out.npz [seed]

(Run under genuine OFold's environment, code 6b2beaf; a recipe is OFold's inline input, e.g.
{"entities": [{"id": "A", "protein": "GWST..."}]}.)
"""
import json
import sys

import numpy as np
import torch

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
from ofold.pipelines import pipeline
from ofold.pipelines.generator import resolve_generators

FIELDS = ['token_mask', 'residue_index', 'chain_index', 'entity_index', 'symmetry_index', 'token_index',
          'atom_features', 'atom_to_token', 'atom_mask', 'reference_positions', 'reference_space_id',
          'atom_token_index', 'token_representative_atom_index', 'frame_atom_index', 'frame_mask',
          'token_features', 'reference_mask', 'reference_charges', 'token_bonds', 'msa_tokens',
          'msa_deletion_counts', 'atom_is_polymer', 'atom_index']
TEMPLATE = ['distogram', 'pseudo_beta_mask', 'residue_type_ids', 'unit_vector', 'backbone_frame_mask']


def load(model_dir, device='cpu'):
  return pipeline(model=model_dir, device=device, dtype=torch.float32,
                  backend='eager')


def prepare(fold, recipe, seed=1016, **kw):
  """recipe: an inline OFold recipe, or {"recipe": ..., "msa": {instance: a3m}, "noaug": bool}."""
  if 'recipe' in recipe:
    spec = recipe
    recipe = spec['recipe']
    if spec.get('noaug'):
      fold.processor.config.augment_reference_positions = False
    if spec.get('msa'):
      from ofold.msa import read_msa
      ents = {}
      for i, row in enumerate(recipe['entities']):
        for name in (row['id'] if isinstance(row['id'], list) else [row['id']]):
          ents[name] = str(i + 1)
      kw['msa'] = {n: read_msa(p, entity_id=ents[n]) for n, p in spec['msa'].items()}
    if spec.get('template'):
      from ofold.pipelines.input import resolve_structure_input
      from ofold.runners.dataset import load_structure
      from ofold.templates import prepare_template
      t = spec['template']
      target, _ = resolve_structure_input(recipe)
      kw['templates'] = (prepare_template(load_structure(t['mmcif']), target, template_chain=t['chain'],
                                          residue_pairs=[tuple(p) for p in t['pairs']]),)
  tg, ng = resolve_generators(device=fold.processor.device, seed=seed, generator=None,
                              random_preparation=fold.processor.config.augment_reference_positions)
  return fold.prepare(recipe, generator=ng, **kw), tg


def features_npz(f):
  d = {name: getattr(f, name).detach().cpu().numpy() for name in FIELDS}
  if f.template_features is not None:
    for name in TEMPLATE:
      d['template/' + name] = getattr(f.template_features, name).detach().cpu().numpy()
  return d


if __name__ == '__main__':
  recipe = json.load(open(sys.argv[2]))
  seed = int(sys.argv[4]) if len(sys.argv) > 4 else 1016
  fold = load(sys.argv[1])
  prep, _ = prepare(fold, recipe, seed)
  d = features_npz(prep.prepared.features)
  np.savez(sys.argv[3], **d)
  for k, v in d.items():
    print(k, v.shape, v.dtype)
