"""Genuine/JAX OFold oracle npz -> a native input directory (model.idx/model.bin): features as ofold.<field>, every other
array (the taps, as oracle/...) as-is.
usage: npz2idx.py in.npz outdir"""
import os, sys
import numpy as np
src, out = sys.argv[1], sys.argv[2]
d = dict(np.load(src))
os.makedirs(out, exist_ok=True)
FIELDS = ['token_mask', 'residue_index', 'chain_index', 'entity_index', 'symmetry_index', 'token_index',
          'atom_features', 'atom_to_token', 'atom_mask', 'reference_positions', 'reference_space_id',
          'atom_token_index', 'token_representative_atom_index', 'frame_atom_index', 'frame_mask',
          'token_features', 'reference_mask', 'reference_charges', 'token_bonds', 'msa_tokens',
          'msa_deletion_counts', 'atom_is_polymer']
idx, off = [], 0
bin_ = open(os.path.join(out, 'model.bin'), 'wb')
def put(name, v):
  global off
  v = np.asarray(v)
  if v.dtype.kind in 'biu':
    a, kind = v.astype(np.int32), 'i'
  else:
    a, kind = v.astype(np.float32), 't'
  a = np.ascontiguousarray(a).reshape(-1)
  bin_.write(a.tobytes())
  idx.append(f'{kind} {name} {off} {a.size}')
  off += a.size
def un(v):
  return v[0] if v.ndim and v.shape[0] == 1 else v
T = un(d['token_mask']).shape[0]; A = un(d['atom_mask']).shape[0]
idx.append('m ofold 1'); idx.append(f'm ofold.tokens {T}'); idx.append(f'm ofold.atoms {A}')
idx.append(f"m ofold.msaRows {un(d['msa_tokens']).shape[0]}")
idx.append(f"m ofold.atomFeatureWidth {un(d['atom_features']).shape[-1]}")
idx.append(f"m ofold.tokenFeatureWidth {un(d['token_features']).shape[-1]}")
idx.append('m ofold.seed 1')
for k in FIELDS: put('ofold.' + k, un(d[k]))
tk = [k for k in d if k.startswith('template/')]
if tk:
  idx.append(f"m ofold.templateSlots {un(d['template/residue_type_ids']).shape[0]}")
  for k in tk: put('ofold.template.' + k.split('/', 1)[1], un(d[k]))
for k, v in d.items():
  if k in FIELDS or k.startswith('template/') or k == 'atom_index': continue
  put('oracle/' + k, v)
  for i, s in enumerate(v.shape): idx.append(f'm oracle/{k}#{i} {s}')
bin_.close()
open(os.path.join(out, 'model.idx'), 'w').write('\n'.join(idx) + '\n')
print(out, T, A)
