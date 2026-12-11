import h5py, sys
src, dst = sys.argv[1], sys.argv[2]
with h5py.File(src, 'r') as f, h5py.File(dst + '.tmp', 'w') as g:
    for k, v in f.attrs.items(): g.attrs[k] = v
    for k in f.keys():
        if k != 'optimizer': f.copy(k, g)
import os; os.replace(dst + '.tmp', dst)
print('noopt', os.path.getsize(dst))
