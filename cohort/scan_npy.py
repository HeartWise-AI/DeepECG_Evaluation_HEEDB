"""Cache the set of basenames that actually have a waveform on disk.

Non-recursive scandir ONLY: a recursive walk would double-count Emory via the
nested ecg_npy/ecg_npy/ duplicate.
"""
import os, pickle, time

NPY = os.path.join(os.environ.get("HEEDB_ROOT", "/data/HEEDB"), "preprocessed/ecg_npy")
OUT = os.path.join(os.environ.get("HEEDB_ROOT", "/data/HEEDB"), "demographics_analysis/cache/npy_basenames.pkl")

t0 = time.time()
have = set()
n_dirs = 0
with os.scandir(NPY) as it:
    for e in it:
        name = e.name
        if name.endswith(".npy"):
            have.add(name[:-4])
        else:
            n_dirs += 1

mgh = sum(1 for b in have if b.startswith("de_"))
emory = sum(1 for b in have if b.startswith("MUSE_"))

with open(OUT, "wb") as f:
    pickle.dump(have, f, protocol=5)

print(f"elapsed        {time.time()-t0:.0f}s")
print(f"total .npy     {len(have):,}")
print(f"  MGH  (de_*)  {mgh:,}")
print(f"  Emory(MUSE_*){emory:,}")
print(f"  other        {len(have)-mgh-emory:,}")
print(f"non-npy entries{n_dirs}")
