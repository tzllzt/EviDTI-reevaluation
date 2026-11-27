# Shared settings for the GPU server (sourced by the PBS scripts).
W=/scratch/$(whoami)/evidti
REPO=$W/EviDTI
IMG=${EVIDTI_IMG:?set EVIDTI_IMG to the NGC PyTorch 24.06 container image (pytorch_2.4.0a0-cuda_12.5.0_ngc_24.06.sif)}
module load singularity 2>/dev/null

# Copy our GPU-side scripts and the split files into the EviDTI repo (they import its modules).
stage() { cp $W/code/scripts/step{1_make_splits,2_extract_esm2,3_train,4_perm_test}.py $W/code/scripts/config.py $REPO/ && cp -r $W/code/splits $REPO/; }

# Run python inside the NGC PyTorch 2.4 container; extra packages (PyG 2.5.3, rdkit, yacs,
# fair-esm) live in $W/pylibs, ESM-2 weights in $W/torch_home.
pyrun() {
  singularity exec --nv \
    --env PYTHONPATH=$W/pylibs,TORCH_HOME=$W/torch_home,MPLBACKEND=Agg,PYTHONUNBUFFERED=1,OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} \
    "$IMG" python "$@"
}
