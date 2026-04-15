# Conjecture 1
python rational_eigenvalues_random_checker.py --n-max 20 --distinct-shapes 500<br>
<b>summary</b>: conj1_summary_rational.txt
	
# Conjecture 2
python eigenvalue_interval_random_checker.py run --max-n 30 --samples 200 --workers 8 --print-progress<br>
<b>summary</b>: conj2_summary_interval.txt

# Conjecture 3
python cospectrality_PLDM_multithread.py 27 \
  --start 3 \
  --shape-gen-workers 28 \
  --analysis-workers 28 \
  --spectrum-workers 16 \
  --paircheck-workers 16 \
  --omp-num-threads 1 \
  --openblas-num-threads 1 \
  --mkl-num-threads 1 \
  --numexpr-num-threads 1 \
  --veclib-max-threads 1 \
  --blis-num-threads 1<br>
<b>summary</b>: conj3_cospectral_pair_counts_pldm.txt
