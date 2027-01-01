# Check against MATLAB

These run the original CytoMAP and compare its numbers with ours. You need MATLAB with the Statistics and
Machine Learning, Image Processing, Deep Learning, Optimization and Bioinformatics toolboxes.

They use small pieces, since the original compares every cell with every neighbourhood at once. Leave out
`../sample-data...` to use made-up tissue. Save everything outside the repository, which is public.

```sh
cd backend
uv run python ../matlab-check/make_data.py /tmp/check/one ../sample-data/C1_1
uv run python ../matlab-check/make_samples.py /tmp/check/several ../sample-data
cd ../matlab-check
matlab -batch "reference('/tmp/check/one', '/tmp/check/one-out')"
matlab -batch "reference_statistics('/tmp/check/several', '/tmp/check/several-out')"
cd ../backend
uv run python ../matlab-check/make_image.py /tmp/check/image.ims
cd ../matlab-check
matlab -batch "reference_more('/tmp/check/several', '/tmp/check/several-out', '/tmp/check/image.ims')"
cd ../backend
uv run python ../matlab-check/compare.py /tmp/check/one /tmp/check/one-out
uv run python ../matlab-check/compare_statistics.py /tmp/check/several /tmp/check/several-out
uv run python ../matlab-check/compare_more.py /tmp/check/several /tmp/check/several-out /tmp/check/image.ims
```

`reference_more` needs what `reference_statistics` saved. t-SNE, UMAP and the gap statistic involve chance, so
`compare_more.py` prints both programs' results side by side, but does not judge them. UMAP runs the original's
own MATLAB version, because its usual one needs Java, which newer versions of MATLAB do not include.

`same` means equal to nine digits, and `known` is a difference that we expect, with the reason and a limit. The
commands fail if there is any other difference, if values are blank in only one of them, or if something is
missing from either program. They also check that every sample, map and surface setting is there. Each column is judged by its own size. Correlations are also compared on values rounded to nine decimals, because rounding can split ties.

`updated_copy.m` changes one expression that newer versions of MATLAB refuse, in a temporary copy, and
`stand-ins` replaces a function that is only used for colours, and the window for choosing a file. Nothing in `legacy/` is changed.

## Without MATLAB

`made-up.tar.xz` holds made-up tissue and what MATLAB answered for it, so that `backend/tests/test_matlab.py` can
compare every time without MATLAB. To refresh it, run the commands above without `../sample-data...`, and pack the four
folders. Never pack real data, since the repository is public:

```sh
tar --uid 0 --gid 0 --uname "" --gname "" -C /tmp/check -cJf made-up.tar.xz one one-out several several-out
```
