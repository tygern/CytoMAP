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
uv run python ../matlab-check/compare.py /tmp/check/one /tmp/check/one-out
uv run python ../matlab-check/compare_statistics.py /tmp/check/several /tmp/check/several-out
```

`same` means equal to nine digits, and `known` is a difference that we expect, with the reason. The commands
fail if there is any other difference.

`updated_copy.m` changes one expression that newer versions of MATLAB refuse, in a temporary copy, and
`stand-ins` replaces a function that is only used for colours. Nothing in `legacy/` is changed.
