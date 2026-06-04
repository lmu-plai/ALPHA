# Third-Party Code

This repository includes third-party code used for baseline reproduction and
compatibility with the ALPHA experiment pipeline.

## HCC / Active Learning Baseline

- Path: `hcc_original/`
- Upstream repository: https://github.com/wagner-group/active-learning
- Paper: "Continuous Learning for Android Malware Detection" (USENIX Security
  2023), by Yizheng Chen, Zhoujie Ding, and David Wagner
- Upstream README: `hcc_original/README.md`

The code under `hcc_original/` is a copy of the upstream active-learning/HCC
implementation. It is kept separate from the ALPHA implementation so that HCC
and SVM uncertainty baselines can be reproduced with the original code path.

At the time this copy was prepared, no license file was present in the upstream
repository. We therefore do not relicense the contents of `hcc_original/`.
Please consult the upstream repository and authors for the licensing status of
that code.

## ALPHA Compatibility Wrappers

- Path: `hcc_wrappers/`

The files under `hcc_wrappers/` are part of the ALPHA artifact. They are small
compatibility wrappers used by the refactored ALPHA runner and should not be
treated as a replacement for the upstream HCC implementation.
