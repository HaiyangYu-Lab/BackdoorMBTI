# CI and documentation acceptance criteria

1. **CPU regression test.** From a clean checkout, run `python -m pytest` at the repository root. Use deterministic local fixtures and exercise the existing dataset interface. The test should check the sample, label and metadata returned by that interface. Run the same command in a pull request with GPU access and dataset downloads disabled during testing.
2. **Required checks.** Report formatting, CPU tests and documentation builds separately. On a test pull request, break a behavioral assertion and verify that the failing check blocks merging. Restore the assertion and record the passing run for the new commit. Verify the workflow also runs on pushes to `main` and on manual dispatch.
3. **Published documentation.** Build the Sphinx site from `docs/source` in the pull request. After merging, check that the successful Read the Docs build corresponds to the merged commit. Link the build and the published page in the pull request.
