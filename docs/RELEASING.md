# Release procedure

1. Update `xaubot/__init__.py` and `CHANGELOG.md`. Refresh the lockfile with `uv lock` and update versioned Docker examples if the version changed.
2. Stage the files intended for release, then refresh the source manifest from the Git index. Use Git Bash or Linux for the checksum commands.

   ```bash
   git ls-files -z -- ':!MANIFEST.sha256' | xargs -0 sha256sum > MANIFEST.sha256
   sha256sum --check MANIFEST.sha256
   ```

3. Open a pull request and wait for the Python, wheel, C++17, and container checks. Merge the verified pull request into `main`.
4. Confirm the release version with `uv run --locked xaubot --version`. If you need custom notes, prepare a draft in GitHub Releases with the corresponding tag. The workflow preserves the notes on an existing draft and otherwise uses the changelog.
5. Open **Actions → Publish GitHub release**, select the default branch, and enter the matching tag, such as `v1.0.0`. The workflow builds and smoke-tests the wheel, creates the source distribution and checksums, and publishes the verified assets.
6. Download the three assets into a single directory and run `sha256sum --check SHA256SUMS.txt` to verify the uploaded files.
