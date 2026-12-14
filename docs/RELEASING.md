# Release procedure

1. Update `xaubot/__init__.py` and `CHANGELOG.md`. Refresh the lockfile with `uv lock` and update versioned Docker examples if the version changed.
2. Stage the files intended for release, then refresh the source manifest from the Git index. Use Git Bash or Linux for the checksum commands.

   ```bash
   git ls-files -z -- ':!MANIFEST.sha256' | xargs -0 sha256sum > MANIFEST.sha256
   sha256sum --check MANIFEST.sha256
   ```

3. Open a pull request and wait for the Python, wheel, C++17, and container checks. Merge the verified pull request into `main`.
4. From a clean checkout of the merged commit, run the commands below. Match the tag to the version printed by `uv run --locked xaubot --version`.

   ```bash
   uv build
   uvx twine check --strict dist/*.whl dist/*.tar.gz
   (cd dist && sha256sum *.whl *.tar.gz > SHA256SUMS.txt)
   gh release create v1.0.0 dist/*.whl dist/*.tar.gz dist/SHA256SUMS.txt \
     --target "$(git rev-parse HEAD)" --title "McNelis Neural Net v1.0.0" \
     --notes-file CHANGELOG.md --draft
   ```

5. Open the draft in GitHub, confirm the tag, release notes, file names, and checksums, and publish. Download the three assets to a single directory and run `sha256sum --check SHA256SUMS.txt` there to verify the uploaded files.
